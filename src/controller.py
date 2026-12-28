"""Low-level controller: maps body-level goals to 80 muscle activations.

Every 10 ms it linearises the current dynamics and solves a bounded least-squares problem
for muscle activations and ground-reaction forces that keep the centre of mass, torso,
posture and feet near their targets. If the capture point gets close to the edge of the
support polygon, it plans a step.

The 11-D high-level command (each entry in [-1, 1]) shifts these goals:
  0-2  centre-of-mass target    3-4  torso orientation target
  5-6  step target              7    step-trigger margin
  8    step duration            9    torso task weight
  10   choice of stepping leg
An all-zero command gives the hand-designed controller on its own.

World axes for this model: the toes point to -y, so forward is -y and right is -x.
"""
import json

import mujoco
import numpy as np
from scipy.optimize import lsq_linear

from fast_bvls import FastBVLS

MAX_ACT = 0.92
FRICTION = 0.6
FORCE_SCALE = 100.0  # contact-force variables are in units of 100 N
POSTURE_GAINS = (40.0, 12.0)
MIN_STEP_WIDTH = 0.10
FLAT_FOOT_STIFFNESS = 400.0
SIDES = ("_r", "_l")


def signed_distance_to_hull(points, x):
    """Signed distance from x to the convex hull of 2-D points (negative inside)."""
    p = sorted(set(map(tuple, np.asarray(points, float).tolist())))

    def half(q):
        h = []
        for c in q:
            while len(h) > 1 and ((h[-1][0] - h[-2][0]) * (c[1] - h[-2][1])
                                  - (h[-1][1] - h[-2][1]) * (c[0] - h[-2][0])) <= 0:
                h.pop()
            h.append(c)
        return h[:-1]

    H = np.array(half(p) + half(p[::-1]))  # counter-clockwise
    E = np.roll(H, -1, 0) - H
    N = np.stack([E[:, 1], -E[:, 0]], 1)  # outward normals
    N /= np.linalg.norm(N, axis=1)[:, None]
    return float(np.max(np.einsum("ij,ij->i", N, x - H)))


def tilt_matrix(a, b):
    """Rotation about x by a, then about y by b."""
    ca, sa, cb, sb = np.cos(a), np.sin(a), np.cos(b), np.sin(b)
    return (np.array([[1, 0, 0], [0, ca, -sa], [0, sa, ca]])
            @ np.array([[cb, 0, sb], [0, 1, 0], [-sb, 0, cb]]))


class StandingController:
    def __init__(self, env, config):
        self.env = env.unwrapped
        self.M, self.D = self.env.model, self.env.data
        with open(config, encoding="utf8") as f:
            self.cfg = c = json.load(f)
        self.base_step_time = self.step_time = c["step_time"]
        M = self.M
        self.torso = M.body("torso").id

        def is_posture_joint(j):
            name = M.joint(j).name
            return (M.jnt_type[j] == 3 and ("rotation" not in name or "hip" in name)
                    and "translation" not in name and "beta" not in name)

        self.hinge_dofs = np.array([M.jnt_dofadr[j] for j in range(M.njnt) if is_posture_joint(j)])
        self.hinge_qpos = np.array(
            [M.jnt_qposadr[np.where(M.jnt_dofadr == d)[0][0]] for d in self.hinge_dofs])
        self.foot_bodies = {M.body(b + s).id for b in ("talus", "calcn", "toes") for s in SIDES}
        soles = [M.body(b + s).id for b in ("calcn", "toes") for s in SIDES]

        # Reference values from the standard standing pose.
        d = mujoco.MjData(M)
        d.qpos[:] = M.key_qpos[0]
        mujoco.mj_forward(M, d)
        self.right_side_x = d.xpos[M.body("calcn_r").id][0]
        self.ref_qpos = d.qpos.copy()
        self.ref_torso = d.xmat[self.torso].reshape(3, 3).copy()
        self.ref_com_height = d.subtree_com[0][2] - self.foot_midpoint(d)[2]
        self.sole_height = {b: d.xpos[b][2] - 0.004 for b in soles}
        self.ref_sole = {b: d.xmat[b].reshape(3, 3).copy() for b in soles}
        self.sole_points = self._find_sole_points()

        self.command = np.zeros(11)
        self.solver = FastBVLS()
        self.swing = None  # current step, or None
        self.wait, self.n_steps, self.last_time = 0, 0, 1e9

    # ---------------------------------------------------------------- geometry
    def foot_midpoint(self, d):
        x, body = d.xpos, self.M.body
        return (0.5 * (x[body("calcn_r").id] + x[body("calcn_l").id]) * 0.5
                + 0.25 * (x[body("toes_r").id] + x[body("toes_l").id]))

    def _find_sole_points(self):
        """Lower the standard pose onto the floor and record the contact points under the feet."""
        M, feet = self.M, self.foot_bodies
        d = mujoco.MjData(M)
        d.qpos[:] = M.key_qpos[0]
        points = []
        for _ in range(200):
            mujoco.mj_forward(M, d)
            contacts = [(c.pos.copy(), M.geom_bodyid[c.geom1], M.geom_bodyid[c.geom2])
                        for c in d.contact]
            points = [(b if b in feet else a, p) for p, a, b in contacts if a in feet or b in feet]
            if len(points) >= 12:
                break
            d.qpos[2] -= 0.0005
        return [(b, d.xmat[b].reshape(3, 3).T @ (p - d.xpos[b])) for b, p in points]

    def _moment_arms(self):
        M, D = self.M, self.D
        a = np.asarray(D.actuator_moment)
        if a.size == M.nu * M.nv:
            return a.reshape(M.nu, M.nv)
        out = np.zeros((M.nu, M.nv))
        mujoco.mju_sparse2dense(out, a, D.moment_rownnz, D.moment_rowadr, D.moment_colind)
        return out

    # ---------------------------------------------------------------- stepping
    def begin_episode(self):
        """Compute the capture point now; the next control call also starts from a clean state."""
        self.last_time = 1e9
        self.plan_step()
        self.last_time = 1e9

    def plan_step(self):
        """Start or advance a step, based on the capture point and the support polygon."""
        M, D, c = self.M, self.D, self.cfg
        if D.time < self.last_time:  # new episode
            self.swing, self.wait, self.n_steps = None, 6, 0
            self.solver.reset()
        self.last_time = D.time
        jac = np.zeros((3, M.nv))
        mujoco.mj_jacSubtreeCom(M, D, jac, 0)
        com, vel = D.subtree_com[0].copy(), jac @ D.qvel
        self.foot_centre = {s: D.xpos[M.body("calcn" + s).id] * 0.5
                            + D.xpos[M.body("toes" + s).id] * 0.5 for s in SIDES}
        omega = np.sqrt(9.81 / max(com[2], 0.4))
        self.capture_point = xi = com[:2] + vel[:2] / omega

        if self.swing is not None:
            self.swing["t"] += self.env.dt
            b, t = M.body("calcn" + self.swing["side"]).id, self.swing["t"]
            landed = D.xpos[b][2] < self.sole_height[b] + 0.012
            if t > self.step_time and (landed or t > self.step_time + 0.12):
                self.swing, self.wait = None, 8
            return
        if self.wait > 0:
            self.wait -= 1
            return

        support = np.array([(D.xpos[b] + D.xmat[b].reshape(3, 3) @ p)[:2]
                            for b, p in self.sole_points])
        margin = c["step_margin"] + 0.04 * self.command[7]
        if signed_distance_to_hull(support, xi) < -margin:
            return

        centre = self.foot_centre
        mid = 0.5 * (centre["_r"] + centre["_l"])[:2]
        sign = {"_r": np.sign(self.right_side_x), "_l": -np.sign(self.right_side_x)}
        side = "_r" if (xi[0] - mid[0] + 0.08 * self.command[10]) * sign["_r"] > 0 else "_l"
        stance = centre["_l" if side == "_r" else "_r"][:2]
        self.step_time = self.base_step_time * float(np.exp(0.4 * self.command[8]))
        # Predicted capture point at touchdown, with the centre of pressure under the stance foot.
        cop = stance + np.clip(xi - stance, [-0.03, -0.09], [0.03, 0.09])
        landing = cop + (xi - cop) * np.exp(omega * self.step_time)
        target = (landing + np.array([sign[side] * c["lateral_offset"], 0.0])
                  + 0.12 * self.command[5:7])
        width = max((target[0] - stance[0]) * sign[side], MIN_STEP_WIDTH + 0.08)
        target[0] = stance[0] + sign[side] * width

        def limit(origin, max_length):
            d = target - origin
            return origin + d * min(1.0, max_length / max(np.linalg.norm(d), 1e-6))

        target = limit(stance, 0.45)
        target = limit(centre[side][:2], c["max_step_length"])
        b = M.body("calcn" + side).id
        self.swing = dict(side=side, t=0.0, start=D.xpos[b].copy(),
                          target=target - centre[side][:2] + D.xpos[b][:2])
        self.n_steps += 1

    def _swing_acceleration(self, b, v):
        """Track a minimum-jerk path from lift-off to the step target."""
        q, T, c = self.swing, self.step_time, self.cfg
        ground, kp = self.sole_height[b], c["swing_stiffness"]
        x = min(q["t"] / T, 1.0)
        f = 10*x**3 - 15*x**4 + 6*x**5
        df = (30*x**2 - 60*x**3 + 30*x**4) / T
        p, vd = q["start"].copy(), np.zeros(3)
        p[:2] += f * (q["target"] - q["start"][:2])
        vd[:2] = df * (q["target"] - q["start"][:2])
        p[2] = (q["start"][2] * (1 - f) + (ground - 0.004) * f
                + c["step_height"] * np.sin(np.pi * x) ** 2)
        if x < 1:
            vd[2] = (c["step_height"] * np.pi / T * np.sin(2 * np.pi * x)
                     + df * (ground - 0.004 - q["start"][2]))
        else:  # late touchdown: keep reaching down
            vd[2] = -0.1
            p[2] = ground - 0.02
        acc = kp * (p - self.D.xpos[b]) + 2 * np.sqrt(kp) * (vd - v)
        return np.clip(acc, -c["max_swing_acc"], c["max_swing_acc"])

    # ---------------------------------------------------------------- control
    def __call__(self):
        """Return the 80 muscle controls for the current state."""
        M, D, c = self.M, self.D, self.cfg
        mujoco.mj_forward(M, D)
        nv, nu = M.nv, M.nu
        self.plan_step()
        stepping = self.swing is not None
        suffix = "_step" if stepping else ""
        w_torso, torso_gains, w_foot, w_com, w_posture = (
            c[k + suffix] for k in ("w_torso", "torso_gains", "w_foot", "w_com", "w_posture"))

        # Dynamics: qacc = a0 + B @ [activations, contact forces].
        H = np.zeros((nv, nv))
        mujoco.mj_fullM(M, D, H)
        H_inv = np.linalg.inv(H)
        moment = self._moment_arms()
        gain = np.array([mujoco.mju_muscleGain(
            D.actuator_length[i], D.actuator_velocity[i], M.actuator_lengthrange[i],
            M.actuator_acc0[i], M.actuator_gainprm[i][:9]) for i in range(nu)])
        passive = np.array([mujoco.mju_muscleBias(
            D.actuator_length[i], M.actuator_lengthrange[i],
            M.actuator_acc0[i], M.actuator_biasprm[i][:9]) for i in range(nu)])
        columns, reg = [moment.T * gain], [np.full(nu, c["w_activation"])]
        lo, hi = [np.zeros(nu)], [np.full(nu, MAX_ACT)]

        # Candidate contact points. Force gets more expensive as a point leaves the ground.
        contact_jacobians, nearness = [], {"_r": [], "_l": []}
        for body, local in self.sole_points:
            side = M.body(body).name[-2:]
            p = D.xpos[body] + D.xmat[body].reshape(3, 3) @ local
            height = max(0.0, p[2] - 0.001)
            in_swing = stepping and side == self.swing["side"]
            near = 0.0 if in_swing else np.exp(-(height / c["contact_height_scale"]) ** 2)
            nearness[side].append(near)
            jp = np.zeros((3, nv))
            mujoco.mj_jac(M, D, jp, None, p, body)
            cone = [jp.T @ (np.array([0, 0, 1.0]) + sg * FRICTION * t)
                    for t in np.eye(3)[:2] for sg in (1, -1)]
            columns.append(np.stack(cone, 1) * FORCE_SCALE)
            lo.append(np.zeros(4))
            hi.append(np.full(4, np.inf))
            reg.append(np.full(4, 300.0 if in_swing else 0.01 + 3.0 * (1 - near)))
            contact_jacobians.append(jp * near)
        lifted = {s: 1 - max(v) for s, v in nearness.items()}

        B = H_inv @ np.concatenate(columns, 1)
        a0 = H_inv @ (moment.T @ passive + D.qfrc_passive - D.qfrc_bias)
        a0, B = self._apply_equality_constraints(H_inv, a0, B)

        A, y = [], []

        def task(J, acc, w):  # ask for J @ qacc = acc with weight w
            A.append(w * (J @ B))
            y.append(w * (acc - J @ a0))

        # Centre of mass over the feet (over the stance foot while stepping).
        jac = np.zeros((3, nv))
        mujoco.mj_jacSubtreeCom(M, D, jac, 0)
        mid = self.foot_midpoint(D)
        if stepping:
            mid[2] = np.mean([self.sole_height[b] for b in self.sole_height]) + 0.003
            mid[:2] = self.foot_centre["_l" if self.swing["side"] == "_r" else "_r"][:2]
        target = (np.array([mid[0], mid[1], mid[2] + self.ref_com_height])
                  + np.array([0.06, 0.06, 0.04]) * self.command[:3])
        kp, kd = c["com_gains"]
        task(jac, kp * (target - D.subtree_com[0]) - kd * (jac @ D.qvel), w_com)

        # Torso orientation.
        jr = np.zeros((3, nv))
        mujoco.mj_jacBody(M, D, None, jr, self.torso)
        R = D.xmat[self.torso].reshape(3, 3)
        E = tilt_matrix(0.25 * self.command[3], 0.25 * self.command[4]) @ self.ref_torso @ R.T
        e = 0.5 * np.array([E[2, 1] - E[1, 2], E[0, 2] - E[2, 0], E[1, 0] - E[0, 1]])
        task(jr, torso_gains[0] * e - torso_gains[1] * (jr @ D.qvel),
             w_torso * float(np.exp(self.command[9])))

        # Joint posture.
        q, v = self.hinge_qpos, self.hinge_dofs
        task(np.eye(nv)[v], POSTURE_GAINS[0] * (self.ref_qpos[q] - D.qpos[q])
             - POSTURE_GAINS[1] * D.qvel[v], w_posture)

        # No slip at contacts; feet flat; swing foot follows its path.
        for j in contact_jacobians:
            task(j, -20.0 * (j @ D.qvel), c["w_contact"])
        for b, R0 in self.ref_sole.items():
            name = M.body(b).name
            side, swinging = name[-2:], stepping and name[-2:] == self.swing["side"]
            jp, jr = np.zeros((3, nv)), np.zeros((3, nv))
            mujoco.mj_jacBody(M, D, jp, jr, b)
            R, up = D.xmat[b].reshape(3, 3), np.array([0, 0, 1.0])
            w = jr @ D.qvel
            acc = 200.0 * np.cross(R @ R0.T @ up, up) - 28.0 * w
            acc[2] = -10.0 * w[2]
            task(jr, acc, 0.5 if swinging else w_foot)
            if swinging:
                if name.startswith("calcn"):
                    task(jp, self._swing_acceleration(b, jp @ D.qvel), c["w_swing"])
            else:
                acc, h, k = -20.0 * (jp @ D.qvel), lifted[side], FLAT_FOOT_STIFFNESS
                acc[2] += (h * k * (self.sole_height[b] - D.xpos[b][2])
                           - h * (2 * np.sqrt(k) - 20) * (jp @ D.qvel)[2])
                task(jp, acc, w_foot)

        # Only activations that can be reached within one control step are allowed.
        dt, act = self.env.dt, np.clip(D.act, 0, MAX_ACT)
        slow = 0.5 + 1.5 * act
        lo[0] = act * np.exp(-dt * 1.0 / (M.actuator_dynprm[:, 1] / slow))
        hi[0] = np.maximum(
            act + (MAX_ACT - act) * (1 - np.exp(-dt / (M.actuator_dynprm[:, 0] * slow))),
            lo[0] + 1e-4)

        reg = np.concatenate(reg)
        A.append(np.diag(reg))
        y.append(np.zeros(reg.size))
        A, y, lo, hi = map(np.concatenate, (A, y, lo, hi))
        x = self.solver(A, y, lo, hi)
        if x is None:
            x = lsq_linear(A, y, (lo, hi), method="bvls", tol=1e-6, max_iter=300).x
        return self._activation_to_control(np.clip(x[:nu], 0, MAX_ACT))

    def _apply_equality_constraints(self, H_inv, a0, B):
        """Project the dynamics onto the model's equality constraints (coupled knee joints)."""
        M, D = self.M, self.D
        rows = np.where(np.asarray(D.efc_type[:D.nefc])
                        == int(mujoco.mjtConstraint.mjCNSTR_EQUALITY))[0]
        if not len(rows):
            return a0, B
        J = np.asarray(D.efc_J)
        if mujoco.mj_isSparse(M):
            dense = np.zeros((D.nefc, M.nv))
            mujoco.mju_sparse2dense(dense, J, D.efc_J_rownnz, D.efc_J_rowadr, D.efc_J_colind)
            J = dense
        else:
            J = J.reshape(D.nefc, M.nv)
        J, aref = J[rows], np.asarray(D.efc_aref)[rows]
        G = H_inv @ J.T @ np.linalg.inv(J @ H_inv @ J.T + np.diag(np.asarray(D.efc_R)[rows]))
        return a0 + G @ (aref - J @ a0), B - G @ (J @ B)

    def _activation_to_control(self, a):
        """Invert the activation dynamics and MyoSuite's sigmoid action mapping."""
        M, act = self.M, self.D.act.copy()
        slow = 0.5 + 1.5 * act
        tau = np.where(a > act, M.actuator_dynprm[:, 0] * slow, M.actuator_dynprm[:, 1] / slow)
        c = np.clip(act + (a - act) * np.maximum(1.0, tau / self.env.dt), 6e-4, MAX_ACT)
        return np.clip(0.5 + np.log(c / (1 - c)) / 5, -1, 1).astype(np.float32)
