"""Standing with delayed and noisy sensing.

The simulated body is unchanged. The controller and the policy only see an estimated state:
  predictor=False  the delayed state is used as if it were current;
  predictor=True   an internal model replays the muscle commands sent since the delayed state
                   (an efference copy) to predict the current state. It does not know about pushes.
Muscle activation is treated as known, because it follows from the controller's own commands.
"""
import os
import tempfile

import mujoco
import numpy as np

from standing_env import StandingEnv

# Sensor noise (standard deviations), drawn independently every 10 ms.
# These levels are chosen by hand, not fitted to human data.
NOISE = dict(joint_angle=np.radians(0.5), joint_velocity=np.radians(5.0),
             pelvis_position=0.002, pelvis_orientation=np.radians(0.25),
             pelvis_velocity=0.02, pelvis_angular_velocity=np.radians(2.5))


def copy_with_small_arena(M, arena=40_000_000):
    """Copy a model with a smaller memory arena (MyoSuite reserves 1.3 GB per MjData).

    MuJoCo has no setter for this field, so the size is patched in the binary model file.
    """
    buf = np.zeros(mujoco.mj_sizeModel(M), np.uint8)
    mujoco.mj_saveModel(M, None, buf)
    old = np.frombuffer(np.int64(M.narena).tobytes(), np.uint8)
    at = [i for i in range(4000) if (buf[i:i + 8] == old).all()]
    assert len(at) == 1, "arena size not found in the model header"
    buf[at[0]:at[0] + 8] = np.frombuffer(np.int64(arena).tobytes(), np.uint8)
    fd, path = tempfile.mkstemp(suffix=".mjb")
    os.write(fd, buf.tobytes())
    os.close(fd)
    try:
        m = mujoco.MjModel.from_binary_path(path)
    finally:
        os.remove(path)
    assert m.narena == arena and m.nq == M.nq and np.array_equal(m.body_mass, M.body_mass)
    return m


class DelayedStandingEnv(StandingEnv):
    def __init__(self, delay=0, predictor=False, noise=0.0, model_error=False, surprise=False,
                 **kw):
        """delay is in 10 ms steps; noise scales NOISE; model_error makes the internal model
        5% heavier and 10% weaker; surprise appends sensed-minus-predicted pelvis velocity."""
        self.delay, self.predictor, self.noise = delay, predictor, noise
        self.model_error, self.surprise = model_error, surprise
        self.est, self.live = None, False
        super().__init__(**kw)

    def _build_internal_model(self):
        self.model_wrong = m = copy_with_small_arena(self.M)
        self.est = mujoco.MjData(m)
        m.body_mass[:] *= 1.05
        m.body_inertia[:] *= 1.05
        m.actuator_gainprm[:, 2] *= 0.9
        m.actuator_biasprm[:, 2] *= 0.9
        # Coupled knee joints follow their driving joint, so noise must not break the coupling.
        M, self.couplings = self.M, []
        for i in range(M.neq):
            if M.eq_type[i] == mujoco.mjtEq.mjEQ_JOINT and M.eq_obj2id[i] >= 0:
                a, b = M.eq_obj1id[i], M.eq_obj2id[i]
                qa, qb = M.jnt_qposadr[a], M.jnt_qposadr[b]
                self.couplings.append((qa, M.jnt_dofadr[a], qb, M.jnt_dofadr[b],
                                       M.eq_data[i][:5].copy(), M.qpos0[qa], M.qpos0[qb]))

    def _sense(self):
        """Record the (noisy) state at this instant; it is used after the delay."""
        q, v = self.D.qpos.copy(), self.D.qvel.copy()
        if self.noise > 0:
            k, normal, C = self.noise, self.noise_rng.normal, self.ctrl
            driven = {c[1] for c in self.couplings}
            h = [i for i in range(len(C.hinge_dofs)) if C.hinge_dofs[i] not in driven]
            q[C.hinge_qpos[h]] += k * NOISE["joint_angle"] * normal(size=len(h))
            v[C.hinge_dofs[h]] += k * NOISE["joint_velocity"] * normal(size=len(h))
            q[:3] += k * NOISE["pelvis_position"] * normal(size=3)
            v[:3] += k * NOISE["pelvis_velocity"] * normal(size=3)
            v[3:6] += k * NOISE["pelvis_angular_velocity"] * normal(size=3)
            quat = q[3:7].copy()
            mujoco.mju_quatIntegrate(quat, k * NOISE["pelvis_orientation"] * normal(size=3), 1.0)
            q[3:7] = quat
            for qa, da, qb, db, poly, qa0, qb0 in self.couplings:
                x = q[qb] - qb0
                q[qa] = qa0 + np.polyval(poly[::-1], x)
                v[da] = v[db] * np.polyval(np.polyder(poly[::-1]), x)
        self.history.append((q, v, self.D.act.copy()))

    def _estimate(self):
        """Fill self.est with the controller's belief about the current state."""
        if self.estimated_at == self.n:
            return
        D, E, M = self.D, self.est, self.M
        k = max(0, self.n - self.delay)
        q, v, act = self.history[k]
        E.qpos[:], E.qvel[:] = q, v
        E.qacc_warmstart[:] = D.qacc_warmstart if self.delay == 0 else 0
        E.time = D.time
        if self.predictor and k < self.n:
            E.act[:] = act
            for j in range(k, self.n):
                E.ctrl[:] = self.sent[j]
                for _ in range(int(self.u.frame_skip)):
                    mujoco.mj_step(self.model_wrong if self.model_error else M, E)
            if not np.isfinite(E.qpos).all():
                raise FloatingPointError("prediction diverged")
        E.act[:] = D.act
        E.time = D.time
        mujoco.mj_forward(M, E)
        self.estimated_at = self.n
        self.predicted[self.n] = E.qvel[:6].copy()

    def _with_surprise(self, f):
        if not self.surprise:
            return f
        x = []
        if self.live:
            k = max(0, self.n - self.delay)
            x = [self.history[j][1][:6] - self.predicted[j]
                 for j in range(max(0, k - 4), k + 1) if j in self.predicted]
        return np.concatenate([f, np.mean(x, 0) if x else np.zeros(6)]).astype(np.float32)

    def features(self):
        if not self.live:
            return self._with_surprise(super().features())
        D, obs = self.D, self.obs
        d = self.u.get_obs_dict(self.M, self.est)
        self.D, self.obs = self.est, np.concatenate([np.ravel(d[k]) for k in self.u.obs_keys])
        try:
            return self._with_surprise(super().features())
        finally:
            self.D, self.obs = D, obs

    def reset(self, *, seed=None, options=None):
        if self.est is None:
            self._build_internal_model()
        self.live, self.ctrl.D = False, self.D
        super().reset(seed=seed, options=options)
        s = (options or {}).get("seed")
        self.noise_rng = np.random.default_rng(s if s is not None else self.rng.integers(2**31))
        self.history, self.sent, self.predicted, self.estimated_at = [], [], {}, -1
        self._sense()
        self._estimate()
        self.live, self.ctrl.D = True, self.est
        self.ctrl.begin_episode()
        return self.features(), {}

    def _muscle_control(self):
        try:
            self._estimate()
        except FloatingPointError:
            return None
        return super()._muscle_control()

    def _after_sim_step(self):
        self.sent.append(self.D.ctrl.copy())
        self._sense()

    def _result(self, reward, fell):
        zero = np.zeros(self.observation_space.shape, np.float32)  # unused after a fall
        if fell:
            return zero, reward, True, False, {"n": self.n}
        try:
            self._estimate()
        except FloatingPointError:
            return zero, reward - 15, True, False, {"n": self.n}
        return self.features(), reward, False, bool(self.n >= self.horizon), {"n": self.n}
