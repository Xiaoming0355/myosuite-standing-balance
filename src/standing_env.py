"""High-level environment: an 11-D command every 50 ms, turned into 80 muscle controls."""
from pathlib import Path

import gymnasium as gym
import numpy as np

from controller import StandingController

ROOT = Path(__file__).resolve().parent.parent
CONFIG = ROOT / "configs" / "controller.json"
POLICY = ROOT / "models" / "high_level_policy.npz"
HARD_POSES = ROOT / "models" / "hard_poses.npz"
PUSH_STEPS = 15  # a push lasts 0.15 s


class StandingEnv(gym.Env):
    """reset(options=...) accepts: seed (exact start pose), p (pose noise, 0 = standard pose),
    push (force vector in N on the pelvis, xy) and tp (control step at which the push starts)."""

    DECISION_STEPS = 5  # 10 ms control steps per high-level decision

    def __init__(self, horizon=300, push=0.0, hard_poses=None, p_hard=0.7, pose_noise=0.2,
                 config=CONFIG):
        import myosuite  # noqa: F401  registers the environments
        self.sim = gym.make("myoLegStandRandom-v0", max_episode_steps=4000)
        self.u = self.sim.unwrapped
        self.ctrl = StandingController(self.sim, config)
        self.M, self.D = self.ctrl.M, self.ctrl.D
        self.pelvis = self.M.body("pelvis").id
        self.horizon, self.max_push = horizon, push
        self.p_hard, self.pose_noise = p_hard, pose_noise
        self.hard_poses = np.load(hard_poses)["hard"] if hard_poses else None
        self.rng = np.random.default_rng()
        self.action_space = gym.spaces.Box(-1, 1, (11,), np.float32)
        obs, _ = self.reset(seed=0)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, obs.shape, np.float32)

    def features(self):
        """Task observation plus step phase, capture point, foot, torso and last-command terms."""
        T, M, D = self.ctrl, self.M, self.D
        phase, com = np.zeros(6), D.subtree_com[0]
        if T.swing:
            b = M.body("calcn" + T.swing["side"]).id
            phase[0 if T.swing["side"] == "_r" else 1] = 1
            phase[2] = T.swing["t"] / T.step_time
            phase[3:5] = 3 * (T.swing["target"] - D.xpos[b][:2])
        phase[5] = T.wait / 8
        f = [phase, com - T.foot_midpoint(D), T.capture_point - com[:2]]
        for name in ("calcn_r", "calcn_l", "toes_r", "toes_l"):
            i = M.body(name).id
            f += [D.xpos[i] - com, D.cvel[i][3:], D.xmat[i].reshape(3, 3)[2]]
        f += [D.xmat[T.torso].reshape(3, 3)[2], D.cvel[T.torso][:3], self.last_action]
        return np.concatenate([self.obs, *f]).astype(np.float32)

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        opt, rng = options or {}, self.rng
        p = opt.get("p", self.pose_noise)
        if self.max_push > 0 and "p" not in opt:  # push training: vary the pose noise
            p = self.pose_noise * rng.uniform()
        self.u.joint_random_range = (-p, p)
        self.D.xfrc_applied[:] = 0
        self.ctrl.step_time = self.ctrl.base_step_time
        self.ctrl.command = np.zeros(11)
        self.last_action = np.zeros(11)
        pose = opt.get("seed")
        if pose is None:
            if self.hard_poses is not None and rng.random() < self.p_hard:
                pose = int(rng.choice(self.hard_poses)) + 70000
            else:
                pose = int(rng.integers(10**7, 10**8))
        self.obs, _ = self.sim.reset(seed=pose)
        self.n, self.push, self.push_step = 0, opt.get("push"), -1
        if self.max_push > 0 or self.push is not None:
            default = int(rng.integers(20, max(21, self.horizon - 150)))
            self.push_step = opt.get("tp", default)
        if self.push is None and self.max_push > 0:
            th = rng.uniform(0, 2 * np.pi)
            self.push = rng.uniform(0.2, 1) * self.max_push * np.array([np.cos(th), np.sin(th)])
        self.ctrl.begin_episode()
        return self.features(), {}

    def _apply_push(self):
        if self.n == self.push_step:
            self.D.xfrc_applied[self.pelvis, :2] = self.push
        if self.n == self.push_step + PUSH_STEPS:
            self.D.xfrc_applied[:] = 0

    def _muscle_control(self):
        """Muscle controls, or None if the state has become numerically invalid."""
        try:
            m = self.ctrl()
        except (FloatingPointError, ValueError, np.linalg.LinAlgError):
            return None
        return m if np.isfinite(m).all() else None

    def _after_sim_step(self):
        pass

    def _reward(self, action, fell):
        d = self.D.subtree_com[0] - self.ctrl.foot_midpoint(self.D)
        r = (1.0 - 5 * min(np.hypot(d[0], d[1]), 0.3) - 0.03 * np.sum(action ** 2) / 11
             - 0.02 * np.sum((action - self.last_action) ** 2) / 11 - (15.0 if fell else 0.0))
        return float(r)

    def step(self, action):
        action = np.clip(np.asarray(action, float), -1, 1)
        self.ctrl.command = action
        fell = False
        for _ in range(self.DECISION_STEPS):
            self._apply_push()
            muscles = self._muscle_control()
            if muscles is None:
                fell = True
                break
            self.obs, _, fell, _, _ = self.sim.step(muscles)
            self.n += 1
            self._after_sim_step()
            if fell or self.n >= self.horizon:
                break
        reward = self._reward(action, fell)
        self.last_action = action
        if fell:
            self.D.xfrc_applied[:] = 0
        return self._result(reward, bool(fell))

    def _result(self, reward, fell):
        done = bool(self.n >= self.horizon and not fell)
        return self.features(), reward, fell, done, {"n": self.n}
