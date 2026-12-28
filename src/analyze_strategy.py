"""Ankle vs. hip strategy and muscle timing after pushes in four directions.

    python src/analyze_strategy.py --out my_strategy.json

Part 1 (no delay): peak change of joint torque in the first 0.3 s, for 50-300 N pushes.
Part 2: muscle onset for 100 N pushes at several delays. Each episode is run twice, with and
without the push but with identical sensor noise, so any difference in activation is caused by
the push. Onset = activation difference > 0.02 for at least 30 ms.
"""
import argparse
import json
import multiprocessing as mp
import os

import numpy as np

from delay_env import DelayedStandingEnv
from policy import load_policy
from standing_env import POLICY

DIRECTIONS = {"forward": (0, -1), "backward": (0, 1), "left": (1, 0), "right": (-1, 0)}
FORCES = [50, 100, 150, 200, 250, 300]
MUSCLES = {
    "Tibialis anterior": ["tibant"], "Gastrocnemius": ["gaslat", "gasmed"],
    "Rectus femoris": ["recfem"], "Hamstrings": ["bflh", "semimem", "semiten"],
    "Iliopsoas": ["iliacus", "psoas"], "Gluteus maximus": ["glmax1", "glmax2", "glmax3"]}
# name: (delay in 10 ms steps, predictor, noise, model error)
DELAYS = {"0": (0, False, 0.0, False), "50": (5, True, 0.0, False), "100": (10, True, 0.0, False),
          "150": (15, True, 0.0, False), "100 noisy": (10, True, 1.0, True)}
_env = None


def record(job):
    """Per-step ankle/hip torques, step count and activations around the push onset."""
    global _env
    (delay, predictor, noise, error), force, direction, seed, tp, after = job
    if _env is None:
        _env = DelayedStandingEnv()
    e = _env
    M, D = e.M, e.D
    e.delay, e.predictor, e.noise, e.model_error, e.horizon = delay, predictor, noise, error, tp + after
    joints = ("ankle_angle", "hip_flexion", "hip_adduction")
    dofs = [M.jnt_dofadr[M.joint(j + s).id] for j in joints for s in ("_r", "_l")]
    policy, sim, rows = load_policy(POLICY), e.sim, []

    class Recorder:
        def __getattr__(self, name):
            return getattr(sim, name)

        def step(self, a):
            out = sim.step(a)
            rows.append(np.r_[D.qfrc_actuator[dofs], e.ctrl.n_steps, D.act])
            return out

    push = force * np.array(DIRECTIONS[direction], float)
    obs, done = e.reset(options={"seed": seed, "p": 0.0, "tp": tp, "push": push})[0], False
    e.sim = Recorder()
    try:
        while not done:
            obs, _, fell, timeout, _ = e.step(policy(obs))
            done = fell or timeout
    finally:
        e.sim = sim
    X = np.full((tp + after, 87), np.nan)
    X[:len(rows)] = rows
    return X[tp - 50:]


def onset(diff):
    """Onset times in ms, one per row; NaN if there is none in the first 0.4 s."""
    h = diff[:, 50:90] > 0.02
    run = h[:, :-2] & h[:, 1:-1] & h[:, 2:]
    return np.where(run.any(1), run.argmax(1) * 10 + 10.0, np.nan)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=min(10, os.cpu_count()))
    p.add_argument("--out")
    a = p.parse_args()
    assert not (a.out and os.path.exists(a.out)), "output exists"
    jobs1 = [(DELAYS["0"], f, d, 2800000 + k, 150 + 7 * k, 300)
             for d in DIRECTIONS for f in FORCES for k in range(8)]
    jobs2 = [(s, f, d, 2900100 + k, 150 + 7 * k, 200) for s in DELAYS.values()
             for f, d in ((0, "forward"), (100, "forward"), (100, "backward")) for k in range(12)]
    with mp.get_context("spawn").Pool(a.workers) as pool:
        R = pool.map(record, jobs1 + jobs2, chunksize=1)
    out = {"torque": {}, "onset_ms": {}}

    X = np.array(R[:len(jobs1)]).reshape(4, len(FORCES), 8, 350, 87)
    for i, d in enumerate(DIRECTIONS):
        hip = slice(2, 4) if i < 2 else slice(4, 6)  # flexion or adduction
        row = {"force": FORCES}
        for name, cols in (("ankle", slice(0, 2)), ("hip", hip)):
            q = X[i][..., cols]
            change = np.abs(q[:, :, 50:80] - np.nanmean(q[:, :, :50], 2, keepdims=True))
            row[name] = np.nanmax(change, 2).max(-1).mean(-1).round(1).tolist()
        n = X[i][..., 6]
        row["step_rate"] = (n[..., 49:] > n[..., 49:50]).any(-1).mean(-1).tolist()
        out["torque"][d] = row
        print(d, row)

    from delay_env import mujoco
    env = DelayedStandingEnv()
    names = [mujoco.mj_id2name(env.M, mujoco.mjtObj.mjOBJ_ACTUATOR, i) for i in range(env.M.nu)]
    X = np.array(R[len(jobs1):]).reshape(len(DELAYS), 3, 12, 250, 87)[..., 7:]
    for c, cond in enumerate(DELAYS):
        out["onset_ms"][cond] = {}
        for i, d in ((1, "forward"), (2, "backward")):
            res = {}
            for m, parts in MUSCLES.items():
                t = np.concatenate([onset((X[c, i] - X[c, 0])[:, :, [names.index(k + s) for k in parts]]
                                          .mean(-1)) for s in ("_r", "_l")])
                found = np.isfinite(t)
                res[m] = (None if found.mean() < 0.75 else
                          dict(median=float(np.nanmedian(t)), min=float(np.nanmin(t)),
                               max=float(np.nanmax(t))))
            out["onset_ms"][cond][d] = res
            print(cond, d, {k: v and v["median"] for k, v in res.items()})
    if a.out:
        with open(a.out, "w") as f:
            json.dump(out, f, indent=1)
