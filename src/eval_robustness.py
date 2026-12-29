"""Sensory delay x muscle weakness: the controller alone vs. controller + RL on the same episodes.

    python src/eval_robustness.py --out my_robustness.json        (about 6 h with 11 workers)

"poses": 300 random start poses and 192 pushes (50-300 N) in 9 delay x strength conditions.
"pushes": 640 pushes (100-200 N, 16 directions, 8 start states) in the 4 corner conditions.
All runs use the predictor, sensor noise and model error of delay_env.py. Weakness scales the
active force of every muscle; the controller knows the new strength.
"""
import argparse
import json
import multiprocessing as mp
import os

import numpy as np

from delay_env import DelayedStandingEnv
from policy import load_policy
from standing_env import POLICY

COLUMNS = ["steps_survived", "stood", "steps_taken", "steps_taken_1s", "first_step_ms",
           "ankle_torque", "hip_flexion_torque", "hip_adduction_torque",
           "ankle_angle", "hip_flexion_angle", "hip_adduction_angle"]
JOINTS = ("ankle_angle", "hip_flexion", "hip_adduction")
_env = None  # one environment per process, to save memory


def make_env():
    e = DelayedStandingEnv(predictor=True, noise=1.0, model_error=True)
    e.reset(options={"seed": 1})
    e.full_strength = e.M.actuator_gainprm[:, 2].copy(), e.model_wrong.actuator_gainprm[:, 2].copy()
    e.policies = {"none": load_policy("none"), "rl": load_policy(POLICY)}
    joints = [e.M.joint(j + side).id for j in JOINTS for side in ("_r", "_l")]
    e.joint_dofs = [e.M.jnt_dofadr[j] for j in joints]
    e.joint_qpos = [e.M.jnt_qposadr[j] for j in joints]
    e.real_sim = e.sim
    return e


class Recorder:
    """Wraps the simulator and stores step count, joint torques and angles every 10 ms."""

    def __init__(self, env):
        self.env, self.rows = env, []

    def __getattr__(self, name):
        return getattr(self.env.real_sim, name)

    def step(self, action):
        e, out = self.env, self.env.real_sim.step(action)
        self.rows.append(np.concatenate([[e.ctrl.n_steps], e.D.qfrc_actuator[e.joint_dofs],
                                         np.degrees(e.D.qpos[e.joint_qpos])]))
        return out


def run(job):
    global _env
    policy, delay_ms, strength, options, horizon = job
    if _env is None:
        _env = make_env()
    e = _env
    e.M.actuator_gainprm[:, 2] = strength * e.full_strength[0]
    e.model_wrong.actuator_gainprm[:, 2] = strength * e.full_strength[1]
    e.delay, e.horizon = delay_ms // 10, horizon
    obs, done, act = e.reset(options=options)[0], False, e.policies[policy]
    e.sim = recorder = Recorder(e)
    try:
        while not done:
            obs, _, fell, timeout, info = e.step(act(obs))
            done = fell or timeout
    finally:
        e.sim = e.real_sim

    x, onset = np.array(recorder.rows).reshape(-1, 13), options.get("tp", 0)
    n = x[:, 0]
    before = n[onset - 1] if 0 < onset <= len(n) else 0
    later = np.where(n[onset:] > before)[0]
    peak = [-1.0] * 6  # -1: no push in this episode
    if onset >= 50 and len(x) > onset:  # largest change within 0.3 s, mean of both legs
        change = np.abs(x[onset:onset + 30, 1:] - x[onset - 50:onset, 1:].mean(0)).max(0)
        peak = change.reshape(6, 2).mean(1).tolist()
    return [int(info["n"]), int(not fell), float(n[-1]) if len(n) else 0.0,
            float(n[onset:onset + 100].max() - before) if len(n) > onset else 0.0,
            float(later[0] * 10) if len(later) else -1.0, *[round(float(p), 2) for p in peak]]


def push_job(force, d, seed, onset):
    th = 2 * np.pi * d / 16
    push = force * np.array([np.cos(th), np.sin(th)])
    return {"seed": seed, "p": 0.0, "tp": onset, "push": push}, onset + 515


def episodes(name):
    """Episode options, and (force, direction index, repeat) per episode; force -1 = no push."""
    jobs, meta = [], []
    if name == "poses":
        forces, reps, seed0 = (50, 100, 150, 200, 250, 300), 2, 3150000
        rng = np.random.default_rng(3100000)
        for i in range(300):
            jobs.append(({"seed": 3100000 + i, "p": 0.2}, 1000))
            meta.append((-1, -1, i))
    else:
        forces, reps, seed0 = (100, 125, 150, 175, 200), 8, 3300000
        rng = np.random.default_rng(seed0)
    for r in range(reps):
        for d in range(16):
            onset = int(rng.integers(100, 200))
            for f in forces:
                jobs.append(push_job(f, d, seed0 + 100 * r + d, onset))
                meta.append((f, d, r))
    return jobs, np.array(meta)


def plan():
    grid = [(ms, s) for ms in (100, 150, 200) for s in (1.0, 0.8, 0.6)]
    corners = [(ms, s) for ms in (100, 200) for s in (1.0, 0.6)]
    return [("poses", p, *c) for p in ("none", "rl") for c in grid] + \
           [("pushes", p, *c) for c in corners for p in ("none", "rl")]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=min(11, os.cpu_count()))
    p.add_argument("--out", required=True)
    a = p.parse_args()
    assert not os.path.exists(a.out), "output exists"
    sets = {name: episodes(name) for name in ("poses", "pushes")}
    out = {"columns": COLUMNS, "meta": {k: v[1].tolist() for k, v in sets.items()}, "results": []}
    with mp.get_context("spawn").Pool(a.workers) as pool:
        for name, policy, ms, strength in plan():
            jobs, meta = sets[name]
            rows = pool.map(run, [(policy, ms, strength, *j) for j in jobs], chunksize=1)
            out["results"].append(dict(set=name, policy=policy, delay_ms=ms, strength=strength,
                                       rows=rows))
            with open(a.out, "w") as f:
                json.dump(out, f, separators=(",", ":"))
            ok = np.array(rows)[:, 1]
            print(f"{name} {policy} {ms} ms {strength:.0%}: " + "  ".join(
                f"{'poses' if f < 0 else f'{f} N'} {100 * ok[meta[:, 0] == f].mean():.0f}%"
                for f in np.unique(meta[:, 0])), flush=True)
