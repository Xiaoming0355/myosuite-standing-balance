"""Standing and push recovery with sensory delay, noise and model error.

A condition is policy,delay_ms,predictor(0/1),noise,model_error(0/1); "none" means no RL,
"rl" the released policy, anything else a policy file.

    python src/eval_delay.py "none,100,1,1,1" "rl,100,1,1,1" --out my_delay.json
"""
import argparse
import json
import multiprocessing as mp
import os

import numpy as np

from delay_env import DelayedStandingEnv
from eval_push import push_options
from policy import load_policy, rollout, wilson
from standing_env import POLICY

_env = None  # one environment per process, to save memory


def run(job):
    global _env
    policy, (delay_ms, predictor, noise, model_error), options, horizon = job
    if _env is None:
        _env = DelayedStandingEnv()
    e = _env
    e.delay, e.predictor, e.noise = delay_ms // 10, predictor, noise
    e.model_error, e.horizon = model_error, horizon
    e.surprise = getattr(policy, "uses_surprise", False)
    return rollout(e, policy, options)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("conditions", nargs="+")
    p.add_argument("--n", type=int, default=300, help="random poses per condition")
    p.add_argument("--dirs", type=int, default=16)
    p.add_argument("--forces", default="0,50,100,150,200,250,300,350")
    p.add_argument("--seed0", type=int, default=2400000)
    p.add_argument("--workers", type=int, default=min(11, os.cpu_count()))
    p.add_argument("--out")
    a = p.parse_args()
    assert not (a.out and os.path.exists(a.out)), "output exists"
    forces = [float(x) for x in a.forces.split(",")]
    poses = [({"seed": a.seed0 + i}, 1000) for i in range(a.n)]
    pushes, meta = push_options(forces, a.dirs, 1, a.seed0 + 50000, np.random.default_rng(a.seed0))
    jobs = poses + [(o, o["tp"] + 515) for o in pushes]
    result = []
    with mp.get_context("spawn").Pool(a.workers) as pool:
        for c in a.conditions:
            name, ms, pred, noise, err = c.split(",")
            policy = load_policy(POLICY if name == "rl" else name)
            setting = (int(ms), bool(int(pred)), float(noise), bool(int(err)))
            r = pool.map(run, [(policy, setting, *j) for j in jobs], chunksize=1)
            ok = np.array([x[1] for x in r], int)
            pose, push = ok[:a.n], ok[a.n:]
            result.append(dict(
                policy=os.path.basename(name), delay_ms=setting[0], predictor=setting[1],
                noise=setting[2], model_error=setting[3], poses=pose.tolist(),
                push_force=meta[:, 0].tolist(), push_ok=push.tolist()))
            rate, lo, hi = wilson(pose.sum(), a.n)
            print(f"{c}: poses {rate:.1f}% ({lo:.1f}-{hi:.1f}) | " + "  ".join(
                f"{f:.0f} N {push[meta[:, 0] == f].sum()}/{a.dirs}" for f in forces), flush=True)
    if a.out:
        with open(a.out, "w") as f:
            json.dump(result, f)
