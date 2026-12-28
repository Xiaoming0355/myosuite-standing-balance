"""Push recovery: 0.15 s horizontal push on the pelvis, then 5 more seconds of standing.

    python src/eval_push.py --out my_push.json
"""
import argparse
import json
import os

import numpy as np

from policy import VecEnv, load_policy
from standing_env import POLICY


def push_options(forces, n_dirs, reps, seed0, rng):
    """Standard pose, evenly spaced directions, random onset between 1 and 2 s."""
    options, meta = [], []
    for _ in range(reps):
        for f in forces:
            for d in range(n_dirs):
                th, tp = 2 * np.pi * d / n_dirs, int(rng.integers(100, 200))
                options.append({"seed": seed0 + len(options), "p": 0.0, "tp": tp,
                                "push": f * np.array([np.cos(th), np.sin(th)])})
                meta.append((f, th, tp))
    return options, np.array(meta)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--policy", default=str(POLICY))
    p.add_argument("--forces", default="100,150,200,250,300,350,400")
    p.add_argument("--dirs", type=int, default=16)
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--seed0", type=int, default=2500000)
    p.add_argument("--workers", type=int, default=min(16, os.cpu_count()))
    p.add_argument("--out")
    a = p.parse_args()
    assert not (a.out and os.path.exists(a.out)), "output exists"
    forces = [float(x) for x in a.forces.split(",")]
    options, meta = push_options(forces, a.dirs, a.reps, a.seed0, np.random.default_rng(a.seed0))
    vec, result = VecEnv(a.workers, dict(horizon=700)), {"meta": meta.tolist()}
    for name, path in (("controller", "none"), ("controller + RL", a.policy)):
        r = vec.evaluate(load_policy(path), options, 700)
        ok = (r[:, 1] > 0) | (r[:, 0] >= meta[:, 2] + 515)
        result[name] = ok.astype(int).tolist()
        print(f"{name:16s} " + "  ".join(
            f"{f:.0f} N {100*ok[meta[:, 0] == f].mean():.0f}%" for f in forces), flush=True)
    vec.close()
    if a.out:
        with open(a.out, "w") as f:
            json.dump(result, f)
