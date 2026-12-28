"""Find start poses where the controller without RL falls within 3 s (used for training).

    python src/collect_hard_poses.py hard_poses.npz --n 5000
"""
import argparse
import os

import numpy as np

from policy import VecEnv, zero_policy

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out")
    p.add_argument("--n", type=int, default=5000)
    p.add_argument("--workers", type=int, default=16)
    a = p.parse_args()
    assert not os.path.exists(a.out), "output exists"
    seeds = np.arange(1000000, 1000000 + a.n)
    vec = VecEnv(a.workers, dict(horizon=300))
    # Stored seeds are offset by 70000 from the pose seed; StandingEnv.reset adds it back.
    r = vec.evaluate(zero_policy, [{"seed": int(s) + 70000} for s in seeds], 300)
    vec.close()
    np.savez_compressed(a.out, hard=seeds[r[:, 1] == 0])
    print(f"{int((r[:, 1] == 0).sum())} of {a.n} poses are hard")
