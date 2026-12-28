"""Random start poses, 10 s: controller alone vs. controller + RL on the same poses.

    python src/eval_poses.py --n 600 --out my_poses.json
"""
import argparse
import json
import os

from policy import VecEnv, load_policy, wilson
from standing_env import POLICY

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--policy", default=str(POLICY))
    p.add_argument("--n", type=int, default=600)
    p.add_argument("--seed0", type=int, default=2000000)
    p.add_argument("--workers", type=int, default=min(16, os.cpu_count()))
    p.add_argument("--out")
    a = p.parse_args()
    assert not (a.out and os.path.exists(a.out)), "output exists"
    vec = VecEnv(a.workers, dict(horizon=1000))
    options, result = [{"seed": a.seed0 + i} for i in range(a.n)], {}
    for name, path in (("controller", "none"), ("controller + RL", a.policy)):
        r = vec.evaluate(load_policy(path), options, 1000)
        result[name] = r.tolist()
        rate, lo, hi = wilson(r[:, 1].sum(), a.n)
        print(f"{name:16s} stood 10 s: {rate:.1f}% (95% CI {lo:.1f}-{hi:.1f}), "
              f"mean {r[:, 0].mean()/100:.2f} s", flush=True)
    vec.close()
    x, y = ([e[1] for e in result[k]] for k in result)
    print(f"RL saved {sum(v > u for u, v in zip(x, y))} poses "
          f"and lost {sum(v < u for u, v in zip(x, y))}")
    if a.out:
        with open(a.out, "w") as f:
            json.dump(result, f)
