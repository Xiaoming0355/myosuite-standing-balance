"""Train the high-level policy from scratch on random start poses.

    python src/train.py --out runs/hl1
    python src/scale_policy.py runs/hl1/last.npz 0.5 runs/hl1/last_half.npz

The released policy is this run's last.npz with its output scaled by 0.5.
Training poses use seeds >= 1e6, development evaluation 600000+, final tests 2000000+.
"""
import argparse
import os

import numpy as np
import torch

from policy import VecEnv
from ppo import Settings, make_net, train
from standing_env import HARD_POSES


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--envs", type=int, default=16)
    p.add_argument("--rollout", type=int, default=128)
    p.add_argument("--minutes", type=float, default=90)
    p.add_argument("--updates", type=int, default=10**6)
    p.add_argument("--eval-episodes", type=int, default=96)
    p.add_argument("--seed", type=int, default=1)
    a = p.parse_args()
    os.makedirs(a.out)
    torch.manual_seed(a.seed)
    torch.set_num_threads(4)

    vec = VecEnv(a.envs, dict(horizon=300, hard_poses=str(HARD_POSES), p_hard=0.7), a.seed)
    n_obs, rng = vec.reset().shape[1], np.random.default_rng(a.seed)
    actor, critic = make_net(n_obs, 11), make_net(n_obs, 1)
    actor[4].weight.data *= 0.01  # start at the hand-designed controller
    actor[4].bias.data.zero_()

    # Observation statistics from small random commands, then kept fixed.
    X = np.concatenate([vec.step(np.clip(rng.normal(0, 0.3, (a.envs, 11)), -1, 1))[0]
                        for _ in range(100)])
    mean, std = X.mean(0), X.std(0) + 1e-3

    options, horizon = [{"seed": 600000 + i} for i in range(a.eval_episodes)], 400

    def evaluate(policy):
        r = vec.evaluate(policy, options, horizon)
        rate, length = r[:, 1].mean(), r[:, 0].mean()
        return rate + 0.1 * length / horizon, f"stood 4 s {100*rate:.1f}%, mean {length/100:.2f}s"

    train(vec, actor, critic, mean, std, evaluate, a.out,
          Settings(rollout=a.rollout, minutes=a.minutes, updates=a.updates))
    vec.close()


if __name__ == "__main__":
    main()
