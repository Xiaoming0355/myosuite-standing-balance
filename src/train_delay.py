"""Fine-tune the released policy with 100 ms delay, predictor, sensor noise and model error.

    python src/train_delay.py --out runs/anchored_s1 --updates 220
    python src/train_delay.py --out runs/loose_s1 --updates 220 --anchor 0.02 --std 0.3 --lr 3e-4

On average neither setting beat the original policy (see docs/robustness.md). The network also
receives a "surprise" signal: sensed minus predicted pelvis velocity.
"""
import argparse
import os

import numpy as np
import torch

from policy import VecEnv, load_checkpoint
from ppo import Settings, make_net, set_layers, train
from standing_env import HARD_POSES, POLICY


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--anchor", type=float, default=1.0)
    p.add_argument("--std", type=float, default=0.15)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--envs", type=int, default=11)
    p.add_argument("--rollout", type=int, default=160)
    p.add_argument("--minutes", type=float, default=170)
    p.add_argument("--updates", type=int, default=10**6)
    p.add_argument("--eval-episodes", type=int, default=176)
    p.add_argument("--seed", type=int, default=1)
    a = p.parse_args()
    os.makedirs(a.out)
    torch.manual_seed(a.seed)
    torch.set_num_threads(4)

    vec = VecEnv(a.envs, dict(delay=10, predictor=True, noise=1.0, model_error=True, surprise=True,
                              horizon=350, push=300.0, hard_poses=str(HARD_POSES), p_hard=0.2),
                 a.seed)
    n_obs = vec.reset().shape[1]
    actor_l, critic_l, mean, std = load_checkpoint(POLICY)
    extra = n_obs - len(mean)

    def pad(layers):  # zero weights for the new inputs: the start equals the original policy
        (w, b), *rest = layers
        return [(np.concatenate([w, np.zeros((len(w), extra), w.dtype)], 1), b), *rest]

    actor, critic, anchor = make_net(n_obs, 11), make_net(n_obs, 1), make_net(n_obs, 11)
    set_layers(actor, pad(actor_l))
    set_layers(critic, pad(critic_l))
    set_layers(anchor, pad(actor_l))
    mean = np.concatenate([mean, np.zeros(extra)])
    std = np.concatenate([std, [0.1, 0.1, 0.1, 0.3, 0.3, 0.3]])

    # Half random poses, half pushes of 100-300 N in 8 directions.
    half = a.eval_episodes // 2
    options = [{"seed": 600000 + i, "p": 0.2, "tp": 10**6, "push": np.zeros(2)}
               for i in range(half)]
    for i in range(a.eval_episodes - half):
        direction = np.array([np.cos(i * np.pi / 4), np.sin(i * np.pi / 4)])
        options.append({"seed": 610000 + i, "p": 0.0, "tp": 120,
                        "push": (100.0 + 50 * ((i // 8) % 5)) * direction})

    def evaluate(policy):
        r = vec.evaluate(policy, options, 420)
        pose, push = r[:half, 1].mean(), r[half:, 1].mean()
        return float(pose + push) / 2, f"poses {100*pose:.1f}%, pushes {100*push:.1f}%"

    train(vec, actor, critic, mean, std, evaluate, a.out,
          Settings(rollout=a.rollout, minibatch=440, lr=a.lr, max_lr=5e-4, init_std=a.std,
                   entropy=0.0, anchor=a.anchor, critic_warmup=5, joint_grad_clip=False,
                   eval_every=30, minutes=a.minutes, updates=a.updates), anchor_net=anchor)
    vec.close()


if __name__ == "__main__":
    main()
