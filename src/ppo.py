"""PPO for the high-level policy, with a KL-adaptive learning rate."""
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.distributions import Normal

from policy import Policy, save_checkpoint


@dataclass
class Settings:
    rollout: int = 128          # decisions per environment and update
    minibatch: int = 512
    epochs: int = 8
    gamma: float = 0.98
    lam: float = 0.95
    clip: float = 0.2
    lr: float = 3e-4
    max_lr: float = 1e-3
    init_std: float = 0.35
    entropy: float = 0.001
    anchor: float = 0.0         # penalty on the squared distance to the initial policy
    critic_warmup: int = 3      # updates that train only the critic
    joint_grad_clip: bool = True
    eval_every: int = 25
    minutes: float = 90
    updates: int = 10**6


def make_net(n_in, n_out):
    return nn.Sequential(nn.Linear(n_in, 256), nn.Tanh(), nn.Linear(256, 256), nn.Tanh(),
                         nn.Linear(256, n_out))


def get_layers(net):
    return [(net[i].weight.detach().numpy().copy(), net[i].bias.detach().numpy().copy())
            for i in (0, 2, 4)]


def set_layers(net, layers):
    with torch.no_grad():
        for i, (w, b) in zip((0, 2, 4), layers):
            net[i].weight.copy_(torch.as_tensor(w))
            net[i].bias.copy_(torch.as_tensor(b))


def train(vec, actor, critic, mean, std, evaluate, out, cfg, anchor_net=None):
    """evaluate(policy) returns (score, text). Writes best.npz and last.npz to out."""
    out, t0 = Path(out), time.time()
    log_std = nn.Parameter(torch.full((11,), float(np.log(cfg.init_std))))
    actor_params = [*actor.parameters(), log_std]
    opt = torch.optim.Adam([{"params": actor_params, "lr": cfg.lr},
                            {"params": critic.parameters(), "lr": 1e-3}], eps=1e-5)
    lr, best = cfg.lr, -1.0
    T, n = cfg.rollout, vec.n
    lengths, stood = [], []

    def norm(x):
        return torch.tensor(np.clip((x - mean) / std, -10, 10), dtype=torch.float32)

    def save(name):
        save_checkpoint(out / f"{name}.npz", get_layers(actor), get_layers(critic), mean, std)

    def checkpoint(tag):
        nonlocal best
        score, text = evaluate(Policy(get_layers(actor), mean, std))
        if score > best:
            best = score
            save("best")
            text += "  *"
        print(f"[eval] {tag}: {text}  {time.time()-t0:.0f}s", flush=True)

    checkpoint("start")
    obs = vec.reset()
    for update in range(1, cfg.updates + 1):
        # Collect experience.
        X, U, LP, V, R, DONE = [], [], [], [], [], []
        for _ in range(T):
            x = norm(obs)
            with torch.no_grad():
                dist = Normal(actor(x), log_std.exp())
                u = dist.sample()
                logp, v = dist.log_prob(u).sum(-1), critic(x)[:, 0]
            obs, r, fell, timeout, final, steps = vec.step(u.numpy())
            r = torch.tensor(r * 0.1, dtype=torch.float32)
            if timeout.any():  # bootstrap episodes that ended only because time ran out
                with torch.no_grad():
                    r = r + (cfg.gamma * critic(norm(final))[:, 0]
                             * torch.tensor(timeout, dtype=torch.float32))
            for i in np.where(fell | timeout)[0]:
                lengths.append(steps[i])
                stood.append(not fell[i])
            for buf, val in zip((X, U, LP, V, R), (x, u, logp, v, r)):
                buf.append(val)
            DONE.append(torch.tensor(fell | timeout, dtype=torch.float32))

        # Generalised advantage estimation.
        with torch.no_grad():
            next_v = critic(norm(obs))[:, 0]
        adv, g = torch.zeros(T, n), torch.zeros(n)
        for t in reversed(range(T)):
            g = (R[t] + cfg.gamma * next_v * (1 - DONE[t]) - V[t]
                 + cfg.gamma * cfg.lam * (1 - DONE[t]) * g)
            adv[t], next_v = g, V[t]
        X, U, LP = torch.cat(X), torch.cat(U), torch.cat(LP)
        returns, adv = (adv + torch.stack(V)).reshape(-1), adv.reshape(-1)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        if anchor_net is not None:
            with torch.no_grad():
                anchor_mu = anchor_net(X)

        # Optimise.
        kl, policy_on = [], 0.0 if update <= cfg.critic_warmup else 1.0
        for _ in range(cfg.epochs):
            for b in torch.randperm(len(X)).split(cfg.minibatch):
                mu = actor(X[b])
                dist = Normal(mu, log_std.exp())
                log_ratio = dist.log_prob(U[b]).sum(-1) - LP[b]
                ratio = log_ratio.exp()
                kl.append(float((ratio - 1 - log_ratio).mean().detach()))
                policy_loss = -torch.min(
                    ratio * adv[b], ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * adv[b]).mean()
                if cfg.entropy:
                    policy_loss = policy_loss - cfg.entropy * dist.entropy().sum(-1).mean()
                if anchor_net is not None:
                    policy_loss = policy_loss + cfg.anchor * (mu - anchor_mu[b]).pow(2).mean()
                loss = policy_on * policy_loss + (critic(X[b])[:, 0] - returns[b]).pow(2).mean()
                opt.zero_grad()
                loss.backward()
                if cfg.joint_grad_clip:
                    nn.utils.clip_grad_norm_([*actor_params, *critic.parameters()], 0.5)
                else:
                    nn.utils.clip_grad_norm_(actor_params, 0.5)
                    nn.utils.clip_grad_norm_(critic.parameters(), 0.5)
                opt.step()
            if np.mean(kl[-4:]) > 0.03:
                break
        if np.mean(kl) > 0.02:
            lr = max(lr / 1.5, 1e-5)
        elif np.mean(kl) < 0.006 and (update > cfg.critic_warmup or anchor_net is None):
            lr = min(lr * 1.2, cfg.max_lr)
        opt.param_groups[0]["lr"] = lr

        if update % 5 == 0:
            print(f"update {update}  stood {100*np.mean(stood[-200:]):.0f}%  "
                  f"mean {np.mean(lengths[-200:])/100:.2f}s  kl {np.mean(kl):.4f}  "
                  f"lr {lr:.1e}  {time.time()-t0:.0f}s", flush=True)
        # Wall-clock limit: if the computer sleeps, the sleeping time counts too.
        end = update == cfg.updates or time.time() - t0 > 60 * cfg.minutes
        if update % cfg.eval_every == 0 or end:
            checkpoint(f"update {update}")
        if end:
            break
    save("last")
