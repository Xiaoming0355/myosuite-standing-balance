"""Policy files, policy evaluation in NumPy, and parallel environments."""
import multiprocessing as mp

import numpy as np

from standing_env import StandingEnv


class Policy:
    """Two-layer tanh network with fixed observation normalisation."""

    def __init__(self, layers, mean, std):
        self.layers, self.mean, self.std = layers, mean, std

    def __call__(self, obs):
        x = np.clip((obs - self.mean) / self.std, -10, 10)
        for i, (w, b) in enumerate(self.layers):
            x = w @ x + b
            if i < len(self.layers) - 1:
                x = np.tanh(x)
        return np.clip(x, -1, 1)

    @property
    def uses_surprise(self):
        return len(self.mean) > 219


def zero_policy(obs):
    """No high-level command: the hand-designed controller on its own."""
    return np.zeros(11)


def save_checkpoint(path, actor, critic, mean, std):
    """actor and critic are lists of (weight, bias) arrays. Plain .npz, no pickled objects."""
    out = dict(mean=mean, std=std)
    for name, layers in (("actor", actor), ("critic", critic)):
        for i, (w, b) in enumerate(layers):
            out[f"{name}_w{i}"], out[f"{name}_b{i}"] = w, b
    np.savez_compressed(path, **out)


def load_checkpoint(path):
    with np.load(path) as z:
        d = {k: z[k] for k in z.files}
    layers = {n: [(d[f"{n}_w{i}"], d[f"{n}_b{i}"]) for i in range(3)] for n in ("actor", "critic")}
    return layers["actor"], layers["critic"], d["mean"], d["std"]


def load_policy(path):
    """Load a policy file; the name "none" gives the controller without RL."""
    if str(path) == "none":
        return zero_policy
    actor, _, mean, std = load_checkpoint(path)
    return Policy(actor, mean, std)


def rollout(env, policy, options):
    """Run one episode. Returns (control steps survived, still standing)."""
    obs, done = env.reset(options=options)[0], False
    while not done:
        obs, _, fell, timeout, info = env.step(policy(obs))
        done = fell or timeout
    return info["n"], not fell


def wilson(k, n, z=1.96):
    """Success rate and 95% Wilson interval, in percent."""
    p = k / n
    c = (p + z*z/2/n) / (1 + z*z/n)
    h = z * np.sqrt(p*(1-p)/n + z*z/4/n/n) / (1 + z*z/n)
    return 100 * p, 100 * (c - h), 100 * (c + h)


def _worker(conn, kw, seed):
    if "delay" in kw:
        from delay_env import DelayedStandingEnv as Env
    else:
        Env = StandingEnv
    env = Env(**kw)
    env.rng = np.random.default_rng(seed)
    while True:
        cmd, arg = conn.recv()
        if cmd == "reset":
            conn.send(env.reset()[0])
        elif cmd == "step":
            obs, r, fell, timeout, info = env.step(arg)
            final = obs
            if fell or timeout:
                obs = env.reset()[0]
            conn.send((obs, r, fell, timeout, final, info["n"]))
        elif cmd == "eval":
            policy, options, horizon = arg
            train_horizon, env.horizon = env.horizon, horizon
            result = [rollout(env, policy, o) for o in options]
            env.horizon = train_horizon
            conn.send(result)
        else:
            conn.close()
            return


class VecEnv:
    """One environment per process."""

    def __init__(self, n, env_kwargs, seed=0):
        self.n, self.procs, self.conns = n, [], []
        ctx = mp.get_context("spawn")
        for i in range(n):
            a, b = ctx.Pipe()
            p = ctx.Process(target=_worker, args=(b, env_kwargs, 1000 * seed + i), daemon=True)
            p.start()
            self.procs.append(p)
            self.conns.append(a)

    def _send(self, cmd, args):
        for c, a in zip(self.conns, args):
            c.send((cmd, a))

    def reset(self):
        self._send("reset", [None] * self.n)
        return np.stack([c.recv() for c in self.conns])

    def step(self, actions):
        self._send("step", actions)
        return [np.array(z) for z in zip(*[c.recv() for c in self.conns])]

    def evaluate(self, policy, options, horizon):
        """Array of (steps survived, still standing), in the order of options."""
        self._send("eval", [(policy, options[i::self.n], horizon) for i in range(self.n)])
        out = [None] * len(options)
        for i, c in enumerate(self.conns):
            out[i::self.n] = c.recv()
        return np.array(out, float)

    def close(self):
        self._send("close", [None] * self.n)
        for p in self.procs:
            p.join(10)
