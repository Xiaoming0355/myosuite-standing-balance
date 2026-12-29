"""Print every number and draw every figure in docs/robustness.md, from results/*.json.

    python src/analyze_robustness.py
"""
from math import comb

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from make_figures import BLUE, GREY, INK, LINE, ORANGE, SEC, load, save
from policy import wilson

DELAYS, STRENGTHS = (100, 150, 200), (1.0, 0.8, 0.6)
CORNERS = [(100, 1.0), (100, 0.6), (200, 1.0), (200, 0.6)]
FORCES = (100, 125, 150, 175, 200)
STYLE = {"none": dict(color=ORANGE, marker="s", label="Controller only"),
         "rl": dict(color=BLUE, marker="o", label="Controller + RL")}
SECTORS = dict(forward=(11, 12, 13), backward=(3, 4, 5), left=(15, 0, 1), right=(7, 8, 9))
rng = np.random.default_rng(0)


def sign_test(b, c):
    """Exact two-sided McNemar test for b and c discordant pairs."""
    n = b + c
    return min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2**n) if n else 1.0


def paired(new, ref):
    saved, lost = int((new > ref).sum()), int((new < ref).sum())
    return f"saved {saved}, lost {lost}, p = {sign_test(saved, lost):.2g}"


def points(diff, groups=None, draws=10000):
    """Mean difference in percentage points with a 95% bootstrap interval.

    Resamples poses, or whole groups (start states) when several episodes share one.
    """
    x = 100 * np.asarray(diff, float)
    if groups is not None:
        x = np.array([x[groups == g].mean() for g in np.unique(groups)])
    lo, hi = np.percentile(x[rng.integers(0, len(x), (draws, len(x)))].mean(1), [2.5, 97.5])
    return f"{x.mean():+.1f} ({lo:+.1f} to {hi:+.1f})"


def training_seeds():
    print("\n1. Three training seeds, no delay")
    d = {k: np.array(v) for k, v in load("seeds.json").items()}
    names = {"controller": "Controller only", "seed1": "RL, seed 1 (released)",
             "seed2": "RL, seed 2", "seed3": "RL, seed 3"}
    fig, ax = plt.subplots(figsize=(7.2, 2.5))
    for y, (k, name) in zip((3, 2, 1, 0), names.items()):
        rate, lo, hi = wilson(d[k].sum(), len(d[k]))
        print(f"  {name}: {rate:.1f}% ({lo:.1f}-{hi:.1f}); {paired(d[k], d['controller'])}")
        ax.barh(y, rate, 0.55, color=GREY if k == "controller" else BLUE)
        ax.plot([lo, hi], [y, y], color=INK, lw=1.2)
        ax.text(2, y, f"{rate:.1f}%", va="center", weight="bold",
                color=INK if k == "controller" else "white")
    seeds = np.array([d[k] for k in ("seed1", "seed2", "seed3")])
    print(f"  mean {100 * seeds.mean():.1f}%, SD {100 * seeds.mean(1).std(ddof=1):.2f}, "
          f"gain {points(seeds.mean(0) - d['controller'])}")
    ax.set_yticks((3, 2, 1, 0), names.values(), color=INK)
    ax.set_xlim(0, 104)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Stood for 10 s (%), 600 new poses, line = 95% CI")
    ax.set_title("No delay: every training seed beats the controller")
    save(fig, "training_seeds.png")


def retraining():
    print("\n2. Retraining with 100 ms delay")
    runs = {r["policy"]: r for r in load("retraining.json")}
    pose = {k: np.array(r["poses"]) for k, r in runs.items()}
    rows = [("Controller only", ["none"], GREY), ("Original RL (not retrained)", ["rl"], BLUE)]
    for kind in ("anchored", "loose"):
        for which in ("best", "last"):
            rows.append((f"{kind.capitalize()}, {which} checkpoint",
                         [f"{kind}_s{i}_{which}" for i in (1, 2, 3)], ORANGE))
    fig, ax = plt.subplots(figsize=(7.2, 3.1))
    ax.axvline(100 * pose["rl"].mean(), color=BLUE, lw=1.2, ls=(0, (4, 3)))
    for i, (name, keys, color) in enumerate(rows):
        y, ok = len(rows) - 1 - i, np.array([pose[k] for k in keys])
        rates = 100 * ok.mean(1)
        ax.scatter(rates, [y] * len(rates), s=62, color=color, ec="white", lw=1.2, zorder=3)
        ax.text(90.5, y, f"{rates.mean():.1f}%", va="center", weight="bold")
        spread = f", SD {rates.std(ddof=1):.1f}" if len(rates) > 1 else ""
        print(f"  {name}: {rates.mean():.1f}%{spread}; vs. original "
              f"{points(ok.mean(0) - pose['rl'])}; pushes recovered "
              f"{[sum(runs[k]['push_ok']) for k in keys]} of {len(runs['rl']['push_ok'])}")
        for k, rate in zip(keys, rates):
            print(f"    {k}: {rate:.1f}%; vs. original: {paired(pose[k], pose['rl'])}")
    ax.set_yticks(range(len(rows))[::-1], [r[0] for r in rows], color=INK)
    ax.set(xlim=(70, 93), ylim=(-0.6, len(rows) - 0.1))
    ax.grid(axis="y", visible=False)
    ax.text(90.5, len(rows) - 0.45, "Mean", color=SEC, va="center", fontsize=9)
    ax.set_xlabel("Stood for 10 s (%), 300 new poses; one dot per training seed")
    ax.set_title("100 ms delay: retraining gives no reliable gain")
    save(fig, "delay_retraining.png")


def random_poses(meta, runs):
    print("\n3. Delay x strength, random poses")
    is_pose = meta[:, 0] < 0
    ok = {k: r[is_pose, 1] for k, r in runs.items()}
    fig, axes = plt.subplots(1, 3, figsize=(7.6, 3.1), sharey=True)
    for ax, s in zip(axes, STRENGTHS):
        for policy, dx in (("none", -2), ("rl", 2)):
            r = np.array([wilson(ok[policy, ms, s].sum(), is_pose.sum()) for ms in DELAYS])
            x, style = np.array(DELAYS) + dx, STYLE[policy]
            ax.vlines(x, r[:, 1], r[:, 2], color=style["color"], lw=1.2, alpha=0.6)
            ax.plot(x, r[:, 0], mec="white", mew=1.2, **style)
        ax.set(xticks=DELAYS, xlim=(85, 215), ylim=(0, 100))
        ax.set_title(f"{s:.0%} strength")
        for ms in DELAYS:
            a, b = ok["none", ms, s], ok["rl", ms, s]
            print(f"  {ms} ms, {s:.0%}: {100 * a.mean():.1f}% -> {100 * b.mean():.1f}%, "
                  f"gain {points(b - a)}")
    axes[0].set_ylabel("Stood for 10 s (%)")
    axes[1].set_xlabel("Sensory delay (ms)")
    axes[0].legend(frameon=False, loc="lower left", fontsize=9)
    save(fig, "delay_weakness.png")
    for policy in ("none", "rl"):
        base, weak, late, both = (ok[(policy, *c)] for c in CORNERS)
        print(f"  {policy}: delay {points(late - base)}, weakness {points(weak - base)}, "
              f"both {points(both - base)}, excess {points(both - late - weak + base)}")


def force_at_half(ok, force):
    """Push force recovered half the time, by linear interpolation."""
    r = [ok[force == f].mean() for f in FORCES]
    for i in range(len(FORCES) - 1):
        if r[i] >= 0.5 > r[i + 1]:
            return f"{FORCES[i] + 25 * (r[i] - 0.5) / (r[i] - r[i + 1]):.0f} N"
    return f"below {FORCES[0]} N"


def pushes(meta, runs):
    print("\n4. Delay x strength, pushes")
    force, direction, state = meta[:, 0], meta[:, 1], meta[:, 1] + 16 * meta[:, 2]
    fig, axes = plt.subplots(1, 4, figsize=(7.8, 2.9), sharey=True)
    gain = {}
    for ax, c in zip(axes, CORNERS):
        ok = {p: runs[(p, *c)][:, 1] for p in ("none", "rl")}
        gain[c] = ok["rl"] - ok["none"]
        print(f"  {c[0]} ms, {c[1]:.0%}: gain {points(gain[c], state)}")
        for p, x in ok.items():
            ax.plot(FORCES, [100 * x[force == f].mean() for f in FORCES], **STYLE[p], **LINE)
            sectors = {k: round(100 * x[np.isin(direction, v)].mean()) for k, v in SECTORS.items()}
            print(f"    {p}: {100 * x.mean():.1f}%, half recovered at {force_at_half(x, force)}, "
                  f"per force {[int(x[force == f].sum()) for f in FORCES]} of 128, "
                  f"by direction (%) {sectors}")
        ax.set(xticks=(100, 150, 200), ylim=(0, 100))
        ax.set_title(f"{c[0]} ms, {c[1]:.0%}", fontsize=10)
    print("  gain, hardest minus mildest:", points(gain[200, 0.6] - gain[100, 1.0], state))
    axes[0].set_ylabel("Recovered (%)")
    axes[3].legend(frameon=False, loc="upper right", fontsize=8.5)
    fig.supxlabel("Push force (N), 0.15 s at the pelvis", fontsize=10, color=SEC, y=0)
    fig.subplots_adjust(bottom=0.17)
    save(fig, "delay_weakness_pushes.png")


def strategy(meta, runs, columns):
    print("\n5. Stepping and joint torques after a push")
    state, small = meta[:, 1] + 16 * meta[:, 2], meta[:, 0] <= 150
    for c in CORNERS:
        run = {p: runs[(p, *c)] for p in ("none", "rl")}
        stepped = {p: r[:, columns.index("steps_taken_1s")] > 0 for p, r in run.items()}
        change = points(stepped["rl"].astype(int) - stepped["none"], state)
        print(f"  {c[0]} ms, {c[1]:.0%}: change in stepping {change}")
        for p, r in run.items():
            torque = {k: round(float(r[:, columns.index(k)].mean()), 1)
                      for k in ("ankle_torque", "hip_flexion_torque", "hip_adduction_torque")}
            print(f"    {p}: stepped within 1 s {100 * stepped[p].mean():.0f}% "
                  f"(100-150 N: {100 * stepped[p][small].mean():.0f}%), recovered after a step "
                  f"{100 * r[stepped[p], 1].mean():.0f}% of {stepped[p].sum()}, Nm {torque}")


if __name__ == "__main__":
    training_seeds()
    retraining()
    data = load("robustness.json")
    sets = {name: {(r["policy"], r["delay_ms"], r["strength"]): np.array(r["rows"])
                   for r in data["results"] if r["set"] == name} for name in ("poses", "pushes")}
    random_poses(np.array(data["meta"]["poses"]), sets["poses"])
    push_meta = np.array(data["meta"]["pushes"])
    pushes(push_meta, sets["pushes"])
    strategy(push_meta, sets["pushes"], data["columns"])
