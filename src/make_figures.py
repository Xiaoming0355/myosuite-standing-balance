"""Draw all README figures from results/*.json into media/."""
import json

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

from policy import wilson
from standing_env import ROOT

BLUE, ORANGE, GREY, INK, SEC = "#257de0", "#f47230", "#a9b4c0", "#191919", "#666666"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "text.color": INK, "axes.labelcolor": SEC,
    "xtick.color": SEC, "ytick.color": SEC, "axes.edgecolor": "#c2c2c2", "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True, "grid.color": "#e7e7e7",
    "axes.titlesize": 11, "axes.titlelocation": "left", "axes.titleweight": "bold",
    "lines.linewidth": 2, "lines.markersize": 7, "savefig.dpi": 160, "savefig.bbox": "tight"})
LINE = dict(mec="white", mew=1.2, clip_on=False)


def load(name):
    with open(ROOT / "results" / name) as f:
        return json.load(f)


def save(fig, name):
    fig.savefig(ROOT / "media" / name, facecolor="white")
    plt.close(fig)


def bars(ax, rows, highlight):
    for i, (name, (rate, lo, hi)) in enumerate(rows):
        y = len(rows) - 1 - i
        ax.barh(y, rate, 0.5, color=BLUE if i == highlight else GREY)
        ax.plot([lo, hi], [y, y], color=INK, lw=1.2)
        ax.text(2, y, f"{rate:.1f}%", va="center", weight="bold",
                color="white" if i == highlight else INK)
    ax.set_yticks(range(len(rows))[::-1], [r[0] for r in rows], color=INK)
    ax.set_xlim(0, 104)
    ax.grid(axis="y", visible=False)


def random_poses():
    d = load("random_poses.json")
    rate = {k: wilson(sum(x[1] for x in v), len(v)) for k, v in d.items()}
    fig, ax = plt.subplots(figsize=(7.4, 2.1))
    # The network-only result comes from an earlier experiment on 300 other poses.
    bars(ax, [("Neural network only", wilson(120, 300)), ("QP controller", rate["controller"]),
              ("QP controller + RL", rate["controller + RL"])], 2)
    ax.set_xlabel("Stood for 10 s (%), line = 95% CI")
    ax.set_title("Random start poses")
    save(fig, "random_poses.png")


def push():
    d = load("push.json")
    m = np.array(d["meta"])
    forces = np.unique(m[:, 0])
    fig, ax = plt.subplots(figsize=(7.4, 3.5))
    for k, name, c, mk in (("controller + RL", "QP controller + RL", BLUE, "o"),
                           ("controller", "QP controller", ORANGE, "s")):
        ok = np.array(d[k])
        ax.plot(forces, [100 * ok[m[:, 0] == f].mean() for f in forces], color=c, marker=mk,
                label=name, **LINE)
    ax.set(ylim=(0, 104), xlabel="Push force (N), 0.15 s at the pelvis", ylabel="Recovered (%)")
    ax.legend(frameon=False, loc="lower left")
    ax.set_title("Push recovery (16 directions x 3 onset times per point)")
    save(fig, "push_recovery.png")

    # Directions: th = angle of the force vector; forward is -y, right is -x.
    ok = np.array(d["controller + RL"])
    angle = np.degrees(np.arctan2(-np.cos(m[:, 1]), -np.sin(m[:, 1])))
    sector = np.round(angle / 22.5).astype(int) % 16
    grid = np.array([[ok[(sector == j) & (m[:, 0] == f)].sum() for j in range(16)] for f in forces])
    cmap = LinearSegmentedColormap.from_list("b", ["#f3f6fa", "#84b9f3", "#257de0", "#0e3d7e"])
    fig, ax = plt.subplots(figsize=(8.4, 3.4))
    ax.grid(False)
    ax.imshow(grid, origin="lower", cmap=cmap, vmin=0, vmax=3, aspect="auto")
    for i in range(len(forces)):
        for j in range(16):
            ax.text(j, i, grid[i, j], ha="center", va="center", fontsize=9,
                    color="white" if grid[i, j] >= 2 else INK)
    ax.set_xticks(range(0, 16, 2), ["Forward", "Fwd-right", "Right", "Back-right", "Backward",
                                    "Back-left", "Left", "Fwd-left"], color=INK, fontsize=9)
    ax.set_yticks(range(len(forces)), [f"{f:.0f} N" for f in forces])
    ax.set_title("Successful recoveries out of 3, by push direction")
    save(fig, "push_directions.png")


def strategy():
    d = load("strategy.json")
    fig, axes = plt.subplots(1, 4, figsize=(11, 3), sharey=True)
    for ax, (name, r) in zip(axes, d["torque"].items()):
        steps = [f for f, s in zip(r["force"], r["step_rate"]) if s > 0.5]
        if steps:
            ax.axvspan(steps[0] - 25, 312, color="#f3f3f3", lw=0)
            ax.text(306, 165, "steps", ha="right", color=SEC, fontsize=9)
        ax.plot(r["force"], r["ankle"], color=BLUE, marker="o", label="Ankle", **LINE)
        ax.plot(r["force"], r["hip"], color=ORANGE, marker="s",
                label="Hip (flexion for forward/backward, adduction for left/right)", **LINE)
        ax.set(xlim=(38, 312), ylim=(0, 178), xlabel="Push force (N)")
        ax.set_title(name.capitalize())
    axes[0].set_ylabel("Peak torque change (N m)")
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, ncol=2, loc="upper center",
               bbox_to_anchor=(0.5, 1.09))
    save(fig, "ankle_hip.png")


def delay():
    d = load("delay.json")

    def pick(which, ms, predictor):
        return next(r for r in d if r["set"] == which and r["policy"] == "rl"
                    and r["delay_ms"] == ms and r["predictor"] == (predictor and ms > 0)
                    and r["noise"] == 0 and not r["model_error"])

    lines = [("Delayed state used directly", ORANGE, "s", (0, 30, 50, 70, 100), False),
             ("With predictor", BLUE, "o", (0, 30, 50, 70, 100, 150, 200), True)]
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.4))
    for name, c, mk, delays, pred in lines:
        r = [wilson(sum(p), len(p)) for p in (pick("poses", ms, pred)["poses"] for ms in delays)]
        a.vlines(delays, [x[1] for x in r], [x[2] for x in r], color=c, lw=1.2, alpha=0.6)
        a.plot(delays, [x[0] for x in r], color=c, marker=mk, label=name, **LINE)
        best = []
        for ms in delays:
            q = pick("pushes", ms, pred)
            f, ok = np.array(q["push_force"]), np.array(q["push_ok"])
            best.append(max([x for x in np.unique(f) if ok[f == x].mean() >= 0.5], default=0))
        b.plot(delays, best, color=c, marker=mk, label=name, **LINE)
    b.annotate("falls without a push", (100, 0), (8, 5), textcoords="offset points", fontsize=9)
    a.set(ylim=(0, 104), xlabel="Sensory delay (ms)", ylabel="Stood for 10 s (%)")
    b.set(ylim=(0, 330), xlabel="Sensory delay (ms)", ylabel="Force (N)")
    a.set_title("Random start poses (200 per point)")
    b.set_title("Largest push survived in at least half of 16 directions")
    a.legend(frameon=False, loc="center right")
    save(fig, "delay.png")

    fig, ax = plt.subplots(figsize=(7.4, 2.6))
    names = {"none": "No RL", "rl": "Original RL policy", "retrained (strict)":
             "Retrained, anchored", "retrained (loose)": "Retrained, loose (short run)"}
    rows = [(names[r["policy"]], wilson(sum(r["poses"]), len(r["poses"])))
            for r in d if r["set"] == "final"]
    bars(ax, rows, 1)
    ax.set_xlabel("Stood for 10 s (%), 300 new poses, line = 95% CI")
    ax.set_title("100 ms delay + predictor + sensor noise + model error")
    save(fig, "delay_retraining.png")


def reaction_time():
    d = load("strategy.json")["onset_ms"]
    x = [0, 50, 100, 150]
    fig, ax = plt.subplots(figsize=(7.4, 3.4))
    ax.axhspan(73, 110, color="#e9e9e9", lw=0)
    ax.text(1, 91, "Human: 73-110 ms", color=SEC, fontsize=9, va="center")
    clean = [[d[str(v)][k][m]["median"] for v in x] for k, m in (
        ("forward", "Gastrocnemius"), ("backward", "Tibialis anterior"))]
    assert clean[0] == clean[1]
    ax.plot(x, clean[0], color=BLUE, marker="o",
            label="No noise (gastrocnemius and tibialis anterior coincide)", **LINE)
    for k, m, dx, mk in (("forward", "Gastrocnemius", -2.5, "^"),
                         ("backward", "Tibialis anterior", 2.5, "s")):
        r = d["100 noisy"][k][m]
        ax.plot([100 + dx] * 2, [r["min"], r["max"]], color=ORANGE, lw=1.2)
        ax.plot(100 + dx, r["median"], mk, color=ORANGE, mec="white",
                label=f"Noise + model error: {m.lower()} ({k} push)")
    ax.set(ylim=(0, 330), xlabel="Sensory delay (ms)", ylabel="Onset after push (ms)", xticks=x)
    ax.legend(frameon=False, loc="upper left", fontsize=9)
    ax.set_title("First muscle response to a 100 N push")
    save(fig, "reaction_time.png")


if __name__ == "__main__":
    for draw in (random_poses, push, strategy, delay, reaction_time):
        draw()
