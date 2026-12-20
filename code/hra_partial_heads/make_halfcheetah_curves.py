"""Learning curves of the HalfCheetah arms, one panel per arm and one line per seed (run_halfcheetah.sh).

    python make_halfcheetah_curves.py --scale short
    # writes figures/halfcheetah_<scale>/curves_eval.png, curves_train.png, compare_seed<k>.png, compare_mean.png

compare_seed<k>.png: one figure per trial (seed), all options in the same axes. Rows: rescaled reward, standard
reward. Left: training episodes (running mean over 10). Right: greedy evaluation. compare_mean.png: the same with
the mean over the seeds. All of these share one y-axis range, so the figures can be laid side by side.
The curves_* figures turn this around: one panel per option, one line per seed.

Rows: rescaled reward, standard reward. Columns: 6 joint heads, 6 joint heads with own vote (at their own
price and at the task's price), 2 leg heads, 6 heads that see everything, one head.
Thin line = one seed, thick line = mean over the seeds. Forward speed in both figures.
  curves_eval.png    greedy evaluation (3 episodes every 25,000 steps): what the tables report.
  curves_train.png   the training episodes themselves (with exploration, epsilon 1 -> 0.05 over the first half),
                     running mean over 10 episodes: a finer view of when an arm starts to run.
"""
import argparse
import os

import matplotlib.pyplot as plt
import numpy as np

from make_figures import BLUE, GREEN, INK, INK2, MAGENTA, ORANGE, RED   # also sets the shared figure style

HERE = os.path.dirname(os.path.abspath(__file__))
# column -> (title, colour, arm on the rescaled reward, arm on the standard reward)
COLUMNS = [("6 joint heads\n(a head sees its own joint)", BLUE, "joints", "joints_standard"),
           ("6 joint heads, own vote\n(joint pays its own price)", RED, "joints_own", "joints_own_standard"),
           ("6 joint heads, own vote\n(joint pays the task's price)", MAGENTA, "joints_own_taskcost",
            "joints_own_taskcost_standard"),
           ("2 leg heads\n(a head sees its own leg)", GREEN, "legs", "legs_standard"),
           ("6 heads that see everything", ORANGE, "joints_full", "joints_full_standard"),
           ("one head", INK2, "single", "single_standard")]
ROWS = ["rescaled reward", "standard reward"]
SPEED = 3          # column of mean_forward_speed in eval.csv and train.csv
SMOOTH = 10        # training episodes in the running mean


def load(scale, arm, name):
    folder = os.path.join(HERE, "results", f"halfcheetah_{scale}")
    runs = []
    for s in range(10):
        path = os.path.join(folder, f"{arm}_seed{s}", name)
        if os.path.exists(path):
            runs.append(np.loadtxt(path, delimiter=",", skiprows=1))
    return runs


def running_mean(y, n):
    return np.convolve(y, np.ones(n) / n, mode="valid")


def draw(scale, name, title, out):
    fig, axes = plt.subplots(2, len(COLUMNS), figsize=(3.25 * len(COLUMNS), 5.4), sharex=True, sharey=True,
                             gridspec_kw={"wspace": 0.08, "hspace": 0.16})
    for c, (label, colour, *arms) in enumerate(COLUMNS):
        for r, arm in enumerate(arms):
            ax = axes[r, c]
            curves = []
            for run in load(scale, arm, name):
                x, y = run[:, 0] / 1000, run[:, SPEED]
                if name == "train.csv":
                    x, y = x[SMOOTH - 1:], running_mean(y, SMOOTH)
                ax.plot(x, y, color=colour, lw=1, alpha=0.55)
                curves.append(y)
            n = min(len(y) for y in curves)
            mean = np.mean([y[:n] for y in curves], 0)
            ax.plot(x[:n], mean, color=colour, lw=2.4)
            ax.axhline(0, color=INK2, lw=0.6)
            ax.text(0.03, 0.95, f"end: {mean[-3:].mean():.2f}" if name == "eval.csv" else f"end: {mean[-1]:.2f}",
                    transform=ax.transAxes, va="top", color=INK, fontsize=9)
            if r == 0:
                ax.set_title(label, loc="left")
            if r == 1:
                ax.set_xlabel("environment steps (thousands)")
            if c == 0:
                ax.set_ylabel(f"{ROWS[r]}\nforward speed")
    fig.suptitle(title, x=0.125, y=1.0, ha="left", fontsize=11, fontweight="bold")
    fig.savefig(out)
    plt.close(fig)
    print("wrote", out)


def compare(scale, seed, out):
    """All options in the same axes for one seed (seed=None: mean over the seeds)."""
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.2), sharex=True, sharey=True,
                             gridspec_kw={"wspace": 0.06, "hspace": 0.2})
    for r in range(2):
        for c, name in enumerate(("train.csv", "eval.csv")):
            ax = axes[r, c]
            for label, colour, *arms in COLUMNS:
                runs = load(scale, arms[r], name)
                x = runs[0][:, 0] / 1000
                y = runs[seed][:, SPEED] if seed is not None else np.mean([run[:, SPEED] for run in runs], 0)
                if name == "train.csv":
                    x, y = x[SMOOTH - 1:], running_mean(y, SMOOTH)
                style = dict(ls="--") if arms[0] == "single" else {}
                ax.plot(x, y, color=colour, lw=2, marker="o" if name == "eval.csv" else None, markersize=3.5, **style)
            ax.axhline(0, color=INK2, lw=0.6)
            ax.set_ylim(-0.9, 2.3)
            what = f"training (mean of {SMOOTH} episodes)" if name == "train.csv" else "greedy evaluation"
            ax.set_title(f"{ROWS[r].capitalize()}, {what}", loc="left")
            if r == 1:
                ax.set_xlabel("environment steps (thousands)")
            if c == 0:
                ax.set_ylabel("forward speed")
    handles = [plt.Line2D([], [], color=colour, lw=2, ls="--" if arms[0] == "single" else "-",
                          label=label.replace("\n", " ")) for label, colour, *arms in COLUMNS]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=9, bbox_to_anchor=(0.5, -0.07))
    which = f"trial with seed {seed}" if seed is not None else "mean over the 3 trials"
    fig.suptitle(f"HalfCheetah, the options compared: {which} ({scale} scale)", x=0.125, y=0.97, ha="left",
                 fontsize=11, fontweight="bold")
    fig.savefig(out)
    plt.close(fig)
    print("wrote", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", default="short")
    args = ap.parse_args()
    out = os.path.join(HERE, "figures", f"halfcheetah_{args.scale}")
    os.makedirs(out, exist_ok=True)
    draw(args.scale, "eval.csv",
         "HalfCheetah, greedy evaluation: forward speed per seed (thin) and mean (thick); "
         "'end' = mean of the last 3 evaluations", os.path.join(out, "curves_eval.png"))
    draw(args.scale, "train.csv",
         f"HalfCheetah, training episodes (with exploration): forward speed, running mean over {SMOOTH} episodes; "
         "'end' = last value of the mean", os.path.join(out, "curves_train.png"))
    for seed in range(len(load(args.scale, "single", "eval.csv"))):
        compare(args.scale, seed, os.path.join(out, f"compare_seed{seed}.png"))
    compare(args.scale, None, os.path.join(out, "compare_mean.png"))


if __name__ == "__main__":
    main()
