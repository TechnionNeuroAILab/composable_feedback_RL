"""Figure and table for weight functions A and B on the bike's absolute-lane heads (levels 1, 2, 4.1).

    python make_bike_weights_figure.py --scale short    # writes figures/bike_<scale>/weights.png and prints the tables

One panel per level. For every arm: small dots = seeds (greedy return, mean of the last 3 evaluations), bar = mean.
"""
import argparse
import os

import matplotlib.pyplot as plt
import numpy as np

from make_bike_figure import load
from make_figures import BLUE, GREEN, INK, INK2, MAGENTA, VIOLET
from make_bike_levels_figure import optimum

HERE = os.path.dirname(os.path.abspath(__file__))
LEVELS = [("1", "Level 1: route", ""), ("2", "Level 2: + speed limits", "_L2"), ("4.1", "Level 4.1: + balance", "_L4.1")]
# arm -> (axis label, table label, colour)
ARMS = {"single": ("one head", "one head, whole observation (DQN)", INK2),
        "abs": ("plain sum", "lane heads, plain sum", BLUE),
        "abs_A_orig": ("A", "A: confidence coefficients (fruit formula)", MAGENTA),
        "abs_A": ("A, own\naverage", "A with each margin divided by the head's own average", GREEN),
        "abs_B": ("B", "B: learned gate", VIOLET)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", default="short")
    args = ap.parse_args()
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), gridspec_kw={"wspace": 0.24})
    rows, weights = [], []
    for ax, (level, title, tag) in zip(axes, LEVELS):
        folder = os.path.join(HERE, "results", f"bike_{args.scale}{tag}")
        best = optimum(level)
        for i, (arm, (short, label, colour)) in enumerate(ARMS.items()):
            d = load(folder, arm)
            last = d[:, -3:, :].mean(1)
            ret = last[:, 1]
            ax.plot([i - 0.28, i + 0.28], [ret.mean()] * 2, color=colour, lw=3, solid_capstyle="round", zorder=3)
            ax.scatter(np.full(len(ret), i) + np.linspace(-0.12, 0.12, len(ret)), ret, s=30, color=colour,
                       edgecolors="white", linewidths=1.0, zorder=4)
            rows.append((level, label, ret, last[:, 2]))
            wfile = os.path.join(folder, f"{arm}_seed0", "weights.csv")
            if os.path.exists(wfile):
                names = open(wfile).readline().strip().split(",")[1:]
                w = np.mean([np.loadtxt(os.path.join(folder, f"{arm}_seed{s}", "weights.csv"), delimiter=",",
                                        skiprows=1)[-3:, 1:].mean(0) for s in range(len(ret))], 0)
                weights.append((level, label, dict(zip(names, w))))
        ax.axhline(best, color=INK2, lw=0.8, ls=":")
        ax.text(len(ARMS) - 0.55, best, f"optimum {best:.0f}", fontsize=8, color=INK2, ha="right", va="bottom")
        ax.axhline(0, color=INK, lw=0.6)
        ax.set_xticks(range(len(ARMS)))
        ax.set_xticklabels([v[0] for v in ARMS.values()], fontsize=8)
        ax.grid(axis="x", visible=False)
        ax.set_title(title, loc="left")
    axes[0].set_ylabel("greedy return, last 3 evaluations")
    fig.suptitle(f"Bike, absolute-lane heads: weight functions A and B ({args.scale} scale; dots = seeds, bar = mean)",
                 x=0.125, ha="left", fontsize=11, fontweight="bold")
    out = os.path.join(HERE, "figures", f"bike_{args.scale}")
    fig.savefig(os.path.join(out, "weights.png"))
    print("wrote", os.path.join(out, "weights.png"))

    print("| Level | Arm | Return | Seeds | Hole falls (seeds) |")
    print("|---|---|---|---|---|")
    for level, label, ret, falls in rows:
        print(f"| {level} | {label} | {ret.mean():.0f} | {', '.join(f'{v:.0f}' for v in ret)} | "
              f"{', '.join(f'{v:.1f}' for v in falls)} |")
    print("\n| Level | Arm | Lane head: own lane | next lane | further lane | progress | speed | balance |")
    print("|---|---|---|---|---|---|---|---|")
    for level, label, w in weights:
        g = lambda k: f"{w[k]:.2f}" if k in w else ""       # noqa: E731
        print(f"| {level} | {label} | {g('w_lane_same')} | {g('w_lane_next')} | {g('w_lane_far')} | "
              f"{g('w_progress')} | {g('w_speed')} | {g('w_balance')} |")


if __name__ == "__main__":
    main()
