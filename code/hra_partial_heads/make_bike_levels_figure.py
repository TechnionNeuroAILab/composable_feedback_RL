"""Figure and table for the two lane-head designs with a speed head (level 2) and a balance head (level 4.1).

    python make_bike_levels_figure.py --scale short     # writes figures/bike_<scale>/levels.png and prints the table

Greedy return on the 10 fixed evaluation boards against environment steps. Line = mean over seeds, band = range over
seeds. The dotted line is the mean optimum of those boards (results/bike3/optimum.csv).
"""
import argparse
import os

import matplotlib.pyplot as plt
import numpy as np

from make_bike_figure import ARMS, load
from make_figures import INK2

HERE = os.path.dirname(os.path.abspath(__file__))
LEVELS = [("2", "Level 2: route + speed limits (speed head)"), ("4.1", "Level 4.1: route + balance (balance head)")]
SHOWN = ("single", "abs", "ego_share")


def optimum(level):
    path = os.path.join(HERE, "..", "..", "results", "bike3", "optimum.csv")
    d = np.loadtxt(path, delimiter=",", skiprows=1)
    return float(d[np.isclose(d[:, 0], float(level)), 3].mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", default="short")
    args = ap.parse_args()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), gridspec_kw={"wspace": 0.16})
    rows = []
    for ax, (level, title) in zip(axes, LEVELS):
        folder = os.path.join(HERE, "results", f"bike_{args.scale}_L{level}")
        best = optimum(level)
        for arm in SHOWN:
            label, colour, style, marker = ARMS[arm]
            d = load(folder, arm)
            step, ret = d[0, :, 0] / 1000, d[:, :, 1]
            ax.fill_between(step, ret.min(0), ret.max(0), color=colour, alpha=0.14, linewidth=0)
            ax.plot(step, ret.mean(0), color=colour, lw=2, ls=style)
            ax.scatter(step[-1], ret.mean(0)[-1], s=44, color=colour, marker=marker, edgecolors="white",
                       linewidths=1.2, zorder=4)
            last = d[:, -3:, :].mean(1)
            rows.append((level, label, last))
        ax.axhline(best, color=INK2, lw=0.8, ls=":")
        ax.text(298, best + 60, f"optimum: {best:.0f}", fontsize=8, color=INK2, ha="right", va="bottom")
        ax.set_ylim(best - 2600, best + 400)       # the early, falling part of the curves is cut off
        ax.set_title(title, loc="left")
        ax.set_xlabel("environment steps (thousands)")
    axes[0].set_ylabel("greedy return (10 fixed boards)")
    handles = [plt.Line2D([], [], color=ARMS[a][1], lw=2, ls=ARMS[a][2], marker=ARMS[a][3], markeredgecolor="white",
                          markersize=7, label=ARMS[a][0]) for a in SHOWN]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=8, bbox_to_anchor=(0.5, -0.07))
    fig.suptitle(f"Bike with a speed or balance head: the two lane designs ({args.scale} scale, 3 seeds)",
                 x=0.125, ha="left", fontsize=11, fontweight="bold")
    out = os.path.join(HERE, "figures", f"bike_{args.scale}")
    os.makedirs(out, exist_ok=True)
    fig.savefig(os.path.join(out, "levels.png"))
    print("wrote", os.path.join(out, "levels.png"))

    print("| Level | Arm | Return, last 3 evaluations | Seeds | Hole falls | Balance falls | Speeding rows |")
    print("|---|---|---|---|---|---|---|")
    for level, label, last in rows:
        print(f"| {level} | {label} | {last[:, 1].mean():.0f} | {', '.join(f'{v:.0f}' for v in last[:, 1])} | "
              f"{last[:, 2].mean():.1f} | {last[:, 3].mean():.1f} | {last[:, 4].mean():.0f} |")
    for level, _ in LEVELS:
        print(f"optimum level {level}: {optimum(level):.0f}")


if __name__ == "__main__":
    main()
