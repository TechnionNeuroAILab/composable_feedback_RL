"""Figure and table for the lane-head designs on bike level 1 (run_bike.sh).

    python make_bike_figure.py --scale short      # writes figures/bike_<scale>/lane_heads.png and prints the table

Greedy return on the 10 fixed evaluation boards against environment steps. Line = mean over seeds, band = range over
seeds. Left: every head votes. Right: the progress head is left out of the action choice (results/bike_<scale>_novote).
"""
import argparse
import os

import matplotlib.pyplot as plt
import numpy as np

from make_figures import AQUA, BLUE, INK2, ORANGE, YELLOW   # also sets the shared figure style

HERE = os.path.dirname(os.path.abspath(__file__))
# arm -> (label, colour, line style, end marker)
ARMS = {"single": ("one head, whole observation (DQN)", INK2, "--", "D"),
        "abs": ("one head per absolute lane", BLUE, "-", "o"),
        "abs_near": ("absolute lanes, only the bike's lane and its neighbours vote", ORANGE, "-", "s"),
        "ego_split": ("one head per ego slot, fall goes to the slot moved into", AQUA, "-", "^"),
        "ego_share": ("one head per ego slot, fall shared equally", YELLOW, "-", "v")}
MAX_RETURN = 4900.0


def load(folder, arm):
    runs = []
    for seed in range(10):
        path = os.path.join(folder, f"{arm}_seed{seed}", "eval.csv")
        if os.path.exists(path):
            runs.append(np.loadtxt(path, delimiter=",", skiprows=1))
    return np.array(runs) if runs else None      # (seeds, evaluations, [step, return, falls])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", default="short")
    args = ap.parse_args()
    base = os.path.join(HERE, "results", f"bike_{args.scale}")
    panels = [("Every head votes", base), ("Progress head left out of the action choice", base + "_novote")]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), sharey=True, gridspec_kw={"wspace": 0.06})
    rows = []
    for ax, (title, folder) in zip(axes, panels):
        for arm, (label, colour, style, marker) in ARMS.items():
            d = load(folder, arm)
            if d is None and arm == "single":
                d = load(base, arm)                # the reference has one head, so the option changes nothing
            if d is None:
                continue
            step, ret = d[0, :, 0] / 1000, d[:, :, 1]
            ax.fill_between(step, ret.min(0), ret.max(0), color=colour, alpha=0.14, linewidth=0)
            ax.plot(step, ret.mean(0), color=colour, lw=2, ls=style, label=label)
            ax.scatter(step[-1], ret.mean(0)[-1], s=44, color=colour, marker=marker, edgecolors="white",
                       linewidths=1.2, zorder=4)
            rows.append((title, label, ret[:, -3:].mean(1), d[:, -3:, 2].mean(1)))
        ax.axhline(MAX_RETURN, color=INK2, lw=0.8, ls=":")
        ax.text(2, MAX_RETURN - 120, "no falls: 4900", fontsize=8, color=INK2, va="top")
        ax.set_title(title, loc="left")
        ax.set_xlabel("environment steps (thousands)")
    axes[0].set_ylabel("greedy return (10 fixed boards)")
    handles = [plt.Line2D([], [], color=c, lw=2, ls=s, marker=m, markeredgecolor="white", markersize=7, label=l)
               for l, c, s, m in ARMS.values()]
    fig.legend(handles=handles, loc="lower center", ncol=2, fontsize=8, bbox_to_anchor=(0.5, -0.13))
    n_seeds = len(load(base, "single"))
    fig.suptitle(f"Bike level 1 (route only, 5 lanes): how to split the lanes into heads ({args.scale} scale, "
                 f"{n_seeds} seeds)", x=0.125, ha="left", fontsize=11, fontweight="bold")
    out = os.path.join(HERE, "figures", f"bike_{args.scale}")
    os.makedirs(out, exist_ok=True)
    fig.savefig(os.path.join(out, "lane_heads.png"))
    print("wrote", os.path.join(out, "lane_heads.png"))

    print("| Vote | Arm | Return, last 3 evaluations | Seeds | Falls per episode (seeds) |")
    print("|---|---|---|---|---|")
    for title, label, ret, falls in rows:
        print(f"| {title} | {label} | {ret.mean():.0f} | {', '.join(f'{v:.0f}' for v in ret)} | "
              f"{', '.join(f'{v:.1f}' for v in falls)} |")


if __name__ == "__main__":
    main()
