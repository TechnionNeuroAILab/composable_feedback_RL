"""Figure and table for the HalfCheetah joint heads (run_halfcheetah.sh).

    python make_halfcheetah_figure.py --scale short     # writes figures/halfcheetah_<scale>/joint_heads.png

Greedy evaluation against environment steps. Left: mean forward speed. Right: share of non-zero torques. Both are
read the same way under the rescaled and the standard reward. Line = mean over seeds, band = range over seeds.
"""
import argparse
import os

import matplotlib.pyplot as plt
import numpy as np

from make_figures import AQUA, BLUE, GREEN, INK2, MAGENTA, ORANGE, VIOLET, YELLOW   # also sets the shared figure style

HERE = os.path.dirname(os.path.abspath(__file__))
# arm -> (label, colour, line style, end marker)
ARMS = {"joints": ("6 joint heads, rescaled reward", BLUE, "-", "o"),
        "joints_A": ("6 joint heads + weight function A, rescaled reward", MAGENTA, "-", "s"),
        "joints_full": ("6 joint heads that see everything, rescaled reward", ORANGE, "-", "P"),
        "legs": ("2 leg heads, rescaled reward", GREEN, "-", "h"),
        "single": ("one head, rescaled reward", INK2, "--", "D"),
        "joints_standard": ("6 joint heads, standard reward", AQUA, "-", "^"),
        "joints_full_standard": ("6 joint heads that see everything, standard reward", VIOLET, "-", "X"),
        "legs_standard": ("2 leg heads, standard reward", YELLOW, "-", "*"),
        "single_standard": ("one head, standard reward", INK2, ":", "v")}

# in the table only (their curves are in the figures of make_halfcheetah_curves.py; 9 lines are enough for one plot)
TABLE_ONLY = {"joints_own": "6 joint heads, own vote, rescaled reward",
              "joints_own_taskcost": "6 joint heads, own vote, joint pays the task's price, rescaled reward",
              "joints_own_standard": "6 joint heads, own vote, standard reward",
              "joints_own_taskcost_standard": "6 joint heads, own vote, joint pays the task's price, standard reward"}


def load(scale, arm):
    folder = os.path.join(HERE, "results", f"halfcheetah_{scale}")
    runs = [np.loadtxt(os.path.join(folder, f"{arm}_seed{s}", "eval.csv"), delimiter=",", skiprows=1)
            for s in range(10) if os.path.exists(os.path.join(folder, f"{arm}_seed{s}", "eval.csv"))]
    return np.array(runs) if runs else None     # (seeds, evaluations, [step, task, standard, speed, torque use])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", default="short")
    args = ap.parse_args()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw={"wspace": 0.16})
    rows = []
    for arm, (label, colour, style, marker) in ARMS.items():
        d = load(args.scale, arm)
        if d is None:
            continue
        step = d[0, :, 0] / 1000
        for ax, col in zip(axes, (3, 4)):
            y = d[:, :, col]
            ax.fill_between(step, y.min(0), y.max(0), color=colour, alpha=0.13, linewidth=0)
            ax.plot(step, y.mean(0), color=colour, lw=2, ls=style)
            ax.scatter(step[-1], y.mean(0)[-1], s=44, color=colour, marker=marker, edgecolors="white", linewidths=1.2,
                       zorder=4)
        rows.append((label, d[:, -3:, :].mean(1)))
    for arm, label in TABLE_ONLY.items():
        d = load(args.scale, arm)
        if d is not None:
            rows.append((label, d[:, -3:, :].mean(1)))
    axes[0].set_title("Forward speed (reward per step from moving forward)", loc="left")
    axes[1].set_title("Share of joints with a non-zero torque", loc="left")
    axes[1].set_ylim(0, 1)
    axes[0].axhline(0, color=INK2, lw=0.6)
    for ax in axes:
        ax.set_xlabel("environment steps (thousands)")
    handles = [plt.Line2D([], [], color=c, lw=2, ls=s, marker=m, markeredgecolor="white", markersize=7, label=l)
               for l, c, s, m in ARMS.values()]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=8, bbox_to_anchor=(0.5, -0.12))
    fig.suptitle(f"HalfCheetah, discrete torques: joint heads against one head ({args.scale} scale, 3 seeds)",
                 x=0.125, ha="left", fontsize=11, fontweight="bold")
    out = os.path.join(HERE, "figures", f"halfcheetah_{args.scale}")
    os.makedirs(out, exist_ok=True)
    fig.savefig(os.path.join(out, "joint_heads.png"))
    print("wrote", os.path.join(out, "joint_heads.png"))

    print("| Arm | Forward speed | Seeds | Torque use | Task return | Standard return |")
    print("|---|---|---|---|---|---|")
    for label, last in rows:
        print(f"| {label} | {last[:, 3].mean():.2f} | {', '.join(f'{v:.2f}' for v in last[:, 3])} | "
              f"{last[:, 4].mean():.2f} | {last[:, 1].mean():.0f} | {last[:, 2].mean():.0f} |")


if __name__ == "__main__":
    main()
