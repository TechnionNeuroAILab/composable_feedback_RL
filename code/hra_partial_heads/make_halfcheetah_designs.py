"""All HalfCheetah head designs side by side: forward speed at the end of the run (run_halfcheetah.sh).

    python make_halfcheetah_designs.py --scale short    # writes figures/halfcheetah_<scale>/designs.png, prints the table
                                                        # and designs_curves_rescaled.png, designs_curves_standard.png

designs_curves_all.png: the partial-view designs and the one head in the same axes, one panel per reward (mean over the seeds, running mean over
3 evaluations). Colour = how many heads and what a head sees; line style = what a head votes on.
designs_curves_*.png: one panel per design, greedy evaluation against environment steps (thin line = one seed,
thick line = mean over the seeds), all panels on the same axes.
designs.png: one row per design, one panel per reward (rescaled, standard). Small dots: the seeds. Bar: their mean. The value is
the mean of the last 3 greedy evaluations. Colour = what a head sees (its own joint, its leg, everything).
"""
import argparse
import os

import matplotlib.pyplot as plt
import numpy as np

from make_figures import BLUE, GREEN, INK, INK2, ORANGE, VIOLET   # also sets the shared figure style

HERE = os.path.dirname(os.path.abspath(__file__))
# arm, heads, a head sees, a head votes on, price of a torque for the head, colour
DESIGNS = [("joints", "6", "own joint", "all 6 joints", "own (whole cost)", BLUE),
           ("joints_own", "6", "own joint", "own joint", "own (whole cost)", BLUE),
           ("joints_own_taskcost", "6", "own joint", "own joint", "task's", BLUE),
           ("legview_own", "6", "own leg", "own joint", "task's", GREEN),
           ("legview_legvote", "6", "own leg", "own leg (3 voters per joint)", "own (whole cost)", GREEN),
           ("legs", "2", "own leg", "all 6 joints", "own leg's, mean", GREEN),
           ("legs_own", "2", "own leg", "own leg", "task's", GREEN),
           ("joints_full", "6", "everything", "all 6 joints", "own (whole cost)", ORANGE),
           ("full_own", "6", "everything", "own joint", "task's", ORANGE),
           ("single", "1", "everything", "all 6 joints", "task's", INK2)]
SPEED = 3
# the overlay figure: arm -> (colour: heads and view, line style: what a head votes on)
SOLID, DASHED, DOTTED, DASHDOT = "-", (0, (5, 2)), (0, (1, 1.6)), (0, (6, 2, 1, 2))
OVERLAY = {"joints": (BLUE, SOLID), "joints_own": (BLUE, DOTTED), "joints_own_taskcost": (BLUE, DASHED),
           "legview_own": (GREEN, DASHED), "legview_legvote": (GREEN, DASHDOT),
           "legs": (VIOLET, SOLID), "legs_own": (VIOLET, DASHED),
           "single": (INK, SOLID)}     # the two designs whose six heads see everything are left out of this figure
SMOOTH = 3


def load(scale, arm):
    folder = os.path.join(HERE, "results", f"halfcheetah_{scale}")
    runs = [np.loadtxt(os.path.join(folder, f"{arm}_seed{s}", "eval.csv"), delimiter=",", skiprows=1)
            for s in range(10) if os.path.exists(os.path.join(folder, f"{arm}_seed{s}", "eval.csv"))]
    return np.array(runs)[:, -3:, :].mean(1) if runs else None      # (seeds, columns): mean of the last 3 evaluations


def load_curves(scale, arm):
    folder = os.path.join(HERE, "results", f"halfcheetah_{scale}")
    return [np.loadtxt(os.path.join(folder, f"{arm}_seed{s}", "eval.csv"), delimiter=",", skiprows=1)
            for s in range(10) if os.path.exists(os.path.join(folder, f"{arm}_seed{s}", "eval.csv"))]


def curves(scale, suffix, title, out):
    fig, axes = plt.subplots(2, 5, figsize=(15, 6.2), sharex=True, sharey=True,
                             gridspec_kw={"wspace": 0.07, "hspace": 0.42})
    for ax, (arm, n, view, vote, price, colour) in zip(axes.flat, DESIGNS):
        runs = load_curves(scale, arm + suffix)
        for run in runs:
            ax.plot(run[:, 0] / 1000, run[:, SPEED], color=colour, lw=1, alpha=0.55)
        if runs:
            mean = np.mean([run[:, SPEED] for run in runs], 0)
            ax.plot(runs[0][:, 0] / 1000, mean, color=colour, lw=2.4)
            ax.text(0.04, 0.95, f"end: {mean[-3:].mean():.2f}", transform=ax.transAxes, va="top", color=INK, fontsize=9)
        ax.axhline(0, color=INK2, lw=0.6)
        name = "one head (reference)" if n == "1" else f"{n} heads: see {view},\nvote on {vote.split(' (')[0]}"
        price_tag = "" if n == "1" else f"; {'task' if price.startswith('task') else 'own'} price"
        ax.set_title(name + price_tag, loc="left", fontsize=9)
    for ax in axes[1]:
        ax.set_xlabel("environment steps (thousands)")
    for ax in axes[:, 0]:
        ax.set_ylabel("forward speed")
    fig.suptitle(title, x=0.125, y=1.0, ha="left", fontsize=11, fontweight="bold")
    fig.savefig(out)
    plt.close(fig)
    print("wrote", out)


def overlay(scale, out):
    """Every design in the same axes: rescaled reward on the left, standard reward on the right."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.6), sharey=True, gridspec_kw={"wspace": 0.05})
    handles = []
    for arm, n, view, vote, price, _ in DESIGNS:
        if arm not in OVERLAY:
            continue
        colour, style = OVERLAY[arm]
        width = 2.8 if arm == "single" else 2.0
        for ax, suffix in zip(axes, ("", "_standard")):
            runs = load_curves(scale, arm + suffix)
            if not runs:
                continue
            mean = np.convolve(np.mean([run[:, SPEED] for run in runs], 0), np.ones(SMOOTH) / SMOOTH, mode="valid")
            ax.plot(runs[0][SMOOTH - 1:, 0] / 1000, mean, color=colour, ls=style, lw=width,
                    zorder=4 if arm == "single" else 3)
        label = "one head (reference)" if n == "1" else (
            f"{n} heads: see {view}, vote on {vote.split(' (')[0]}, "
            f"{'task' if price.startswith('task') else 'own'} price")
        handles.append(plt.Line2D([], [], color=colour, ls=style, lw=width, label=label))
    for ax, title in zip(axes, ("Rescaled reward", "Standard reward")):
        ax.axhline(0, color=INK2, lw=0.6)
        ax.set_title(title, loc="left")
        ax.set_xlabel("environment steps (thousands)")
    axes[0].set_ylabel("forward speed (greedy evaluation)")
    fig.legend(handles=handles, loc="lower center", ncol=2, fontsize=9, handlelength=3.6,
               bbox_to_anchor=(0.5, -0.2), columnspacing=2.5)
    fig.suptitle(f"HalfCheetah: learning curves of the partial-view head designs ({scale} scale, mean of 3 seeds, "
                 f"running mean over {SMOOTH} evaluations)", x=0.125, y=0.98, ha="left", fontsize=11,
                 fontweight="bold")
    fig.savefig(out)
    plt.close(fig)
    print("wrote", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", default="short")
    args = ap.parse_args()
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 6.4), sharey=True, gridspec_kw={"wspace": 0.05})
    labels = [f"{n} heads: see {view}, vote on {vote.split(' (')[0]}\n"
              f"{'task price' if price.startswith('task') else 'own price'} for a torque" if n != "1"
              else "one head (reference)" for _, n, view, vote, price, _ in DESIGNS]
    print("| Heads | A head sees | A head votes on | Price of a torque for the head | Speed, rescaled reward | Seeds "
          "| Speed, standard reward | Seeds |")
    print("|---|---|---|---|---|---|---|---|")
    y = np.arange(len(DESIGNS))[::-1]
    top = 2.25
    for i, (arm, n, view, vote, price, colour) in enumerate(DESIGNS):
        cells = []
        for ax, suffix in zip(axes, ("", "_standard")):
            last = load(args.scale, arm + suffix)
            if last is None:
                cells.append("- | -")
                continue
            v = last[:, SPEED]
            top = max(top, v.max() + 0.45)
            ax.barh(y[i], v.mean(), height=0.62, color=colour, alpha=0.85, zorder=2)
            ax.scatter(v, np.full(len(v), y[i]), s=22, color="white", edgecolors=INK, linewidths=0.9, zorder=3)
            ax.text(max(v.max(), v.mean(), 0) + 0.05, y[i], f"{v.mean():.2f}", va="center", fontsize=9, color=INK)
            cells.append(f"{v.mean():.2f} | {', '.join(f'{x:.2f}' for x in v)}")
        print(f"| {n} | {view} | {vote} | {price} | {cells[0]} | {cells[1]} |")
    for ax, title in zip(axes, ("Rescaled reward", "Standard reward")):
        ax.set_title(title, loc="left")
        ax.set_xlabel("forward speed at the end of the run")
        ax.set_xlim(-0.05, top)
        ax.axvline(0, color=INK2, lw=0.6)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(labels)
    axes[0].tick_params(axis="y", length=0)
    fig.suptitle(f"HalfCheetah: every head design, {args.scale} scale (bar = mean of 3 seeds, dots = the seeds)",
                 x=0.125, y=0.97, ha="left", fontsize=11, fontweight="bold")
    out = os.path.join(HERE, "figures", f"halfcheetah_{args.scale}")
    os.makedirs(out, exist_ok=True)
    fig.savefig(os.path.join(out, "designs.png"))
    plt.close(fig)
    print("wrote", os.path.join(out, "designs.png"))
    overlay(args.scale, os.path.join(out, "designs_curves_all.png"))
    for suffix, name in (("", "rescaled"), ("_standard", "standard")):
        curves(args.scale, suffix, f"HalfCheetah, {name} reward: every head design, greedy evaluation ({args.scale} "
               "scale; thin = a seed, thick = mean; 'end' = mean of the last 3 evaluations)",
               os.path.join(out, f"designs_curves_{name}.png"))


if __name__ == "__main__":
    main()
