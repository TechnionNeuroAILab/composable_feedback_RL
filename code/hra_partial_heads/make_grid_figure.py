"""Figure and table for the fruit grid (run_grid.sh): the same board with more or fewer fruit locations and fruits.

    python make_grid_figure.py --scale short      # writes figures/grid_<scale>/grid.png and prints the table

Left panel: steps per evaluation episode (mean of the last 10 evaluations; the last 50 at paper scale, as in the
paper-scale table of the README); marker = mean over seeds, line = range
over seeds. Right panel: steps saved against the plain sum on the same seed (same heads, same evaluation episodes);
small dots = seeds, large marker = mean.
"""
import argparse
import os

import matplotlib.pyplot as plt
import numpy as np

from make_figures import GRID, INK, INK2, MAGENTA, VIOLET, YELLOW   # also sets the shared figure style

HERE = os.path.dirname(os.path.abspath(__file__))
CONFIGS = [(5, 3), (10, 2), (10, 5), (10, 8), (20, 5), (20, 10)]
# arm -> (label, colour, marker); colours as in make_figures.py
ARMS = {"sum": ("plain sum (HRA+1)", YELLOW, "s"), "oracle": ("fruit bit as weight (hand-coded)", INK2, "D"),
        "A": ("A: confidence coefficients", MAGENTA, "o"), "B": ("B: learned gate", VIOLET, "^")}


def last(scale, k, n, arm, seed, col=1, n_last=10):
    path = os.path.join(HERE, "results", f"grid_{scale}", f"opt{k}_fruit{n}", f"{arm}_seed{seed}", "steps.csv")
    return np.loadtxt(path, delimiter=",", skiprows=1)[-n_last:, col].mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", default="short")
    args = ap.parse_args()
    seeds = {"smoke": [1], "short": [1, 2, 3], "paper": [1, 2, 3, 4, 5]}[args.scale]
    n_last = 50 if args.scale == "paper" else 10
    steps = {(c, a): np.array([last(args.scale, *c, a, s, n_last=n_last) for s in seeds]) for c in CONFIGS for a in ARMS}

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.2), gridspec_kw={"wspace": 0.16})
    x = np.arange(len(CONFIGS))
    for ax, saving in zip(axes, (False, True)):
        arms = [a for a in ARMS if not (saving and a == "sum")]
        for i, arm in enumerate(arms):
            label, colour, marker = ARMS[arm]
            dx = (i - (len(arms) - 1) / 2) * 0.17
            for j, c in enumerate(CONFIGS):
                v = steps[(c, "sum")] - steps[(c, arm)] if saving else steps[(c, arm)]
                ax.plot([x[j] + dx] * 2, [v.min(), v.max()], color=colour, lw=1.4, alpha=0.55, zorder=2)
                if saving:
                    ax.scatter([x[j] + dx] * len(v), v, s=10, color=colour, alpha=0.7, zorder=3, linewidths=0)
                ax.scatter(x[j] + dx, v.mean(), s=52, color=colour, marker=marker, edgecolors="white", linewidths=1.2,
                           zorder=4, label=label if j == 0 else None)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{k} options\n{n} fruits" for k, n in CONFIGS], fontsize=8)
        ax.grid(axis="x", visible=False)
        for j in x[:-1]:
            ax.axvline(j + 0.5, color=GRID, lw=0.8, zorder=1)
    axes[0].set_title("Steps to collect all fruit (fewer is better)", loc="left")
    axes[0].set_ylabel("steps per evaluation episode")
    axes[0].set_ylim(0, None)
    axes[1].set_title("Steps saved against the plain sum, same seed", loc="left")
    axes[1].set_ylabel("steps saved")
    axes[1].axhline(0, color=INK, lw=0.8, zorder=1)
    axes[0].legend(loc="upper left", fontsize=8)
    fig.suptitle(f"Fruit task with more or fewer locations and fruits ({args.scale} scale, {len(seeds)} seeds)",
                 x=0.125, ha="left", fontsize=11, fontweight="bold")
    out = os.path.join(HERE, "figures", f"grid_{args.scale}")
    os.makedirs(out, exist_ok=True)
    fig.savefig(os.path.join(out, "grid.png"))
    print("wrote", os.path.join(out, "grid.png"))

    print("| Options | Fruits | plain sum | hand-coded | A | B | saved by A (seeds) | saved by B (seeds) | B weight, fruit absent |")
    print("|---|---|---|---|---|---|---|---|---|")
    for c in CONFIGS:
        sav = {a: ", ".join(f"{v:.0f}" for v in steps[(c, "sum")] - steps[(c, a)]) for a in ("A", "B")}
        w_off = np.mean([last(args.scale, *c, "B", s, col=5, n_last=n_last) for s in seeds])
        print(f"| {c[0]} | {c[1]} | " + " | ".join(f"{steps[(c, a)].mean():.0f}" for a in ARMS)
              + f" | {sav['A']} | {sav['B']} | {w_off:.2f} |")


if __name__ == "__main__":
    main()
