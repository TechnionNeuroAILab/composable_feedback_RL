"""LunarLander and Minecart with one head per reward (reward_heads.py): learning curves and tables.

    python make_reward_heads_figure.py     # writes figures/reward_heads/curves.png and prints the tables

Panels: LunarLander at the one setting (discount 0.85) and at discount 0.99; Minecart at the one setting, at
discount 0.99, and without the fuel cost at discount 0.85. Lines: mean over 5 seeds of the greedy return, running
mean over 3 evaluations. Table: mean of the last 10 evaluations (the last 50,000 steps), seeds in brackets.
"""
import os

import matplotlib.pyplot as plt
import numpy as np

from make_summary_figure import METHODS      # labels and colours of the four methods; also sets the figure style

HERE = os.path.dirname(os.path.abspath(__file__))
SEEDS, LAST, SMOOTH = [1, 2, 3, 4, 5], 10, 3
# folder, title, y label, y range, reference lines (value, label)
PANELS = [
    ("lunarlander_short", "LunarLander, discount 0.85 (the one setting)", "return", (-320, 260),
     [(200, "solved"), (-178, "random play")]),
    ("lunarlander_short_g0.99", "LunarLander, discount 0.99", "return", (-320, 260),
     [(200, "solved"), (-178, "random play")]),
    None,                                                                      # the legend
    ("minecart_short", "Minecart, discount 0.85 (the one setting)", "return", (-21.5, 1.5),
     [(-20, "stands still until the time limit"), (-0.3, "leaves the base and comes straight back")]),
    ("minecart_short_g0.99", "Minecart, discount 0.99", "return", (-21.5, 1.5),
     [(-20, "stands still until the time limit"), (-0.3, "leaves the base and comes straight back")]),
    ("minecart_short_oreonly", "Minecart without the fuel cost, discount 0.85", "ore delivered (a full cart is 1.5)",
     (-0.05, 1.55), []),
]


def load(folder, method):
    """names, array (seeds, evaluations, columns); None if a run is missing or still going."""
    runs = [os.path.join(HERE, "results", folder, f"{method}_seed{s}") for s in SEEDS]
    if not all(os.path.exists(os.path.join(r, "model.pt")) for r in runs):
        return None, None
    with open(os.path.join(runs[0], "eval.csv")) as f:
        names = f.readline().strip().split(",")
    return names, np.stack([np.loadtxt(os.path.join(r, "eval.csv"), delimiter=",", skiprows=1) for r in runs])


def main():
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 7.8), gridspec_kw={"wspace": 0.24, "hspace": 0.42})
    kernel = np.ones(SMOOTH) / SMOOTH
    for ax, panel in zip(axes.flat, PANELS):
        if panel is None:
            ax.axis("off")
            continue
        folder, title, ylabel, ylim, refs = panel
        for value, label in refs:
            ax.axhline(value, color="#999999", lw=0.8, ls=(0, (4, 3)), zorder=1)
            ax.text(0.985, value, label, transform=ax.get_yaxis_transform(), ha="right", va="bottom", fontsize=8,
                    color="#666666")
        print(f"\n{title}")
        for m, (label, colour, width) in METHODS.items():
            names, d = load(folder, m)
            if d is None:
                continue
            c = names.index
            ax.plot(d[0, SMOOTH - 1:, c("step")] / 1000, np.convolve(d[:, :, c("return")].mean(0), kernel, "valid"),
                    color=colour, lw=width, zorder=4 if m == "dqn" else 3, label=label)
            end = d[:, -LAST:].mean(1)
            ret = end[:, c("return")]
            digits = 0 if "Lunar" in title else 2
            parts = ", ".join(f"{n[2:]} {end[:, c(n)].mean():.{digits}f}" for n in names if n.startswith("r_"))
            weights = ", ".join(f"{n[2:]} {end[:, c(n)].mean():.2f}" for n in names if n.startswith("w_"))
            print(f"| {label} | {ret.mean():.{digits}f} ({', '.join(f'{v:.{digits}f}' for v in ret)}) | "
                  f"{ret.std(ddof=1) / np.sqrt(len(ret)):.{digits}f} | {end[:, c('success')].mean():.2f} | "
                  f"{end[:, c('steps')].mean():.0f} | {parts} | {weights if m in ('A', 'B') else '-'} |")
        ax.set_title(f"{title}\nmore is better", loc="left")
        ax.set_ylabel(ylabel)
        ax.set_xlabel("training steps (thousands)")
        ax.set_ylim(*ylim)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    axes.flat[2].legend(handles, labels, loc="center left", fontsize=10.5, handlelength=3.0, labelspacing=1.1)
    fig.suptitle("LunarLander and Minecart with one head per reward: own play, learning rate 0.0005, Adam, batch size 32\n"
                 f"(300,000 steps, mean of {len(SEEDS)} seeds)", x=0.125, y=1.0, ha="left", fontsize=12,
                 fontweight="bold")
    out = os.path.join(HERE, "figures", "reward_heads")
    os.makedirs(out, exist_ok=True)
    fig.savefig(os.path.join(out, "curves.png"))
    print("\nwrote", os.path.join(out, "curves.png"))


if __name__ == "__main__":
    main()
