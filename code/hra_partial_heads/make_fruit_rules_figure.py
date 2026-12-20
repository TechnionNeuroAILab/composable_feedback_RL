"""Fruit task (10 locations, 5 fruits): own play against the paper's rule, for the one network, HRA+1 and A.

    python make_fruit_rules_figure.py     # writes figures/grid_short/fruit_own_play_vs_paper.png, prints the table

Columns: the two settings of the HRA paper (its HRA setting: discount 0.99, learning rate 0.001; its DQN setting:
discount 0.85, learning rate 0.0005). Colour = arm; solid = own play, dotted = paper's rule (random play).
Steps of the greedy evaluation episodes until all fruit is eaten (300 = not finished; fewer is better), mean over
the seeds, running mean over 5 evaluations. The table gives the mean of the last 10 evaluations.
Runs: run_grid.sh with CONFIGS=10:5 (see the README).
"""
import os

import matplotlib.pyplot as plt
import numpy as np

from make_figures import BLUE, INK, MAGENTA, YELLOW   # also sets the shared figure style

HERE = os.path.dirname(os.path.abspath(__file__))
SEEDS = [1, 2, 3]
SMOOTH, LAST = 5, 10
EPISODE, STEPS, SCORE, TRAIN_STEPS = 0, 1, 2, 3
# column -> (title, result folder suffix)
SETTINGS = [("discount 0.99, learning rate 0.001\n(the paper's HRA setting)", ""),
            ("discount 0.85, learning rate 0.0005\n(the paper's DQN setting)", "_g0.85")]
# rule -> (name, result folder tag, line style)
RULES = [("own play", "_control", "-"), ("paper's rule (random play)", "", (0, (1, 1.6)))]
# arm -> (label, colour, line width)
ARMS = {"dqn": ("one network (DQN)", BLUE, 2.8),
        "sum": ("heads, plain sum (HRA+1)", YELLOW, 2.0),
        "A": ("heads, A: confidence coefficients", MAGENTA, 2.0)}


def load(rule_tag, suffix, arm):
    """(seeds, evaluations, columns) or None if a run is missing."""
    runs = []
    for seed in SEEDS:
        path = os.path.join(HERE, "results", f"grid_short{rule_tag}{suffix}", "opt10_fruit5", f"{arm}_seed{seed}",
                            "steps.csv")
        if not os.path.exists(path):
            return None
        runs.append(np.loadtxt(path, delimiter=",", skiprows=1))
    return np.stack(runs)


def main():
    fig, axes = plt.subplots(1, len(SETTINGS), figsize=(5.8 * len(SETTINGS), 4.3), sharey=True, squeeze=False,
                             gridspec_kw={"wspace": 0.06})
    print("| Setting | Arm | Steps, own play | Seeds | Fruit eaten | Steps, paper's rule | Seeds | Fruit eaten |")
    print("|---|---|---|---|---|---|---|---|")
    kernel = np.ones(SMOOTH) / SMOOTH
    for ax, (title, suffix) in zip(axes[0], SETTINGS):
        for arm, (label, colour, width) in ARMS.items():
            cells = []
            for _, rule_tag, style in RULES:
                d = load(rule_tag, suffix, arm)
                if d is None:
                    cells.append("- | - | -")
                    continue
                x = d[:, SMOOTH - 1:, TRAIN_STEPS].mean(0) / 1000
                ax.plot(x, np.convolve(d[:, :, STEPS].mean(0), kernel, mode="valid"), color=colour, ls=style,
                        lw=width, zorder=4 if arm == "dqn" else 3)
                last = d[:, -LAST:, STEPS].mean(1)
                cells.append(f"{last.mean():.0f} | {', '.join(f'{v:.0f}' for v in last)} | "
                             f"{d[:, -LAST:, SCORE].mean():.2f}")
            print(f"| {title.split(chr(10))[0]} | {label} | {cells[0]} | {cells[1]} |")
        ax.set_ylim(0, 310)
        ax.set_title(title, loc="left")
        ax.set_xlabel("training steps (thousands)")
    axes[0, 0].set_ylabel("steps to eat all fruit\n(300 = not finished)")
    handles = [plt.Line2D([], [], color=c, lw=w, label=label) for label, c, w in ARMS.values()]
    handles += [plt.Line2D([], [], color=INK, lw=1.6, ls=style, label=f"{'solid' if style == '-' else 'dotted'}: {name}")
                for name, _, style in RULES]
    fig.legend(handles=handles, loc="lower center", ncol=5, fontsize=9, handlelength=3.4, bbox_to_anchor=(0.5, -0.12))
    fig.suptitle("Fruit task (10 locations, 5 fruits): own play against the paper's rule, fewer steps is better\n"
                 f"(short scale, mean of {len(SEEDS)} seeds, running mean over {SMOOTH} evaluations)",
                 x=0.125, y=1.1, ha="left", fontsize=11, fontweight="bold")
    out = os.path.join(HERE, "figures", "grid_short", "fruit_own_play_vs_paper.png")
    fig.savefig(out)
    plt.close(fig)
    print("wrote", out)


if __name__ == "__main__":
    main()
