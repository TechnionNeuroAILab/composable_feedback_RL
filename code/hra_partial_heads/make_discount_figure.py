"""One setting for both tasks: own play at three discount factors on the fruit task and on the arm task.

    python make_discount_figure.py     # writes figures/one_setting/discount.png and prints the tables

Both tasks: own play (epsilon-greedy data, the heads evaluate the action the agent takes), learning rate 0.0005,
short scale, 3 seeds. Left panel: fruit task, 10 locations and 5 fruits (300 steps = not finished). Right panel:
arm task, 10 spots and 5 targets (200 steps = not finished). Large marker = mean over the seeds of the mean of the
last 10 evaluations; small dots = the seeds. Fewer steps is better.

Second table: every cell divided by the best cell of its task (1.00 = the best of that task), and for every arm
and discount factor the worse of the two tasks. The setting to choose is the one whose worse task is best.
Runs: run_grid.sh and run_reacher.sh (see the README).
"""
import os

import matplotlib.pyplot as plt
import numpy as np

from make_figures import BLUE, MAGENTA, YELLOW   # also sets the shared figure style

HERE = os.path.dirname(os.path.abspath(__file__))
SEEDS, LAST = [1, 2, 3], 10
GAMMAS = ["0.85", "0.9", "0.95"]
# arm -> (label, colour, marker)
ARMS = {"dqn": ("one network (DQN)", BLUE, "s"),
        "sum": ("heads, plain sum (HRA+1)", YELLOW, "D"),
        "A": ("heads, A: confidence coefficients", MAGENTA, "o")}
# task -> (title, time limit, path of a run's file, column with the steps)
TASKS = {
    "fruit": ("Fruit task, 10 locations, 5 fruits", 300,
              lambda g, arm, s: f"grid_short_control_g{g}/opt10_fruit5/{arm}_seed{s}/steps.csv", 1),
    "arm": ("Arm task, 10 spots, 5 targets", 200,
            lambda g, arm, s: f"reacher_short{'' if g == '0.95' else '_g' + g}/spots10/control/{arm}_seed{s}/eval.csv", 2),
}


def last_steps(task, gamma, arm):
    """Mean of the last evaluations, one value per seed; None if a run is missing."""
    _, _, path, col = TASKS[task]
    files = [os.path.join(HERE, "results", path(gamma, arm, s)) for s in SEEDS]
    if not all(os.path.exists(f) for f in files):
        return None
    return np.array([np.loadtxt(f, delimiter=",", skiprows=1)[-LAST:, col].mean() for f in files])


def main():
    steps = {(t, g, a): last_steps(t, g, a) for t in TASKS for g in GAMMAS for a in ARMS}
    fig, axes = plt.subplots(1, len(TASKS), figsize=(5.4 * len(TASKS), 4.0), gridspec_kw={"wspace": 0.22})
    x = np.arange(len(GAMMAS))
    for ax, (task, (title, limit, _, _)) in zip(axes, TASKS.items()):
        for i, (arm, (label, colour, marker)) in enumerate(ARMS.items()):
            dx = (i - (len(ARMS) - 1) / 2) * 0.12
            have = [j for j, g in enumerate(GAMMAS) if steps[(task, g, arm)] is not None]
            ax.plot(x[have] + dx, [steps[(task, GAMMAS[j], arm)].mean() for j in have], color=colour, lw=1.6, zorder=2)
            for j in have:
                v = steps[(task, GAMMAS[j], arm)]
                ax.scatter([x[j] + dx] * len(v), v, s=11, color=colour, alpha=0.7, linewidths=0, zorder=3)
                ax.scatter(x[j] + dx, v.mean(), s=58, color=colour, marker=marker, edgecolors="white", linewidths=1.2,
                           zorder=4, label=label if j == have[0] else None)
        ax.axhline(limit, color="#888888", lw=0.8, ls=(0, (4, 3)), zorder=1)
        ax.text(x[-1] + 0.4, limit, " not finished", va="bottom", ha="right", fontsize=8, color="#666666")
        ax.set_xticks(x)
        ax.set_xticklabels(GAMMAS)
        ax.set_xlim(-0.45, len(GAMMAS) - 0.55)
        ax.set_ylim(0, limit * 1.08)
        ax.set_xlabel("discount factor")
        ax.set_ylabel("steps per evaluation episode")
        ax.set_title(title, loc="left")
        ax.grid(axis="x", visible=False)
    axes[0].legend(loc="lower left", bbox_to_anchor=(0.0, -0.36), ncol=3, fontsize=9)
    fig.suptitle("Own play with the same settings on both tasks: steps at the end of training, fewer is better\n"
                 f"(learning rate 0.0005, short scale, {len(SEEDS)} seeds; small dots = seeds)",
                 x=0.125, y=1.06, ha="left", fontsize=11, fontweight="bold")
    out = os.path.join(HERE, "figures", "one_setting")
    os.makedirs(out, exist_ok=True)
    fig.savefig(os.path.join(out, "discount.png"))
    print("wrote", os.path.join(out, "discount.png"))

    def cell(v):
        return "-" if v is None else f"{v.mean():.0f} ({', '.join(f'{s:.0f}' for s in v)})"

    print("\n| Task | Arm | " + " | ".join(f"discount {g}" for g in GAMMAS) + " |")
    print("|---|---|" + "---|" * len(GAMMAS))
    for task, (title, *_) in TASKS.items():
        for arm, (label, *_) in ARMS.items():
            print(f"| {title} | {label} | " + " | ".join(cell(steps[(task, g, arm)]) for g in GAMMAS) + " |")

    best = {t: min(v.mean() for (tt, _, _), v in steps.items() if tt == t and v is not None) for t in TASKS}
    print("\n| Arm | Discount | " + " | ".join(f"{t}: steps / best of the task" for t in TASKS) + " | worse task |")
    print("|---|---|" + "---|" * (len(TASKS) + 1))
    for arm, (label, *_) in ARMS.items():
        for g in GAMMAS:
            if any(steps[(t, g, arm)] is None for t in TASKS):
                continue
            rel = [steps[(t, g, arm)].mean() / best[t] for t in TASKS]
            print(f"| {label} | {g} | " + " | ".join(f"{r:.2f}" for r in rel) + f" | {max(rel):.2f} |")


if __name__ == "__main__":
    main()
