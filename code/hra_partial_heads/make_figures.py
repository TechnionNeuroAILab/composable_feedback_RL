"""Compare the partial-observation-head arms with the existing HRA runs.

    python make_figures.py --scale short     # writes figures/short/comparison.png and prints a summary table
    python make_figures.py --scale paper --panels-dir <folder>
                                             # also writes every panel as its own figure, action-only arms only

Baselines (DQN, DQN+1, HRA, HRA+1, tabular HRA+2) are read from the Keras runs of the authors' code in
code/code_reproduction/hra/results/<scale>; nothing is re-run for them. The new arms are read from results/<scale>.
Lines are the mean over seeds, bands the min-max range over seeds.
"""
import argparse
import glob
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
KERAS = os.path.join(HERE, "..", "code_reproduction", "hra", "results")
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
MAGENTA, GREEN, VIOLET, RED = "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.titlesize": 10, "axes.titleweight": "bold", "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "legend.frameon": False, "figure.dpi": 150, "savefig.bbox": "tight",
})
EVAL_EVERY = 10

# existing Keras runs: label -> (folder pattern, colour)
BASELINES = {
    "DQN": ("seed*_dqn__*", BLUE),
    "DQN+1": ("seed*_dqn+1__*", ORANGE),
    "HRA": ("seed*_hra__*", AQUA),
    "HRA+1": ("seed*_hra+1__*", YELLOW),
}
# new arms: folder prefix -> (label, colour, line style)
ARMS = {
    "sum": ("HRA+1, PyTorch port", YELLOW, "--"),
    "oracle": ("fruit bit as weight (hand-coded)", INK2, "--"),
    "A": ("A: confidence coefficients", MAGENTA, "-"),
    "B": ("B: learned gate", VIOLET, "-"),
    "oracle_learn": ("fruit bit as weight (hand-coded)", INK2, "--"),
    "A_learn": ("A: confidence coefficients", GREEN, "-"),
    "B_learn": ("B: learned gate", RED, "-"),
}


def load_keras(scale, pattern):
    curves = [np.loadtxt(os.path.join(f, "steps.csv"), delimiter=",", skiprows=1, usecols=1, ndmin=1)
              for f in sorted(glob.glob(os.path.join(KERAS, scale, pattern)))
              if os.path.exists(os.path.join(f, "steps.csv"))]
    if not curves:
        return None
    n = min(len(c) for c in curves)
    return np.array([c[:n] for c in curves])


def load_arm(scale, arm, column="steps"):
    curves = []
    for folder in sorted(glob.glob(os.path.join(HERE, "results", scale, f"{arm}_seed*"))):
        data = np.genfromtxt(os.path.join(folder, "steps.csv"), delimiter=",", names=True)
        curves.append(np.atleast_1d(data[column]))
    if not curves:
        return None
    n = min(len(c) for c in curves)
    return np.array([c[:n] for c in curves])


def smooth(curves, window):
    if window <= 1:
        return curves
    csum = np.cumsum(np.concatenate([np.zeros((len(curves), 1)), curves], axis=1), axis=1)
    idx = np.arange(1, curves.shape[1] + 1)
    lo = np.maximum(idx - window, 0)
    return (csum[:, idx] - csum[:, lo]) / (idx - lo)


def draw(ax, curves, color, label, style="-", band=True):
    x = EVAL_EVERY * (np.arange(curves.shape[1]) + 1)
    if band:
        ax.fill_between(x, curves.min(0), curves.max(0), color=color, alpha=0.15, linewidth=0)
    ax.plot(x, curves.mean(0), color=color, linewidth=2, linestyle=style, label=f"{label} (n={len(curves)})")


LAST = 10  # evaluations averaged for the end-of-training numbers


def curve_axes(ax, title):
    ax.set(title=title, xlabel="Training episodes", ylabel="Steps per evaluation episode", ylim=(0, 310))
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=1, fontsize=8)


def panel_main(ax, scale, window):
    """DQN, HRA+1 and the two weight functions (used in the action choice)."""
    dqn = load_keras(scale, BASELINES["DQN"][0])
    if dqn is not None:
        draw(ax, smooth(dqn, window), BLUE, "DQN, existing run")
    port = load_arm(scale, "sum")
    if port is not None:
        draw(ax, smooth(port, window), YELLOW, "HRA+1 (plain sum)")
    for arm in ("A", "B"):
        curves = load_arm(scale, arm)
        if curves is not None:
            draw(ax, smooth(curves, window), ARMS[arm][1], ARMS[arm][0] + ", action only")
    curve_axes(ax, "DQN, HRA+1, and weights A and B")


def panel_base(ax, scale, window):
    """The existing Keras runs and the PyTorch port of HRA+1."""
    for label, (pattern, color) in BASELINES.items():
        curves = load_keras(scale, pattern)
        if curves is not None:
            draw(ax, smooth(curves, window), color, label + ", existing run")
    port = load_arm(scale, "sum")
    if port is not None:
        draw(ax, smooth(port, window), INK, ARMS["sum"][0], ":", band=False)
    curve_axes(ax, "Existing runs, and the port of HRA+1")


def panel_weight_curves(ax, scale, window, arms, title):
    """HRA+1 (plain sum) against the arms with a weight function."""
    port = load_arm(scale, "sum")
    if port is not None:
        draw(ax, smooth(port, window), YELLOW, "HRA+1 (plain sum)")
    for arm in arms:
        curves = load_arm(scale, arm)
        if curves is not None:
            label, color, style = ARMS[arm]
            draw(ax, smooth(curves, window), color, label, style)
    tab = load_keras(scale, "seed*_tabular_no-gvf_*")
    if tab is not None:
        level = tab[:, -LAST:].mean()
        ax.axhline(level, color=INK2, linewidth=1, linestyle=":")
        ax.text(0, level - 6, "tabular HRA+2, end of its run (existing)", ha="left", va="top", color=INK2, fontsize=8)
    curve_axes(ax, title)


def panel_weight_values(ax, scale, arms, title, verbose=False):
    """Mean weight of a head, split by whether its fruit is on the board."""
    for arm in arms:
        on, off = load_arm(scale, arm, "w_on"), load_arm(scale, arm, "w_off")
        if on is None:
            continue
        color = ARMS[arm][1]
        kind = "" if len(arms) == 1 else ("action + learning: " if arm.endswith("_learn") else "action only: ")
        x = EVAL_EVERY * (np.arange(on.shape[1]) + 1)
        ax.plot(x, on.mean(0), color=color, linewidth=2, label=f"{kind}fruit present")
        ax.plot(x, off.mean(0), color=color, linewidth=2, linestyle="--", label=f"{kind}fruit absent")
        if verbose:
            print(f"{arm:8s} mean weight at the end: fruit present {on[:, -LAST:].mean():.2f}, "
                  f"absent {off[:, -LAST:].mean():.2f}")
    ax.set(title=title, xlabel="Training episodes", ylabel="Mean weight of a head", ylim=(-0.03, 1.03))
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=8)


def end_of_training(scale, learning=True):
    """(label, colour, per-seed mean of the last evaluations) for every arm that has runs."""
    items = []
    for label, (pattern, color) in BASELINES.items():
        curves = load_keras(scale, pattern)
        if curves is not None:
            items.append((label + " (existing)", color, curves[:, -LAST:].mean(1)))
    port = load_arm(scale, "sum")
    if port is not None:
        items.append(("HRA+1 (PyTorch port)", INK, port[:, -LAST:].mean(1)))
    for arm in ("oracle", "A", "B") + (("oracle_learn", "A_learn", "B_learn") if learning else ()):
        curves = load_arm(scale, arm)
        if curves is not None:
            label, color, _ = ARMS[arm]
            suffix = ", action + learning" if arm.endswith("_learn") else ", action only"
            items.append((label.split(" (")[0] + suffix, color, curves[:, -LAST:].mean(1)))
    return sorted(items, key=lambda item: -item[2].mean())


def panel_bar(ax, items):
    for i, (label, color, values) in enumerate(items):
        ax.barh(i, values.mean(), color=color, height=0.62, alpha=0.85)
        ax.scatter(values, np.full(len(values), i), color=INK, s=9, zorder=3)
        ax.text(max(values.max(), values.mean()) + 5, i, f"{values.mean():.0f}", va="center", fontsize=8)
    ax.set_yticks(range(len(items)))
    ax.set_yticklabels([item[0] for item in items], fontsize=8)
    ax.set(title=f"End of training (last {LAST} evaluations)", xlabel="Steps per evaluation episode; dots = seeds",
           xlim=(0, 330))
    ax.grid(axis="y", visible=False)


def main(scale, panels_dir=None):
    window = 10 if scale == "paper" else 1
    fig = plt.figure(figsize=(20, 9.4), layout="constrained")
    panels = fig.subplot_mosaic([["main", "base", "act", "learn"], ["w_a", "w_b", "bar", "bar"]])
    panel_main(panels["main"], scale, window)
    panel_base(panels["base"], scale, window)
    panel_weight_curves(panels["act"], scale, window, ("oracle", "A", "B"), "Weights change the action choice")
    panel_weight_curves(panels["learn"], scale, window, ("oracle_learn", "A_learn", "B_learn"),
                        "Weights change action choice and learning")
    panel_weight_values(panels["w_a"], scale, ("A", "A_learn"), "Option A: weight by fruit present / absent", True)
    panel_weight_values(panels["w_b"], scale, ("B", "B_learn"), "Option B: weight by fruit present / absent", True)
    items = end_of_training(scale)
    panel_bar(panels["bar"], items)
    fig.suptitle("Partial-observation heads with a weight function, fruit collection "
                 "(fewer steps is better; 300 = time limit)", fontweight="bold", y=1.03)
    fig.text(0.5, -0.02, f"Scale: {scale}. Line: mean over seeds, band: min-max."
             + (" Curves are a moving average over 100 episodes." if window > 1 else ""),
             ha="center", va="top", color=INK2, fontsize=8)
    out = os.path.join(HERE, "figures", scale)
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, "comparison.png")
    fig.savefig(path)
    plt.close(fig)
    print("wrote", os.path.relpath(path, HERE))

    print(f"\nSteps per evaluation episode, mean of the last {LAST} evaluations")
    for label, _, values in sorted(items, key=lambda item: item[2].mean()):
        print(f"  {label:48s} {values.mean():6.1f}   seeds: " + "  ".join(f"{v:.0f}" for v in values))

    if panels_dir:
        # every panel as its own figure; only the arms whose weights are used in the action choice
        os.makedirs(panels_dir, exist_ok=True)
        single = [
            ("01_dqn_hra1_weights_a_b", (6.4, 4.2), lambda ax: panel_main(ax, scale, window)),
            ("02_existing_runs_and_port", (6.4, 4.2), lambda ax: panel_base(ax, scale, window)),
            ("03_weights_in_action_choice", (6.4, 4.2), lambda ax: panel_weight_curves(
                ax, scale, window, ("oracle", "A", "B"), "Weights change the action choice")),
            ("04_weight_a_present_absent", (6.4, 4.2), lambda ax: panel_weight_values(
                ax, scale, ("A",), "Weight A: fruit present / absent")),
            ("05_weight_b_present_absent", (6.4, 4.2), lambda ax: panel_weight_values(
                ax, scale, ("B",), "Weight B: fruit present / absent")),
            ("06_end_of_training", (8.0, 3.6), lambda ax: panel_bar(ax, end_of_training(scale, learning=False))),
        ]
        for name, size, paint in single:
            fig, ax = plt.subplots(figsize=size, layout="constrained")
            paint(ax)
            fig.savefig(os.path.join(panels_dir, name + ".png"), dpi=200)
            plt.close(fig)
            print("wrote", os.path.join(panels_dir, name + ".png"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--scale", default="short")
    parser.add_argument("--panels-dir", default=None, help="also write each panel as a separate figure here")
    args = parser.parse_args()
    main(args.scale, args.panels_dir)
