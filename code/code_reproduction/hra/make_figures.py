"""Plot Figure 3 of the HRA paper (fruit collection) from the runs in results/<scale>/.

    python make_figures.py --scale short     # writes figures/short/fig3_fruit_collection.png

Left: steps per evaluation episode against training episodes for DQN, DQN+1,
HRA and HRA+1. Right: the first 200 episodes for HRA+1 and the two tabular
agents, HRA+2 (tabular, no GVFs) and HRA+3 (tabular with GVFs).
Lines are the mean over seeds, bands are the min-max range over seeds.

This file is not part of the original HRA release.
"""

import argparse
import glob
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.titlesize": 10, "axes.titleweight": "bold", "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "legend.frameon": False, "figure.dpi": 150, "savefig.bbox": "tight",
})

# label -> (folder pattern, training episodes between two evaluations, colour)
DEEP = {
    "DQN": ("seed*_dqn__*", BLUE),
    "DQN+1": ("seed*_dqn+1__*", ORANGE),
    "HRA": ("seed*_hra__*", AQUA),
    "HRA+1": ("seed*_hra+1__*", YELLOW),
}
TABULAR = {
    "HRA+2 (tabular)": ("seed*_tabular_no-gvf_*", BLUE),
    "HRA+3 (tabular, GVFs)": ("seed*_tabular_gvf_*", ORANGE),
}
DEEP_EVAL_EVERY = 10  # eps_per_epoch in dqn/config.yaml


def load(scale, pattern):
    """Steps-per-episode curves of all seeds matching the pattern, cut to a common length."""
    curves = []
    for folder in sorted(glob.glob(os.path.join(HERE, "results", scale, pattern))):
        path = os.path.join(folder, "steps.csv")
        if os.path.exists(path):
            curves.append(np.loadtxt(path, delimiter=",", skiprows=1, usecols=1, ndmin=1))
    if not curves:
        return None
    n = min(len(c) for c in curves)
    return np.array([c[:n] for c in curves])


def smooth(curves, window):
    """Moving average over the last ``window`` evaluations (shorter at the start)."""
    if window <= 1:
        return curves
    csum = np.cumsum(np.concatenate([np.zeros((len(curves), 1)), curves], axis=1), axis=1)
    idx = np.arange(1, curves.shape[1] + 1)
    lo = np.maximum(idx - window, 0)
    return (csum[:, idx] - csum[:, lo]) / (idx - lo)


def draw(ax, x, curves, color, label):
    ax.fill_between(x, curves.min(0), curves.max(0), color=color, alpha=0.18, linewidth=0)
    ax.plot(x, curves.mean(0), color=color, linewidth=2, label=f"{label} (n={len(curves)})")


def main(scale):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    hra1 = None
    window = 10 if scale == "paper" else 1  # the paper's long curves are smoothed; 10 evaluations = 100 episodes
    for label, (pattern, color) in DEEP.items():
        curves = load(scale, pattern)
        if curves is None:
            continue
        x = DEEP_EVAL_EVERY * (np.arange(curves.shape[1]) + 1)
        draw(axes[0], x, smooth(curves, window), color, label)
        if label == "HRA+1":
            hra1 = (x, curves)
        print(f"{label:6s} seeds={len(curves)} evaluations={curves.shape[1]} "
              f"mean steps over last 10 evaluations: {curves[:, -10:].mean():.1f}")
    if hra1 is not None:
        keep = hra1[0] <= 200
        draw(axes[1], hra1[0][keep], hra1[1][:, keep], YELLOW, "HRA+1")
    for label, (pattern, color) in TABULAR.items():
        curves = load(scale, pattern)
        if curves is None:
            continue
        draw(axes[1], np.arange(curves.shape[1]), curves, color, label)
        print(f"{label} seeds={len(curves)} episodes={curves.shape[1] - 1} "
              f"mean steps over last 10 evaluations: {curves[:, -10:].mean():.1f}")
    axes[0].set(xlabel="Training episodes", ylabel="Steps per evaluation episode", ylim=(0, 310),
                title="Deep agents" + (" (moving average over 100 episodes)" if window > 1 else ""))
    axes[1].set(xlabel="Training episodes", ylim=(0, 310), title="Adding domain knowledge (first 200 episodes)")
    for ax in axes:
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2)
    fig.suptitle("HRA Fig. 3: fruit collection (fewer steps is better; 300 = time limit)", y=1.02,
                 fontweight="bold")
    fig.text(0.5, -0.2, f"Line: mean over seeds, band: min-max. Scale: {scale}. Official HRA code.",
             ha="center", va="top", color=INK2, fontsize=8)
    out = os.path.join(HERE, "figures", scale)
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, "fig3_fruit_collection.png")
    fig.savefig(path)
    print("wrote", os.path.relpath(path, HERE))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--scale", default="short")
    main(parser.parse_args().scale)
