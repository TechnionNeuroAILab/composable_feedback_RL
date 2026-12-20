"""Learning curves of the arm task with on / off targets (run_reacher.sh).

    python make_reacher_figure.py --scale short     # writes figures/reacher_<scale>/steps.png and prints the table
                                                    # and curves_all.png

own_play_vs_paper.png: the two learning rules compared for the one network, HRA+1 and A. Rows: the settings.
Columns: the discount factors. Colour = arm; solid = own play, dotted = paper's rule (random play). Mean over the
seeds, running mean over 3 evaluations. Drawn only where both rules were run.

curves_all.png: every learning curve in the same axes, one panel per setting (mean over the seeds, running mean
over 3 evaluations, no bands). Colour = arm; line style = learning setting.

steps.png:

Rows: the two settings (4 spots with 2 targets, 10 spots with 5 targets). Columns: the learning settings (paper's
rule = random play; own play = the agent's own play, which the README calls the bike's rule, at two discount
factors). One line per arm: steps of the greedy episodes until all
targets are collected (200 = not finished; fewer is better), mean over the seeds, running mean over 5 evaluations.
The band is the range over the seeds. The table gives the mean of the last 10 evaluations.
"""
import argparse
import os

import matplotlib.pyplot as plt
import numpy as np

from make_figures import BLUE, INK, INK2, MAGENTA, VIOLET, YELLOW   # also sets the shared figure style

HERE = os.path.dirname(os.path.abspath(__file__))
SETTINGS = [(4, 2), (10, 5)]
# column -> (title, result folder suffix, rule)
PANELS = [("paper's rule, gamma 0.95", "", "random"),
          ("own play, gamma 0.95", "", "control"),
          ("own play, gamma 0.9", "_g0.9", "control")]
# arm -> (label, colour, line style)
ARMS = {"dqn": ("one network (DQN)", BLUE, ":"),
        "sum": ("heads, plain sum (HRA+1)", YELLOW, "--"),
        "oracle": ("heads, hand-coded weight", INK2, "--"),
        "A": ("heads, A: confidence coefficients", MAGENTA, "-"),
        "B": ("heads, B: learned gate", VIOLET, "-")}
SMOOTH, LAST = 5, 10
STEP, COLLECTED, STEPS, FINISHED, W_ON, W_OFF = range(6)


def load(scale, tag, spots, rule, arm):
    folder = os.path.join(HERE, "results", f"reacher_{scale}{tag}", f"spots{spots}", rule)
    runs = [np.loadtxt(os.path.join(folder, f"{arm}_seed{s}", "eval.csv"), delimiter=",", skiprows=1)
            for s in range(1, 10) if os.path.exists(os.path.join(folder, f"{arm}_seed{s}", "eval.csv"))]
    return np.array(runs) if runs else None      # (seeds, evaluations, columns of eval.csv)


def smooth(y):
    return np.array([np.convolve(row, np.ones(SMOOTH) / SMOOTH, mode="valid") for row in y])


# the overlay figure: result folder suffix, rule -> (discount factor, line style, its name in the legend)
LEARNING = {("_g0.9", "control"): ("0.9", "-", "solid"),
            ("", "control"): ("0.95", (0, (5, 2)), "dashed"),
            ("", "random"): ("0.95", (0, (1, 1.6)), "dotted")}
RULE_NAMES = {"control": "own play", "random": "paper's rule"}
RULE_NOTES = {"control": "all learned from the agent's own play", "random": "all learned from random play"}
OVERLAY_SMOOTH = 3


def overlay(scale, out):
    """Every learning curve in the same axes, one panel per setting that was run at this scale."""
    settings = [st for st in SETTINGS if any(load(scale, tag, st[0], rule, arm) is not None
                                             for tag, rule in LEARNING for arm in ARMS)]
    fig, axes = plt.subplots(1, len(settings), figsize=(6.5 * len(settings), 5.6), sharey=True, squeeze=False,
                             gridspec_kw={"wspace": 0.05})
    used = {}                                    # learning setting -> the arms that were run with it
    for ax, (spots, on) in zip(axes[0], settings):
        for (tag, rule), (_, style, _) in LEARNING.items():
            for arm, (_, colour, _) in ARMS.items():
                d = load(scale, tag, spots, rule, arm)
                if d is None:
                    continue
                used.setdefault((tag, rule), set()).add(arm)
                mean = np.convolve(d[:, :, STEPS].mean(0), np.ones(OVERLAY_SMOOTH) / OVERLAY_SMOOTH, mode="valid")
                ax.plot(d[0, OVERLAY_SMOOTH - 1:, STEP] / 1000, mean, color=colour, ls=style,
                        lw=2.8 if arm == "dqn" else 2.0, zorder=4 if arm == "dqn" else 3)
        ax.set_ylim(0, 205)
        ax.set_title(f"{spots} spots, {on} targets", loc="left")
        ax.set_xlabel("training steps (thousands)")
    axes[0, 0].set_ylabel("steps to collect all targets\n(200 = not finished; fewer is better)")
    handles = [plt.Line2D([], [], color=c, lw=2.8 if arm == "dqn" else 2.0, label=l) for arm, (l, c, _) in ARMS.items()]
    rules = {rule for _, rule in used}
    for key, (gamma, style, word) in LEARNING.items():
        if key not in used:
            continue
        label = f"{word}: discount {gamma}"
        if len(rules) > 1:                       # the rule is named per line style only when the figure has both
            label = f"{word}: {RULE_NAMES[key[1]]}, discount {gamma}"
        if used[key] == {"dqn", "sum"}:
            label += " (DQN and HRA+1 only)"
        elif used[key] == set(ARMS) - {"dqn"}:
            label += " (heads only)"
        handles.append(plt.Line2D([], [], color=INK, lw=1.6, ls=style, label=label))
    rule_note = f",\n{RULE_NOTES[rules.pop()]}" if len(rules) == 1 else ""
    fig.legend(handles=handles, loc="lower center", ncol=2 if len(settings) == 1 else 4, fontsize=9, handlelength=3.6,
               bbox_to_anchor=(0.5, -0.2 if len(settings) == 1 else -0.1), columnspacing=2.5)
    fig.suptitle(f"Robot arm with on / off targets: every learning curve{rule_note}\n({scale} scale, mean of 3 seeds, "
                 f"running mean over {OVERLAY_SMOOTH} evaluations)", x=0.125, y=1.07 if rule_note else 1.03, ha="left", fontsize=11,
                 fontweight="bold")
    fig.savefig(out)
    plt.close(fig)
    print("wrote", out)


COMPARE_ARMS = ("dqn", "sum", "A")
COMPARE_GAMMAS = [("0.95", ""), ("0.9", "_g0.9")]            # discount factor, result folder suffix
COMPARE_RULES = [("control", "own play", "-"), ("random", "paper's rule (random play)", (0, (1, 1.6)))]


def compare_rules(scale, out):
    """Own play against the paper's rule, for the one network, HRA+1 and A."""
    gammas = [g for g in COMPARE_GAMMAS if all(load(scale, g[1], st[0], rule, "sum") is not None
                                               for st in SETTINGS for rule, _, _ in COMPARE_RULES)]
    if not gammas:
        return
    fig, axes = plt.subplots(len(SETTINGS), len(gammas), figsize=(5.6 * len(gammas), 3.7 * len(SETTINGS)),
                             sharex=True, sharey=True, squeeze=False, gridspec_kw={"wspace": 0.06, "hspace": 0.3})
    print("| Setting | Discount | Arm | Steps, own play | Seeds | Steps, paper's rule | Seeds |")
    print("|---|---|---|---|---|---|---|")
    for r, (spots, on) in enumerate(SETTINGS):
        for c, (gamma, tag) in enumerate(gammas):
            ax = axes[r, c]
            for arm in COMPARE_ARMS:
                label, colour, _ = ARMS[arm]
                cells = []
                for rule, _, style in COMPARE_RULES:
                    d = load(scale, tag, spots, rule, arm)
                    if d is None:
                        cells.append("- | -")
                        continue
                    mean = np.convolve(d[:, :, STEPS].mean(0), np.ones(OVERLAY_SMOOTH) / OVERLAY_SMOOTH, mode="valid")
                    ax.plot(d[0, OVERLAY_SMOOTH - 1:, STEP] / 1000, mean, color=colour, ls=style,
                            lw=2.8 if arm == "dqn" else 2.0, zorder=4 if arm == "dqn" else 3)
                    last = d[:, -LAST:, STEPS].mean(1)
                    cells.append(f"{last.mean():.0f} | {', '.join(f'{v:.0f}' for v in last)}")
                print(f"| {spots} spots, {on} targets | {gamma} | {label} | {cells[0]} | {cells[1]} |")
            ax.set_ylim(0, 205)
            ax.set_title(f"{spots} spots, {on} targets, discount {gamma}", loc="left")
            if r == len(SETTINGS) - 1:
                ax.set_xlabel("training steps (thousands)")
            if c == 0:
                ax.set_ylabel("steps to collect all targets\n(200 = not finished)")
    handles = [plt.Line2D([], [], color=ARMS[a][1], lw=2.8 if a == "dqn" else 2.0, label=ARMS[a][0]) for a in COMPARE_ARMS]
    handles += [plt.Line2D([], [], color=INK, lw=1.6, ls=style, label=f"{'solid' if style == '-' else 'dotted'}: {name}")
                for _, name, style in COMPARE_RULES]
    fig.legend(handles=handles, loc="lower center", ncol=5, fontsize=9, handlelength=3.4, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle(f"Robot arm with on / off targets: own play against the paper's rule, fewer steps is better\n"
                 f"({scale} scale, mean of 3 seeds, running mean over {OVERLAY_SMOOTH} evaluations)",
                 x=0.125, y=1.0, ha="left", fontsize=11, fontweight="bold")
    fig.savefig(out)
    plt.close(fig)
    print("wrote", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", default="short")
    args = ap.parse_args()
    def has(spots, tag, rule):
        return any(load(args.scale, tag, spots, rule, arm) is not None for arm in ARMS)
    # only the settings and learning settings that were run at this scale
    settings = [st for st in SETTINGS if any(has(st[0], tag, rule) for _, tag, rule in PANELS)]
    panels = [pn for pn in PANELS if any(has(st[0], pn[1], pn[2]) for st in settings)]
    fig, axes = plt.subplots(len(settings), len(panels), figsize=(4.5 * len(panels), 3.5 * len(settings)),
                             sharex=True, sharey=True, squeeze=False, gridspec_kw={"wspace": 0.06, "hspace": 0.3})
    print("| Setting | Learning | Arm | Steps to collect all | Seeds | Collected | Finished | w on | w off |")
    print("|---|---|---|---|---|---|---|---|---|")
    for r, (spots, on) in enumerate(settings):
        for c, (rule_name, tag, rule) in enumerate(panels):
            ax = axes[r, c]
            for arm, (label, colour, style) in ARMS.items():
                d = load(args.scale, tag, spots, rule, arm)
                if d is None:
                    continue
                x, y = d[0, SMOOTH - 1:, STEP] / 1000, smooth(d[:, :, STEPS])
                ax.fill_between(x, y.min(0), y.max(0), color=colour, alpha=0.12, linewidth=0)
                ax.plot(x, y.mean(0), color=colour, lw=2, ls=style)
                last = d[:, -LAST:, :].mean(1)
                weights = "- | - |" if arm == "dqn" else f"{last[:, W_ON].mean():.2f} | {last[:, W_OFF].mean():.2f} |"
                print(f"| {spots} spots, {on} targets | {rule_name} | {label} | {last[:, STEPS].mean():.0f} | "
                      f"{', '.join(f'{v:.0f}' for v in last[:, STEPS])} | {last[:, COLLECTED].mean():.2f} of {on} | "
                      f"{last[:, FINISHED].mean():.2f} | " + weights)
            ax.set_ylim(0, 205)
            ax.set_title(f"{spots} spots, {on} targets\n{rule_name}", loc="left")
            if r == len(settings) - 1:
                ax.set_xlabel("training steps (thousands)")
            if c == 0:
                ax.set_ylabel("steps to collect all targets\n(200 = not finished)")
    handles = [plt.Line2D([], [], color=c, lw=2, ls=s, label=l) for l, c, s in ARMS.values()]
    wide = len(panels) >= 3
    fig.legend(handles=handles, loc="lower center", ncol=5 if wide else 3, fontsize=9,
               bbox_to_anchor=(0.5, 0.0 if len(settings) > 1 else -0.2))
    fig.suptitle(f"Robot arm with on / off targets: heads against one network, fewer steps is better\n"
                 f"({args.scale} scale, 3 seeds, running mean over {SMOOTH} evaluations)",
                 x=0.125, y=1.02 if len(settings) > 1 else 1.12, ha="left", fontsize=11, fontweight="bold")
    out = os.path.join(HERE, "figures", f"reacher_{args.scale}")
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, "steps.png")
    fig.savefig(path)
    plt.close(fig)
    print("wrote", path)
    overlay(args.scale, os.path.join(out, "curves_all.png"))
    compare_rules(args.scale, os.path.join(out, "own_play_vs_paper.png"))


if __name__ == "__main__":
    main()
