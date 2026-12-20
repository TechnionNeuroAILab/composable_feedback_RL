"""The four methods on every task with the one chosen setting: own play, discount 0.85, learning rate 0.0005.

    python make_summary_figure.py     # writes figures/one_setting/summary.png and prints the tables
    python make_summary_figure.py --aligned     # summary_aligned.png: every task with the fruit code's training
                                                # details (RMSprop, batch size 32, an update every 4 steps)
    python make_summary_figure.py --adam        # summary_adam.png: every task with Adam, batch size 32, an update
                                                # every 4 steps
The last two also print the three sets of training details side by side. --adam also writes
halfcheetah_long.png: HalfCheetah at 1,000,000 steps with the same setting (band = range over the seeds). Without an option every task has the
training details of its own code (fruit and Four-room: RMSprop, batch 32; arm: Adam, batch 64; bike: Adam, batch
128, an update every 10 steps).

One panel per task: the learning curves of the one network (DQN), the heads with the plain sum (HRA+1), A and B.
Mean over 5 seeds, running mean over a few evaluations (SMOOTH below). Fruit and arm: steps of the greedy episodes,
fewer is better. Four-room, bike, LunarLander and Minecart: greedy return, more is better. HalfCheetah, LunarLander
and Minecart were run with Adam and batch 32 only, so they are in the --adam figure only.

First table: the end of training (mean of the last evaluations, as in the task's own section of the README), seeds
in brackets. Second table: the same on one scale for all tasks: 1.00 = the best method of that task, 0 = no
learning (the time limit on fruit and arm, return 0 on Four-room, the first evaluation on the bike, taken before
learning starts), and each method's worst task. The bike has three levels: 1 (route), 2 (route + speed limits) and
4.1 (route + balance); the bike environment has no level 3. Level 2 is in the tables only. Third table: A, B and the one network against the plain sum: the
gain (positive = better than the plain sum) and its standard error from the spread of the seeds (the runs of two
methods are separate runs, so the error is that of a difference of two means).
"""
import os
import sys

import matplotlib.pyplot as plt
import numpy as np

from make_figures import BLUE, MAGENTA, VIOLET, YELLOW   # also sets the shared figure style

HERE = os.path.dirname(os.path.abspath(__file__))
# method -> (label, colour, line width)
METHODS = {"dqn": ("one network (DQN)", BLUE, 2.6),
           "sum": ("heads, plain sum (HRA+1)", YELLOW, 1.9),
           "A": ("heads, A: confidence coefficients", MAGENTA, 1.9),
           "B": ("heads, B: learned gate", VIOLET, 1.9)}
MODE = "rmsprop" if "--aligned" in sys.argv else "adam" if "--adam" in sys.argv else "own"
# result folder suffix by mode: fruit and Four-room use RMSprop and batch 32 in their own code
GRID = {"own": "", "rmsprop": "", "adam": "_adam"}
ARMBIKE = {"own": "", "rmsprop": "_aligned", "adam": "_adam32"}
FILE = {"own": "summary", "rmsprop": "summary_aligned", "adam": "summary_adam"}[MODE]
DETAILS = {"own": "", "rmsprop": ", RMSprop, batch size 32", "adam": ", Adam, batch size 32"}[MODE]
HC = {"dqn": "single", "sum": "joints", "A": "joints_A", "B": "joints_B"}
BIKE = {"dqn": "single", "sum": "abs", "A": "abs_A_orig", "B": "abs_B"}


def fruit(k, n):
    return dict(title=f"Fruit, {k} locations, {n} fruits", ylabel="steps to eat all fruit", better="fewer",
                floor=300.0, seeds=[1, 2, 3, 4, 5], x="train_steps", y="steps", last=10, smooth=5, ylim=(0, 315),
                path=lambda m, s, mode: f"grid_short_control_g0.85{GRID[mode]}/opt{k}_fruit{n}/{m}_seed{s}/steps.csv")


def arm(spots, on):
    return dict(title=f"Arm, {spots} spots, {on} targets", ylabel="steps to collect all targets", better="fewer",
                floor=200.0, seeds=[1, 2, 3, 4, 5], x="step", y="steps", last=10, smooth=3, ylim=(0, 210),
                path=lambda m, s, mode: f"reacher_short_g0.85{ARMBIKE[mode]}/spots{spots}/control/{m}_seed{s}/eval.csv")


def bike(level, what, folder, ylim=None, figure=True):
    return dict(figure=figure, title=f"Bike, level {level} ({what})", ylabel="return", better="more", floor=None,
                note="first evaluation not shown" if ylim else None,
                seeds=[0, 1, 2, 3, 4], x="global_step", y="greedy_return", last=3, smooth=1, ylim=ylim,
                path=lambda m, s, mode: f"{folder}{ARMBIKE[mode]}/{BIKE[m]}_seed{s}/eval.csv")


def mo(task, title, ylabel, floor, ylim=None, note=None):
    """Minecart and LunarLander (reward_heads.py, one head per reward): run with Adam and batch 32 only."""
    return dict(figure=MODE == "adam", title=title, ylabel=ylabel, better="more", floor=floor, seeds=[1, 2, 3, 4, 5],
                x="step", y="return", last=10, smooth=3, ylim=ylim, note=note,
                path=lambda m, s, mode: f"{task}_short{'' if mode == 'adam' else '_not_run'}/{m}_seed{s}/eval.csv")


TASKS = [
    fruit(10, 5), fruit(20, 10), arm(4, 2), arm(10, 5),
    dict(title="Four-room (MO-Gymnasium)", ylabel="return (best 15)", better="more", floor=0.0, seeds=[1, 2, 3, 4, 5],
         x="step", y="return", last=10, smooth=5, ylim=(0, 15.5),
         path=lambda m, s, mode: f"fourroom_short_g0.85{GRID[mode]}/control/{m}_seed{s}/eval.csv"),
    bike(1, "route", "bike_short_g0.85", (3000, 5050)),
    bike("4.1", "route + balance", "bike_short_L4.1_g0.85", (3000, 5050)),
    bike(2, "route + speed limits", "bike_short_L2_g0.85", figure=False),      # tables only
    # HalfCheetah (6 joint heads, rescaled reward) was run with Adam and batch 32 only
    dict(figure=MODE == "adam", title="HalfCheetah, 6 joint heads", ylabel="forward speed", better="more", floor=0.0,
         seeds=[0, 1, 2, 3, 4], x="global_step", y="mean_forward_speed", last=3, smooth=1, ylim=None,
         path=lambda m, s, mode: f"halfcheetah_short_g0.85{ARMBIKE[mode]}/{HC.get(m)}_seed{s}/eval.csv"),
    # floor: random play on the evaluation episodes (LunarLander), standing still until the time limit (Minecart)
    mo("lunarlander", "LunarLander, 4 reward heads", "return (200 = solved)", -178.0, (-350, 250)),
    mo("minecart", "Minecart, 3 reward heads", "return", -20.0, (-23, 1.5),
       "all four methods stand still until the time limit"),
]


DIGITS = {"Four": 1, "Half": 2, "Mine": 2}      # decimals in the tables, by the first letters of the task title


def load(task, method, mode=MODE):
    """(seeds, evaluations, 2): the columns x and y of the task, read by name (the files of a task do not all have
    the same columns). None if a run is missing."""
    files = [os.path.join(HERE, "results", task["path"](method, s, mode)) for s in task["seeds"]]
    # model.pt is written when a run ends: a run that is still going is not read
    if not all(os.path.exists(os.path.join(os.path.dirname(f), "model.pt")) for f in files):
        return None
    runs = []
    for f in files:
        with open(f) as fh:
            names = fh.readline().strip().split(",")
        runs.append(np.loadtxt(f, delimiter=",", skiprows=1, usecols=[names.index(task["x"]), names.index(task["y"])]))
    n = min(len(r) for r in runs)
    return np.stack([r[:n] for r in runs])


def main():
    data = {(i, m): load(t, m) for i, t in enumerate(TASKS) for m in METHODS}
    shown = [i for i, t in enumerate(TASKS) if t.get("figure", True)]
    cols = max(4, (len(shown) + 1) // 2)
    fig, axes = plt.subplots(2, cols, figsize=(4.875 * cols, 7.6), gridspec_kw={"wspace": 0.26, "hspace": 0.42})
    for ax in axes.flat[len(shown):]:
        ax.axis("off")
    for ax, i in zip(axes.flat, shown):
        task = TASKS[i]
        kernel = np.ones(task["smooth"]) / task["smooth"]
        for m, (label, colour, width) in METHODS.items():
            d = data[(i, m)]
            if d is None:
                continue
            ax.plot(d[:, task["smooth"] - 1:, 0].mean(0) / 1000,
                    np.convolve(d[:, :, 1].mean(0), kernel, mode="valid"),
                    color=colour, lw=width, zorder=4 if m == "dqn" else 3, label=label)
        ax.set_title(f"{task['title']}\n{task['better']} is better", loc="left")
        if task.get("note"):
            ax.text(0.98, 0.04, task["note"], transform=ax.transAxes, ha="right", fontsize=8, color="#666666",
                    bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
        ax.set_ylabel(task["ylabel"])
        ax.set_xlabel("training steps (thousands)")
        if task["ylim"]:
            ax.set_ylim(*task["ylim"])
    handles, labels = axes.flat[0].get_legend_handles_labels()
    if len(shown) < axes.size:      # a free cell: the legend goes there
        axes.flat[len(shown)].legend(handles, labels, loc="center left", fontsize=10.5, handlelength=3.0, labelspacing=1.1)
    else:
        fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=10, handlelength=3.0, bbox_to_anchor=(0.5, -0.03))
    fig.suptitle("One setting for every task: own play, discount 0.85, learning rate 0.0005"
                 + DETAILS + "\n"
                 f"(short scale, mean of {len(TASKS[0]['seeds'])} seeds)", x=0.125, y=1.0, ha="left", fontsize=12, fontweight="bold")
    out = os.path.join(HERE, "figures", "one_setting")
    os.makedirs(out, exist_ok=True)
    fig.savefig(os.path.join(out, FILE + ".png"))
    print("wrote", os.path.join(out, FILE + ".png"))

    def end(i, m):
        d = data[(i, m)]
        return None if d is None else d[:, -TASKS[i]["last"]:, 1].mean(1)

    def fmt(v, digits):
        return "-" if v is None else f"{v.mean():.{digits}f} ({', '.join(f'{s:.{digits}f}' for s in v)})"

    print("\n| Task | Measure | " + " | ".join(label for label, _, _ in METHODS.values()) + " |")
    print("|---|---|" + "---|" * len(METHODS))
    score = {}
    for i, task in enumerate(TASKS):
        ends = {m: end(i, m) for m in METHODS}
        if all(v is None for v in ends.values()):
            continue
        digits = DIGITS.get(task["title"][:4], 0)
        print(f"| {task['title']} | {task['ylabel']}, {task['better']} is better | "
              + " | ".join(fmt(ends[m], digits) for m in METHODS) + " |")
        have = {m: v.mean() for m, v in ends.items() if v is not None}
        if not have:
            continue
        floor = task["floor"]
        if floor is None:      # bike: the first evaluation, taken when learning starts
            floor = np.mean([data[(i, m)][:, 0, 1].mean() for m in have])
        best = min(have.values()) if task["better"] == "fewer" else max(have.values())
        if abs(best - floor) < 1e-3 * max(1.0, abs(floor)):      # no method learned: no score for this task
            continue
        for m, v in have.items():
            score[(i, m)] = (v - floor) / (best - floor)

    scored = [i for i in range(len(TASKS)) if any((i, m) in score for m in METHODS)]
    print("\n| Method | " + " | ".join(TASKS[i]["title"] for i in scored) + " | worst task |")
    print("|---|" + "---|" * (len(scored) + 1))
    for m, (label, _, _) in METHODS.items():
        row = [score.get((i, m)) for i in scored]
        got = [r for r in row if r is not None]
        print(f"| {label} | " + " | ".join("-" if r is None else f"{r:.2f}" for r in row)
              + f" | {min(got):.2f} |" if got else "")


    print("\n| Task | " + " | ".join(f"{METHODS[m][0]} against the plain sum" for m in ("dqn", "A", "B")) + " |")
    print("|---|---|---|---|")
    for i, task in enumerate(TASKS):
        base = end(i, "sum")
        if base is None:
            continue
        digits = DIGITS.get(task["title"][:4], 0)
        cells = []
        for m in ("dqn", "A", "B"):
            v = end(i, m)
            if v is None:
                cells.append("-")
                continue
            gain = (base.mean() - v.mean()) if task["better"] == "fewer" else (v.mean() - base.mean())
            err = np.sqrt(v.var(ddof=1) / len(v) + base.var(ddof=1) / len(base))
            cells.append(f"{gain:+.{digits}f} (error {err:.{digits}f})")
        print(f"| {task['title']} | " + " | ".join(cells) + " |")


    if MODE != "own":
        print("\n| Task | Method | Each task's own details | RMSprop, batch 32 | Adam, batch 32 |")
        print("|---|---|---|---|---|")
        for i, task in enumerate(TASKS):
            digits = DIGITS.get(task["title"][:4], 0)
            for m, (label, _, _) in METHODS.items():
                cells = []
                for mode in ("own", "rmsprop", "adam"):
                    d = load(task, m, mode)
                    cells.append(fmt(None if d is None else d[:, -task["last"]:, 1].mean(1), digits))
                print(f"| {task['title']} | {label} | " + " | ".join(cells) + " |")

def halfcheetah_long():
    """HalfCheetah at 1,000,000 steps with the one setting: forward speed of the greedy episodes."""
    seeds, folder = [0, 1, 2, 3, 4], os.path.join(HERE, "results", "halfcheetah_long_g0.85_adam32")
    fig, ax = plt.subplots(figsize=(7.2, 4.3))
    print("\n| HalfCheetah, 1,000,000 steps | Forward speed, last 3 evaluations | Seeds | Torque use | B: weight own joint | B: weight other joints |")
    print("|---|---|---|---|---|---|")
    drawn = False
    for m, (label, colour, width) in METHODS.items():
        files = [os.path.join(folder, f"{HC[m]}_seed{s}", "eval.csv") for s in seeds]
        if not all(os.path.exists(os.path.join(os.path.dirname(f), "model.pt")) for f in files):
            continue
        with open(files[0]) as fh:
            names = fh.readline().strip().split(",")
        d = np.stack([np.loadtxt(f, delimiter=",", skiprows=1) for f in files])
        x, y = d[0, :, 0] / 1000, d[:, :, names.index("mean_forward_speed")]
        ax.fill_between(x, y.min(0), y.max(0), color=colour, alpha=0.12, linewidth=0)
        ax.plot(x, y.mean(0), color=colour, lw=width, label=label, zorder=4 if m == "dqn" else 3)
        last = d[:, -3:, :].mean(1)
        gate = (f"{last[:, names.index('w_own')].mean():.2f} | {last[:, names.index('w_other')].mean():.2f}"
                if "w_own" in names else "- | -")
        speed = last[:, names.index("mean_forward_speed")]
        print(f"| {label} | {speed.mean():.2f} | {', '.join(f'{v:.2f}' for v in speed)} | "
              f"{last[:, names.index('torque_use')].mean():.2f} | {gate} |")
        drawn = True
    if not drawn:
        plt.close(fig)
        return
    ax.axhline(0, color="#888888", lw=0.8, zorder=1)
    ax.set_xlabel("training steps (thousands)")
    ax.set_ylabel("forward speed of the greedy episodes")
    ax.set_title("HalfCheetah, 6 joint heads, 1,000,000 steps: more is better\n"
                 "own play, discount 0.85, learning rate 0.0005, Adam, batch size 32\n"
                 f"(mean of {len(seeds)} seeds, band = range over the seeds)", loc="left")
    ax.legend(loc="upper left", fontsize=9)
    out = os.path.join(HERE, "figures", "one_setting", "halfcheetah_long.png")
    fig.savefig(out)
    plt.close(fig)
    print("wrote", out)


if __name__ == "__main__":
    main()
    if MODE == "adam":
        halfcheetah_long()
