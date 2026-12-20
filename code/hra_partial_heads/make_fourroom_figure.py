"""Learning curves of the Four-room arms (run_fourroom.sh).

    python make_fourroom_figure.py --scale short     # writes figures/fourroom_<scale>/return.png and prints the table
    python make_fourroom_figure.py --scale short --variant fs     # fruit-style version: return_fs.png, best return 9
    python make_fourroom_figure.py --scale short --variant co     # collect-only control: return_co.png, best return 6

One panel per learning setting (paper's rule = random play; own play = the agent's own play, which the README
calls the bike's rule; the two lower
gammas ran with learning rate 0.0005, the others with 0.001), one line per arm: return of the greedy episode (best
possible 15), mean over the seeds, running mean over 10 evaluations. The band is the range over the seeds.
"""
import argparse
import os

import matplotlib.pyplot as plt
import numpy as np

from make_figures import BLUE, INK2, MAGENTA, VIOLET, YELLOW   # also sets the shared figure style

HERE = os.path.dirname(os.path.abspath(__file__))
# panel -> (title, result folder suffix, rule)
PANELS = [("Paper's rule, gamma 0.99", "", "random"),
          ("Own play, gamma 0.99", "", "control"),
          ("Own play, gamma 0.95", "_g0.95", "control"),
          ("Own play, gamma 0.85", "_g0.85", "control")]
# arm -> (label, colour, line style)
ARMS = {"dqn": ("one network (DQN)", BLUE, ":"),
        "sum": ("heads, plain sum (HRA+1)", YELLOW, "--"),
        "oracle": ("heads, hand-coded weight", INK2, "--"),
        "A": ("heads, A: confidence coefficients", MAGENTA, "-"),
        "B": ("heads, B: learned gate", VIOLET, "-")}
# fruit-style version (6 random items, random start cell): result folders fourroom_<scale>_fs...
PANELS_FS = [("Paper's rule, gamma 0.99", "_fs", "random"),
             ("Own play, gamma 0.95", "_fs_g0.95", "control"),
             ("Own play, gamma 0.85", "_fs_g0.85", "control")]
# collect-only control (fruit-style, no goal reward): result folders fourroom_<scale>_co...
PANELS_CO = [(t, tag.replace("_fs", "_co"), rule) for t, tag, rule in PANELS_FS]
SMOOTH = 10


def load(scale, tag, rule, arm):
    folder = os.path.join(HERE, "results", f"fourroom_{scale}{tag}", rule)
    runs = [np.loadtxt(os.path.join(folder, f"{arm}_seed{s}", "eval.csv"), delimiter=",", skiprows=1)
            for s in range(1, 10) if os.path.exists(os.path.join(folder, f"{arm}_seed{s}", "eval.csv"))]
    return np.array(runs) if runs else None      # (seeds, evaluations, columns of eval.csv)


def smooth(y):
    return np.array([np.convolve(row, np.ones(SMOOTH) / SMOOTH, mode="valid") for row in y])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", default="short")
    ap.add_argument("--variant", choices=("original", "fs", "co"), default="original")
    args = ap.parse_args()
    fs, co = args.variant != "original", args.variant == "co"
    panels, BEST, n_items = (PANELS_CO, 6, 6) if co else (PANELS_FS, 9, 6) if fs else (PANELS, 15, 12)
    fig, axes = plt.subplots(1, len(panels), figsize=(3.75 * len(panels), 3.9), sharey=True,
                             gridspec_kw={"wspace": 0.07})
    print(f"| Learning | Arm | Return (best {BEST}) | Seeds | Items (of {n_items}) | Goal reached | Steps |"
          + (" All collected |" if co else ""))
    print("|---|---|---|---|---|---|---|" + ("---|" if co else ""))
    for ax, (title, tag, rule) in zip(axes, panels):
        for arm, (label, colour, style) in ARMS.items():
            d = load(args.scale, tag, rule, arm)
            if d is None:
                continue
            x, y = d[0, SMOOTH - 1:, 0] / 1000, smooth(d[:, :, 1])
            ax.fill_between(x, y.min(0), y.max(0), color=colour, alpha=0.12, linewidth=0)
            ax.plot(x, y.mean(0), color=colour, lw=2, ls=style)
            last = d[:, -SMOOTH:, :].mean(1)
            print(f"| {title} | {label} | {last[:, 1].mean():.2f} | {', '.join(f'{v:.2f}' for v in last[:, 1])} | "
                  f"{last[:, 2].mean():.2f} | {last[:, 3].mean():.2f} | {last[:, 4].mean():.0f} |"
                  + (f" {last[:, 8].mean():.2f} |" if co else ""))
        ax.axhline(BEST, color=INK2, lw=0.6)
        ax.set_ylim(0, BEST + 0.8)
        ax.set_title(title, loc="left")
        ax.set_xlabel("training steps (thousands)")
    axes[0].set_ylabel(f"return of the greedy episode (best {BEST})")
    handles = [plt.Line2D([], [], color=c, lw=2, ls=s, label=l) for l, c, s in ARMS.values()]
    fig.legend(handles=handles, loc="lower center", ncol=5 if not fs else 3, fontsize=9,
               bbox_to_anchor=(0.5, -0.12 if not fs else -0.17))
    name = "Four-room, fruit-style (6 random items, random start)" if fs else "Four-room"
    name += ", collect-only (no goal reward)" if co else ""
    fig.suptitle(f"{name}: heads against one network\n({args.scale} scale, 3 seeds, running mean over {SMOOTH} "
                 "evaluations)", x=0.125, y=1.08, ha="left", fontsize=11, fontweight="bold")
    out = os.path.join(HERE, "figures", f"fourroom_{args.scale}")
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, "return_co.png" if co else "return_fs.png" if fs else "return.png")
    fig.savefig(path)
    print("wrote", path)


if __name__ == "__main__":
    main()
