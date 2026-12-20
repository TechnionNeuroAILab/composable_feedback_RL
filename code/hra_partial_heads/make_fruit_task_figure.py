"""A cartoon of the fruit-collection task (the paper's small board), for explaining the task.

    python make_fruit_task_figure.py          # env paper_repro; writes figures/fruit_task/fruit_task.png

The 10 spots that can hold a fruit, the 5 fruits and the start cell are read from the authors' environment (its
first episode). The route is a shortest route through the 5 fruits, drawn for illustration; it is not a recorded
run of an agent.
"""
import itertools
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Arc, Circle, Ellipse, FancyArrowPatch, FancyBboxPatch, Rectangle

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "code_reproduction", "hra"))
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
from environment.fruit_collection import FruitCollectionMini  # noqa: E402  (authors' environment, unmodified)

N = 10
INK, GREY = "#222222", "#9a9a9a"
GRASS, GRASS_LINE = "#eef6e2", "#c5d9ad"
APPLE, LEAF, STEM = "#e8443a", "#3f9b3a", "#7a4a21"
ROBOT, ROUTE = "#3d8be6", "#1f5fb8"


def episode():
    env = FruitCollectionMini(rendering=False, game_length=300, state_mode="mini")
    spots = [tuple(c) for c in env.possible_fruits]
    fruits = [c for c, there in zip(spots, env.mini_target) if there]
    return spots, fruits, (env.player_pos_x, env.player_pos_y)


def shortest_route(start, fruits):
    def length(order):
        stops = [start] + list(order)
        return sum(abs(a[0] - b[0]) + abs(a[1] - b[1]) for a, b in zip(stops[:-1], stops[1:]))
    best = min(itertools.permutations(fruits), key=length)
    return list(best), length(best)


def apple(ax, x, y, r=0.33, there=True):
    """A fruit, or (there=False) the dashed outline of a spot where a fruit can be."""
    if there:
        ax.add_patch(Circle((x, y + 0.04), r, facecolor=APPLE, edgecolor=INK, lw=1.6, zorder=5))
        ax.add_patch(Ellipse((x - 0.12, y - 0.08), 0.13, 0.2, angle=30, facecolor="white", edgecolor="none",
                             alpha=0.75, zorder=6))
        ax.plot([x, x + 0.06], [y - r + 0.06, y - r - 0.16], color=STEM, lw=2.2, zorder=6, solid_capstyle="round")
        ax.add_patch(Ellipse((x + 0.2, y - r - 0.07), 0.3, 0.15, angle=25, facecolor=LEAF, edgecolor=INK, lw=1.0,
                             zorder=6))
    else:
        ax.add_patch(Circle((x, y + 0.04), r, facecolor="white", edgecolor=GREY, lw=1.6, ls=(0, (2.5, 2)), zorder=4))
        ax.plot([x, x + 0.06], [y - r + 0.06, y - r - 0.16], color=GREY, lw=1.8, zorder=4, solid_capstyle="round")


def robot(ax, x, y, s=0.36):
    ax.plot([x, x], [y - s, y - s - 0.2], color=INK, lw=1.8, zorder=7)
    ax.add_patch(Circle((x, y - s - 0.24), 0.07, facecolor="#ffd23f", edgecolor=INK, lw=1.2, zorder=8))
    ax.add_patch(FancyBboxPatch((x - s, y - s), 2 * s, 2 * s, boxstyle="round,pad=0,rounding_size=0.13",
                                facecolor=ROBOT, edgecolor=INK, lw=1.8, zorder=7))
    for dx in (-0.15, 0.15):
        ax.add_patch(Circle((x + dx, y - 0.08), 0.1, facecolor="white", edgecolor=INK, lw=1.0, zorder=8))
        ax.add_patch(Circle((x + dx + 0.02, y - 0.06), 0.04, facecolor=INK, edgecolor="none", zorder=9))
    ax.add_patch(Arc((x, y + 0.1), 0.34, 0.24, theta1=20, theta2=160, color=INK, lw=1.6, zorder=9))


def leg(ax, a, b, taken):
    """One part of the route, along the row and the column; the corner avoids the other spots where it can."""
    corners = [(b[0], a[1]), (a[0], b[1])]

    def crossed(corner):
        cells = set()
        for p, q in ((a, corner), (corner, b)):
            for x in range(min(p[0], q[0]), max(p[0], q[0]) + 1):
                for y in range(min(p[1], q[1]), max(p[1], q[1]) + 1):
                    cells.add((x, y))
        return len((cells - {a, b}) & taken)
    corner = min(corners, key=crossed)
    style = dict(color=ROUTE, lw=2.6, ls=(0, (3, 2)), zorder=3)
    if corner not in (a, b):
        ax.plot([a[0], corner[0]], [a[1], corner[1]], solid_capstyle="round", **style)
    tail = corner if corner != b else a
    ax.add_patch(FancyArrowPatch(tail, b, arrowstyle="-|>", mutation_scale=16, color=ROUTE, lw=2.6,
                                 ls=(0, (3, 2)), shrinkA=0, shrinkB=13, zorder=3))


def main():
    spots, fruits, start = episode()
    order, steps = shortest_route(start, fruits)
    with plt.xkcd(scale=0.6, length=120, randomness=2):
        plt.rcParams["font.family"] = ["Comic Neue", "DejaVu Sans"]
        fig, ax = plt.subplots(figsize=(13, 7.4))
        ax.set_xlim(-0.8, 20.6)
        ax.set_ylim(10.0, -2.2)                    # row 0 at the top, as the environment draws it
        ax.set_aspect("equal")
        ax.axis("off")

        ax.add_patch(Rectangle((-0.5, -0.5), N, N, facecolor=GRASS, edgecolor="none", zorder=0))
        for k in range(1, N):
            ax.plot([k - 0.5, k - 0.5], [-0.5, N - 0.5], color=GRASS_LINE, lw=1.0, zorder=1)
            ax.plot([-0.5, N - 0.5], [k - 0.5, k - 0.5], color=GRASS_LINE, lw=1.0, zorder=1)
        ax.add_patch(Rectangle((-0.5, -0.5), N, N, fill=False, edgecolor=INK, lw=2.4, zorder=2))

        taken = set(spots) | {start}
        at = start
        for c in order:
            leg(ax, at, c, taken)
            at = c
        for c in spots:
            apple(ax, c[0], c[1], there=c in fruits)
        robot(ax, *start)

        ax.text(-0.5, -1.55, "The fruit game", fontsize=26, fontweight="bold", color=INK, va="center")
        ax.text(6.3, -1.45, "eat all 5 fruits in as few steps as you can!", fontsize=16, color=INK, va="center")

        x_icon, x_text = 11.3, 12.3
        rows = [(0.9, "the agent", "moves one square at a time:\nup, down, left or right"),
                (3.3, "a fruit", "5 in every game\n+1 point for each one eaten"),
                (5.7, "an empty spot", "a fruit can grow only on these 10 spots;\nevery game, 5 of them are picked by chance"),
                (8.1, "a good route", f"{steps} steps here; the game ends when\nall 5 fruits are eaten (or after 300 steps)")]
        robot(ax, x_icon, rows[0][0] + 0.25)
        apple(ax, x_icon, rows[1][0] + 0.25)
        apple(ax, x_icon, rows[2][0] + 0.25, there=False)
        ax.add_patch(FancyArrowPatch((x_icon - 0.55, rows[3][0] + 0.25), (x_icon + 0.6, rows[3][0] + 0.25),
                                     arrowstyle="-|>", mutation_scale=16, color=ROUTE, lw=2.6, ls=(0, (3, 2))))
        for y, name, text in rows:
            ax.text(x_text, y - 0.12, name, fontsize=16, fontweight="bold", color=INK, va="center")
            ax.text(x_text, y + 0.75, text, fontsize=13, color=INK, va="center", linespacing=1.35)

        out = os.path.join(HERE, "figures", "fruit_task")
        os.makedirs(out, exist_ok=True)
        fig.savefig(os.path.join(out, "fruit_task.png"), dpi=150, bbox_inches="tight", facecolor="white")
    print("wrote", os.path.join(out, "fruit_task.png"), "| start", start, "| fruits", fruits, "| steps", steps)


if __name__ == "__main__":
    main()
