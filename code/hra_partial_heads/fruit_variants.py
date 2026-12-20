"""The paper's mini fruit task with a chosen number of possible fruit locations and of fruits per episode.

The board, the moves, the rewards and the start rule are the authors' (FruitCollectionMini, imported unmodified).
Only two numbers change:
  n_options  how many board cells can hold a fruit (the paper: 10). One head per option.
  n_fruits   how many of them hold a fruit in an episode, drawn at random (the paper: 5).

The option sets are nested: the first 10 are the paper's, in the paper's order; cells 11 to 20 were drawn once from
the remaining 90 cells with numpy RandomState(0) and are fixed here. So 5 options is a subset of the paper's 10, and
20 options is a superset. With n_options = 10 and n_fruits = 5 this is the paper's task (test_fruit_variants.py).
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "code_reproduction", "hra"))
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

from environment.fruit_collection import FruitCollectionMini  # noqa: E402  (authors' environment, unmodified)

PAPER_OPTIONS = [[0, 0], [0, 9], [1, 2], [3, 6], [4, 4], [5, 7], [6, 2], [7, 7], [8, 8], [9, 0]]
EXTRA_OPTIONS = [[0, 3], [1, 6], [5, 9], [4, 6], [7, 3], [3, 3], [5, 0], [4, 8], [8, 6], [9, 9]]
ALL_OPTIONS = PAPER_OPTIONS + EXTRA_OPTIONS


def options(n_options):
    assert 1 <= n_options <= len(ALL_OPTIONS), f"n_options must be 1..{len(ALL_OPTIONS)}"
    return [list(p) for p in ALL_OPTIONS[:n_options]]


class FruitCollectionMiniK(FruitCollectionMini):
    def __init__(self, n_options=10, n_fruits=5, **kwargs):
        assert 1 <= n_fruits <= n_options
        self._n_options, self._n_fruits = n_options, n_fruits
        super().__init__(**kwargs)

    def init_with_mode(self):
        super().init_with_mode()
        self.possible_fruits = options(self._n_options)
        self.nb_fruits = self._n_fruits
