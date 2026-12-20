"""Checks of the fruit-task variants. Run: pytest test_fruit_variants.py"""
import numpy as np

from fruit_variants import ALL_OPTIONS, FruitCollectionMini, FruitCollectionMiniK


def rollout(env, n_steps=600, seed=0):
    rng = np.random.RandomState(seed)
    out = []
    env.reset()
    out.append(env.get_state().copy())
    for _ in range(n_steps):
        state, reward, over, info = env.step(int(rng.randint(4)))
        out.append(np.concatenate([state, [reward, float(over)], info["head_reward"]]))
        if over:
            env.reset()
            out.append(env.get_state().copy())
    return out


def test_options_are_distinct_cells():
    assert len({tuple(p) for p in ALL_OPTIONS}) == len(ALL_OPTIONS) == 20
    assert all(0 <= a <= 9 and 0 <= b <= 9 for a, b in ALL_OPTIONS)


def test_default_is_the_papers_task():
    """10 options and 5 fruits: every state, reward and head reward equals the authors' environment."""
    a = rollout(FruitCollectionMini(rendering=False, game_length=300, state_mode="mini"))
    b = rollout(FruitCollectionMiniK(10, 5, rendering=False, game_length=300, state_mode="mini"))
    assert len(a) == len(b) and all(np.array_equal(x, y) for x, y in zip(a, b))


def test_counts_and_rewards():
    for n_options, n_fruits in [(5, 3), (10, 8), (20, 5), (20, 10)]:
        env = FruitCollectionMiniK(n_options, n_fruits, rendering=False, game_length=300, state_mode="mini")
        rng = np.random.RandomState(1)
        for _ in range(5):
            env.reset()
            state = env.get_state()
            assert state.shape == (100 + n_options,)
            assert state[:100].sum() == 1 and state[100:].sum() == n_fruits
            over, eaten = False, 0.0
            while not over:
                before = state[100:].copy()
                state, reward, over, info = env.step(int(rng.randint(4)))
                # the head that is rewarded is the head whose fruit bit just went off, and the rewards sum to the reward
                assert np.array_equal(info["head_reward"], before - state[100:])
                assert reward == np.sum(info["head_reward"])
                eaten += reward
            assert eaten == n_fruits - state[100:].sum()
