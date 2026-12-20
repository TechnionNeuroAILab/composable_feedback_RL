"""Checks of the Four-room heads. Run (env mo_tasks): python test_fourroom.py   or   pytest test_fourroom.py"""
import numpy as np
import torch

import fourroom as fr
from agent import Agent


def test_head_rewards_sum_to_the_task_reward_and_go_to_the_right_head():
    """At every step of random play the 13 head rewards sum to the sum of the environment's reward vector; an item's
    +1 goes to the head of that item; the goal gives +3 to the goal head and ends the episode."""
    env, rng = fr.FourRoomHeads(), np.random.RandomState(0)
    ids = env.env.shape_ids
    seen_items, seen_goal = set(), 0
    for _ in range(300):
        state, steps, term = env.reset(), 0, False
        assert state[fr.N_POS:].sum() == fr.N_HEADS and state[:fr.N_POS].argmax() == 12 * fr.SIZE     # start (12, 0)
        while not term and steps < fr.MAX_STEPS:
            before = state
            state, head_reward, reward, term = env.step(rng.randint(4))
            steps += 1
            assert abs(head_reward.sum() - reward) < 1e-6
            cell = (int(env.obs[0]), int(env.obs[1]))
            assert state[:fr.N_POS].argmax() == cell[0] * fr.SIZE + cell[1] and state[:fr.N_POS].sum() == 1
            for k in np.flatnonzero(head_reward[:fr.N_ITEMS]):
                assert ids[cell] == k and head_reward[k] == 1 and before[fr.N_POS + k] == 1 and state[fr.N_POS + k] == 0
                seen_items.add(int(k))
            if term:
                assert cell == env.env.goal and head_reward[-1] == 3 and head_reward[:fr.N_ITEMS].sum() == 0
                seen_goal += 1
            else:
                assert head_reward[-1] == 0
            assert state[-1] == 1                                   # the goal head's bit never changes
    assert len(seen_items) >= 6 and seen_goal >= 1                  # random play reaches items and the goal


def test_fruit_style_starts():
    """K random items are there, the others start as collected and never pay; the start cell is free; the rewards
    still sum to the environment's; the evaluation list is the same whenever it is drawn."""
    env, rng = fr.FourRoomHeads(), np.random.RandomState(0)
    assert len(env.free_cells) == 169 - len(env.env.occupied) - 12 - 1
    cells, subsets = set(), set()
    for _ in range(200):
        cell, there = env.draw_start(rng, 6, True)
        cells.add(cell)
        subsets.add(frozenset(there))
        assert len(there) == 6 and cell in env.free_cells
        state = env.reset((cell, there))
        bits = state[fr.N_POS:fr.N_POS + fr.N_ITEMS]
        assert bits.sum() == 6 and set(np.flatnonzero(bits)) == there
        assert state[:fr.N_POS].argmax() == cell[0] * fr.SIZE + cell[1]
        term, steps, got = False, 0, 0.0
        while not term and steps < fr.MAX_STEPS:
            state, head_reward, reward, term = env.step(rng.randint(4))
            steps += 1
            assert abs(head_reward.sum() - reward) < 1e-6
            assert all(k in there for k in np.flatnonzero(head_reward[:fr.N_ITEMS]))     # an absent item never pays
            got += head_reward[:fr.N_ITEMS].sum()
        assert got == 6 - state[fr.N_POS:fr.N_POS + fr.N_ITEMS].sum()
    assert len(cells) > 60 and len(subsets) > 150
    fixed = env.draw_start(np.random.RandomState(0), 6, False)
    assert fixed[0] == env.env.initial[0]
    a = [env.draw_start(np.random.RandomState(1234), 6, True) for _ in range(3)]
    b = [fr.FourRoomHeads().draw_start(np.random.RandomState(1234), 6, True) for _ in range(3)]
    assert a == b
    state = env.reset()                                              # the environment's own start is untouched
    assert state[fr.N_POS:].sum() == fr.N_HEADS and state[:fr.N_POS].argmax() == 12 * fr.SIZE


def test_collect_only():
    """The goal pays nothing and its bit is 0; the task reward is the items alone; the episode ends when nothing is
    left or at the goal cell; everything else is as in the fruit-style version."""
    env, rng = fr.FourRoomHeads(collect_only=True), np.random.RandomState(0)
    ended_all = ended_goal = 0
    for _ in range(600):
        cell, there = env.draw_start(rng, 2, True)
        state = env.reset((cell, there))
        assert state[-1] == 0 and state[fr.N_POS:].sum() == 2
        term, steps, got = False, 0, 0.0
        while not term and steps < fr.MAX_STEPS:
            state, head_reward, reward, term = env.step(rng.randint(4))
            steps += 1
            assert head_reward[-1] == 0 and state[-1] == 0 and abs(head_reward[:fr.N_ITEMS].sum() - reward) < 1e-6
            got += reward
        left = state[fr.N_POS:fr.N_POS + fr.N_ITEMS].sum()
        assert got == 2 - left
        if term:
            assert env.at_goal or left == 0
            ended_all += int(left == 0)
            ended_goal += int(env.at_goal)
    assert ended_all >= 3 and ended_goal >= 3


def test_an_item_head_sees_the_position_and_its_own_bit_only():
    agent = Agent(weights="sum", n_heads=fr.N_HEADS, n_hidden=25, n_pos=fr.N_POS, seed=1)
    g = torch.Generator().manual_seed(0)
    pos = torch.randint(0, fr.N_POS, (8,), generator=g)
    bits = (torch.rand(8, fr.N_HEADS, generator=g) < 0.5).float()
    q = agent.heads(pos, bits)
    assert q.shape == (8, fr.N_HEADS, 4)
    for k in range(fr.N_HEADS):
        other = bits.clone()
        other[:, [j for j in range(fr.N_HEADS) if j != k]] = 1 - other[:, [j for j in range(fr.N_HEADS) if j != k]]
        assert torch.allclose(agent.heads(pos, other)[:, k], q[:, k], atol=1e-6)
        own = bits.clone()
        own[:, k] = 1 - own[:, k]
        assert not torch.allclose(agent.heads(pos, own)[:, k], q[:, k], atol=1e-6)


def test_acting_from_the_state_vector_matches_the_network():
    env = fr.FourRoomHeads()
    for arm in ("sum", "oracle", "A", "B"):
        agent = Agent(weights=arm, n_heads=fr.N_HEADS, n_hidden=25, n_pos=fr.N_POS, seed=2)
        state = env.reset()
        for a in (1, 1, 2, 2, 1):
            state, _, _, _ = env.step(a)
        q, w = agent.q_and_weights(state)
        pos = torch.tensor([int(state[:fr.N_POS].argmax())])
        bits = torch.tensor(state[fr.N_POS:])[None]
        q_net = agent.heads(pos, bits)
        assert np.allclose(q, q_net[0].detach().numpy(), atol=1e-5)
        assert np.allclose(w, agent.head_weights(q_net, pos, bits)[0].detach().numpy(), atol=1e-5)


def test_single_network_is_a_dqn_on_the_task_reward():
    """The dqn arm: one output set, sees every bit, and its target is r_total + gamma * max_a' Q(s', a')."""
    args = type("A", (), dict(arm="dqn", hidden_per_head=25, gamma=0.9, lr=1e-3, gate_lr=1e-2, gate_bias=4.0,
                              minibatch=32, update_freq=100, seed=3, rule="control"))
    agent = fr.make_agent(args)
    assert agent.single and agent.n_heads == 1 and agent.heads.w1_fruit.shape == (fr.N_HEADS, 25 * fr.N_HEADS)
    g = torch.Generator().manual_seed(0)
    pos = torch.randint(0, fr.N_POS, (8,), generator=g)
    bits = (torch.rand(8, fr.N_HEADS, generator=g) < 0.5).float()
    q = agent.heads(pos, bits)
    assert q.shape == (8, 1, 4)
    for k in range(fr.N_ITEMS):
        other = bits.clone()
        other[:, k] = 1 - other[:, k]
        assert not torch.allclose(agent.heads(pos, other), q, atol=1e-6)
    v2, _ = agent.next_values(q, pos, bits)
    assert torch.allclose(v2[:, 0], q[:, 0].max(-1).values)
    state = np.zeros(fr.N_POS + fr.N_HEADS, dtype=np.float32)
    state[int(pos[0])], state[fr.N_POS:] = 1.0, bits[0].numpy()
    q_np, w_np = agent.q_and_weights(state)
    assert np.allclose(q_np, q[0].detach().numpy(), atol=1e-5) and w_np.shape == (1,)


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("passed", name)
