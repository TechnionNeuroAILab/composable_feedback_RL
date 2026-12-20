"""Checks of the partial-observation heads and the weight functions. Run: pytest test_agent.py"""
import copy

import numpy as np
import torch

from agent import N_POS, Agent, PartialHeads, confidence_weights

K, A = 10, 4


def random_batch(n=16, seed=0):
    g = torch.Generator().manual_seed(seed)
    pos = torch.randint(0, N_POS, (n,), generator=g)
    fruit = (torch.rand(n, K, generator=g) < 0.5).float()
    action = torch.randint(0, A, (n,), generator=g)
    reward = (torch.rand(n, K, generator=g) < 0.1).float()
    pos2 = torch.randint(0, N_POS, (n,), generator=g)
    fruit2 = (torch.rand(n, K, generator=g) < 0.5).float()
    term = (torch.rand(n, generator=g) < 0.1).float()
    return pos, fruit, action, reward, pos2, fruit2, term


def env_state(pos, fruit):
    s = np.zeros(N_POS + K, dtype=np.int8)
    s[pos] = 1
    s[N_POS:] = fruit
    return s


def test_head_sees_only_its_own_fruit_bit():
    heads = PartialHeads(K, 25, A, torch.Generator().manual_seed(0))
    pos = torch.tensor([7, 7])
    fruit = torch.zeros(2, K)
    fruit[1, 3] = 1.0  # the two states differ only in fruit bit 3
    q = heads(pos, fruit)
    others = [k for k in range(K) if k != 3]
    assert torch.equal(q[0, others], q[1, others])
    assert not torch.equal(q[0, 3], q[1, 3])


def test_forward_equals_explicit_one_hot_network():
    heads = PartialHeads(K, 25, A, torch.Generator().manual_seed(1))
    pos, fruit = torch.tensor([42]), torch.zeros(1, K)
    fruit[0, 5] = 1.0
    q = heads(pos, fruit)[0]
    for k in (0, 5):
        x = torch.zeros(N_POS + 1)
        x[42], x[N_POS] = 1.0, fruit[0, k]
        w1 = torch.cat([heads.w1_pos[k], heads.w1_fruit[k].unsqueeze(0)])  # (101, 25)
        expect = torch.relu(x @ w1 + heads.b1[k]) @ heads.w2[k] + heads.b2[k]
        assert torch.allclose(q[k], expect, atol=1e-6)


def test_initialisation_is_he_uniform_with_zero_bias():
    heads = PartialHeads(K, 25, A, torch.Generator().manual_seed(2))
    assert heads.w1_pos.abs().max() <= np.sqrt(6 / 101) and heads.w1_pos.abs().max() > 0.9 * np.sqrt(6 / 101)
    assert heads.w2.abs().max() <= np.sqrt(6 / 25)
    assert heads.b1.abs().sum() == 0 and heads.b2.abs().sum() == 0


def test_numpy_acting_matches_torch_forward():
    for weights in ("sum", "oracle", "A", "B"):
        agent = Agent(weights=weights, seed=3)
        if weights == "B":
            with torch.no_grad():
                agent.gate.u_fruit.normal_()
                agent.gate.u_pos.normal_()
        fruit = np.array([1, 0, 0, 1, 0, 1, 0, 0, 1, 1])
        q_np, w_np = agent.q_and_weights(env_state(33, fruit))
        pos_t, fruit_t = torch.tensor([33]), torch.tensor(fruit[None], dtype=torch.float32)
        q_t = agent.heads(pos_t, fruit_t)
        w_t = agent.head_weights(q_t, pos_t, fruit_t)
        assert np.allclose(q_np, q_t[0].detach().numpy(), atol=1e-5)
        assert np.allclose(w_np, w_t[0].detach().numpy(), atol=1e-5)


def test_option_a_with_k_min_one_is_the_plain_sum():
    q = torch.randn(5, K, A)
    assert torch.equal(confidence_weights(q, 1.0), torch.ones(5, K))
    w = confidence_weights(q, 0.0)
    assert w.max(1).values.eq(1).all() and (w >= 0).all()


def test_sum_arm_and_identity_settings_learn_identically():
    """A with k_min = 1 and gate_learning must be the same computation as the plain sum."""
    batch = random_batch()
    plain = Agent(weights="sum", seed=4)
    same = Agent(weights="A", gate_learning=True, k_min=1.0, seed=4)
    for _ in range(5):
        plain.learn(batch)
        same.learn(batch)
    for p, q in zip(plain.heads.parameters(), same.heads.parameters()):
        assert torch.equal(p, q)


def test_gate_step_does_not_move_heads_and_head_step_does_not_move_gate():
    batch = random_batch()
    with_gate = Agent(weights="B", seed=5)
    without = Agent(weights="sum", seed=5)
    gate_before = copy.deepcopy(with_gate.gate.state_dict())
    for _ in range(5):
        with_gate.learn(batch)
        without.learn(batch)
    # B without gate_learning: the heads train exactly as in the plain sum
    for p, q in zip(with_gate.heads.parameters(), without.heads.parameters()):
        assert torch.equal(p, q)
    # and the gate did move
    assert not torch.equal(gate_before["c"], with_gate.gate.c)


def test_oracle_learning_is_hra_plus_two():
    """A head whose fruit is absent is not updated, and eating a fruit ends that head's bootstrap."""
    agent = Agent(weights="oracle", gate_learning=True, seed=6)
    pos, fruit, action, reward, pos2, fruit2, term = random_batch()
    fruit[:, 2] = 0.0  # fruit 2 is absent in every state of the batch
    before = copy.deepcopy(agent.heads.state_dict())
    agent.learn((pos, fruit, action, reward, pos2, fruit2, term))
    after = agent.heads.state_dict()
    for name in ("w1_pos", "w1_fruit", "b1", "w2", "b2"):
        assert torch.equal(before[name][2], after[name][2]), name      # head 2 untouched
        assert not torch.equal(before[name][0], after[name][0]) or name == "w1_fruit"
    # bootstrap: fruit 0 present in s, gone in s'  ->  target is the reward alone
    agent = Agent(weights="oracle", gate_learning=True, seed=6)
    q2 = agent.target_heads(pos2, fruit2)
    w2 = agent.head_weights(q2, pos2, fruit2, target=True)
    assert torch.equal(w2, fruit2)


def test_control_rule():
    """Bike rule on the fruit task: every head takes its value at the action the agent takes. With all weights 1
    the head values sum to the max of the summed Q (the DQN target); the hand-coded weight picks the action from
    the heads whose fruit is on the board; the random rule is the mean over actions."""
    pos, fruit, action, reward, pos2, fruit2, term = random_batch(seed=3)
    plain = Agent(weights="sum", rule="control", seed=4)
    q2 = plain.target_heads(pos2, fruit2)
    v2, w2 = plain.next_values(q2, pos2, fruit2)
    assert torch.allclose(v2.sum(1), q2.sum(1).max(-1).values, atol=1e-6) and (w2 == 1).all()
    oracle = Agent(weights="oracle", rule="control", seed=4)
    v2o, w2o = oracle.next_values(q2, pos2, fruit2)
    a_star = (fruit2.unsqueeze(-1) * q2).sum(1).argmax(-1)
    assert torch.equal(w2o, fruit2) and torch.allclose(v2o, q2[torch.arange(len(pos2)), :, a_star])
    v2r, none = Agent(weights="sum", seed=4).next_values(q2, pos2, fruit2)
    assert none is None and torch.allclose(v2r, q2.mean(-1))
    for weights in ("sum", "oracle", "A", "B"):
        Agent(weights=weights, rule="control", seed=5).learn((pos, fruit, action, reward, pos2, fruit2, term))


def test_single_network():
    """The dqn arm of train.py: one network on the total reward. Own play: the maximum over the next actions.
    Paper's rule: the mean over the next actions. One step on a batch of one moves Q(s, a) towards that target."""
    pos, fruit, action, reward, pos2, fruit2, term = random_batch(seed=6)
    for rule in ("control", "random"):
        agent = Agent(weights="sum", n_hidden=250, rule=rule, single=True, seed=7, lr=1e-3)
        assert agent.n_heads == 1 and agent.heads.w1_fruit.shape == (10, 250)
        q2 = agent.target_heads(pos2, fruit2)
        v2, _ = agent.next_values(q2, pos2, fruit2)
        want = q2[:, 0].max(-1).values if rule == "control" else q2[:, 0].mean(-1)
        assert v2.shape == (len(pos), 1) and torch.allclose(v2[:, 0], want)
        one = tuple(x[:1] for x in (pos, fruit, action, reward, pos2, fruit2, term))
        target = float(reward[0].sum() + agent.gamma * (1 - term[0]) * want[0])
        before = float(agent.heads(pos[:1], fruit[:1])[0, 0, action[0]])
        agent.learn(one)
        after = float(agent.heads(pos[:1], fruit[:1])[0, 0, action[0]])
        assert abs(after - target) < abs(before - target)
        state = np.zeros(110, dtype=np.float32)
        state[int(pos[0])], state[100:] = 1.0, fruit[0].numpy()
        q, w = agent.q_and_weights(state)
        assert q.shape == (1, 4) and np.allclose(q[0], agent.heads(pos[:1], fruit[:1])[0, 0].detach().numpy(), atol=1e-5)
