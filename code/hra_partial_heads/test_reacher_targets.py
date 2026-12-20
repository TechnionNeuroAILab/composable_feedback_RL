"""Checks of the arm task with on / off targets. Run (env cleanrl_dqn_repro, no pytest): python test_reacher_targets.py"""
import numpy as np
import torch

import reacher_targets as rt


def test_the_arm_is_the_mo_reacher_file_and_the_spots_can_be_reached():
    """The environment class comes from the MO-Gymnasium file; 4 spots are its own targets; the 10 spots contain
    them, lie where the fingertip can go (the arm reaches 0.01 to 0.21 from its base) and are well apart."""
    env = rt.ReacherTargets(4, 2)
    assert type(env.env).__name__ == "MOReacherEnv" and "mo_gymnasium" in rt.MO_REACHER_FILE
    assert type(env.env).step.__code__.co_filename == rt.MO_REACHER_FILE
    assert np.allclose(env.spots, np.array(env.env.goal).reshape(4, 2))
    assert np.allclose([env.env.get_body_com(f"target{k}")[:2] for k in range(1, 5)], env.spots, atol=1e-6)
    big = rt.ReacherTargets(10, 5)
    assert big.spots.shape == (10, 2) and np.allclose(big.spots[:4], env.spots)
    radius = np.linalg.norm(big.spots, axis=1)
    assert radius.min() > 0.05 and radius.max() < 0.2
    gaps = [np.linalg.norm(a - b) for i, a in enumerate(big.spots) for b in big.spots[i + 1:]]
    assert min(gaps) > 3 * rt.TOUCH


def test_start_states():
    """The right number of targets is on, the arm is at rest in the drawn pose, the fingertip is clear of every
    target, and the same seed gives the same list."""
    env = rt.ReacherTargets(10, 5)
    rng = np.random.RandomState(0)
    for _ in range(200):
        start = env.draw_start(rng)
        state = env.reset(start)
        assert state.shape == (16,) and state[rt.N_ARM:].sum() == 5 and set(np.flatnonzero(state[rt.N_ARM:])) == set(start[2])
        assert np.allclose(state[:4], [np.cos(start[0]), np.cos(start[1]), np.sin(start[0]), np.sin(start[1])], atol=1e-5)
        assert np.allclose(state[4:6], 0)
        assert np.linalg.norm(env.spots[list(start[2])] - env.fingertip(), axis=1).min() >= rt.CLEAR - 1e-6
    a = [env.draw_start(np.random.RandomState(1234)) for _ in range(3)]
    b = [rt.ReacherTargets(10, 5).draw_start(np.random.RandomState(1234)) for _ in range(3)]
    assert a == b


def test_rewards_and_episode_end():
    """A head is paid +1 exactly when its own target is touched, and its bit then goes to 0; a spot without a target
    never pays; the head rewards sum to the task reward; the episode ends when no target is left."""
    env = rt.ReacherTargets(4, 2)
    rng = np.random.RandomState(1)
    paid = ended = 0
    for _ in range(300):
        state = env.reset(env.draw_start(rng))
        for _ in range(rt.MAX_STEPS):
            state2, head_reward, reward, term = env.step(rng.randint(rt.N_ACTIONS))
            bits, bits2 = state[rt.N_ARM:], state2[rt.N_ARM:]
            assert reward == head_reward.sum() and np.array_equal(bits - bits2, head_reward)
            assert not head_reward[bits == 0].any()
            near = np.linalg.norm(env.spots - env.fingertip(), axis=1) < rt.TOUCH
            assert np.array_equal(head_reward > 0, near & (bits > 0))
            assert term == (bits2.sum() == 0)
            paid, state = paid + reward, state2
            if term:
                ended += 1
                break
    assert paid > 100 and ended > 10          # random play does touch targets and does finish some episodes


def test_a_head_sees_the_arm_and_its_own_bit_only():
    agent = rt.Agent("sum", 10, seed=1)
    x = torch.randn(8, 16)
    q = agent.heads(x)
    assert q.shape == (8, 10, 9)
    for k in range(10):
        other = [rt.N_ARM + j for j in range(10) if j != k]
        x2 = x.clone()
        x2[:, other] = torch.randn(8, 9)
        assert torch.allclose(agent.heads(x2)[:, k], q[:, k], atol=1e-6)
        for i in list(range(rt.N_ARM)) + [rt.N_ARM + k]:
            x3 = x.clone()
            x3[:, i] += 1.0
            assert not torch.allclose(agent.heads(x3)[:, k], q[:, k], atol=1e-6)


def test_the_single_network_is_a_dqn_of_the_same_size():
    """One head that reads everything, learns the summed reward with the ordinary DQN target, and has as many
    weights as the heads together (within 3%)."""
    for n in (4, 10):
        heads, single = rt.Agent("sum", n, seed=2), rt.Agent("dqn", n, seed=2)
        assert single.inputs == [list(range(rt.N_ARM + n))]
        a, b = heads.heads.used_parameters(), single.heads.used_parameters()
        assert abs(a - b) < 0.03 * a, (a, b)
    x2, reward, term = torch.randn(16, 16), torch.rand(16, 10), (torch.rand(16) < 0.3).float()
    target, _ = single.targets(reward.sum(1, keepdim=True), x2, term)
    expected = reward.sum(1) + single.gamma * (1 - term) * single.target(x2)[:, 0].max(-1).values
    assert torch.allclose(target[:, 0], expected, atol=1e-5)
    # with the paper's rule the single network learns the value of random play: the mean over the next actions
    single = rt.Agent("dqn", n, rule="random", seed=2)
    target, _ = single.targets(reward.sum(1, keepdim=True), x2, term)
    expected = reward.sum(1) + single.gamma * (1 - term) * single.target(x2)[:, 0].mean(-1)
    assert torch.allclose(target[:, 0], expected, atol=1e-5)


def test_targets_of_the_two_rules():
    """control with all weights 1: the heads' targets sum to the DQN target of the summed Q. random: the mean over
    the next actions. No bootstrap after the end of an episode."""
    x2, reward, term = torch.randn(16, 16), torch.rand(16, 10), (torch.rand(16) < 0.3).float()
    agent = rt.Agent("sum", 10, rule="control", seed=3)
    q2 = agent.target(x2)
    target, v_tot = agent.targets(reward, x2, term)
    dqn = reward.sum(1) + agent.gamma * (1 - term) * q2.sum(1).max(-1).values
    assert torch.allclose(target.sum(1), dqn, atol=1e-4) and torch.allclose(v_tot, q2.sum(1).max(-1).values, atol=1e-4)
    agent = rt.Agent("sum", 10, rule="random", seed=3)
    target, _ = agent.targets(reward, x2, term)
    assert torch.allclose(target, reward + agent.gamma * (1 - term).unsqueeze(-1) * agent.target(x2).mean(-1), atol=1e-5)
    assert torch.allclose(target[term > 0], reward[term > 0])


def test_weight_functions():
    x = torch.randn(12, 16)
    x[:, rt.N_ARM:] = (torch.rand(12, 10) < 0.5).float()
    for arm in ("sum", "oracle", "A", "B"):
        agent = rt.Agent(arm, 10, seed=4)
        q = agent.heads(x)
        w = agent.weights(q, x)
        assert w.shape == (12, 10) and (w >= 0).all() and (w <= 1).all()
        if arm == "sum":
            assert (w == 1).all()
        if arm == "oracle":
            assert torch.equal(w, x[:, rt.N_ARM:])
        if arm == "A":
            margin = q.max(-1).values - q.mean(-1)
            assert torch.allclose(w, margin / margin.max(1, keepdim=True).values)
        if arm == "B":
            assert torch.allclose(w, torch.full_like(w, torch.sigmoid(torch.tensor(4.0)).item()))
            with torch.no_grad():
                agent.gate.u.add_(torch.randn_like(agent.gate.u))
            w = agent.gate(x)
            for k in range(10):                      # gate k reads the arm and bit k only
                x2 = x.clone()
                x2[:, [rt.N_ARM + j for j in range(10) if j != k]] = torch.randn(12, 9)
                assert torch.allclose(agent.gate(x2)[:, k], w[:, k], atol=1e-6)
        state = x[0].numpy()
        action, w0 = agent.act(state, with_weights=True)
        q0 = agent.heads(x[:1])
        assert action == int((agent.weights(q0, x[:1]).unsqueeze(-1) * q0).sum(1).argmax(1)) and w0.shape == (10,)


def test_b_trains_the_gate_and_leaves_the_heads_to_their_own_loss():
    """With the same seed the heads of sum and B are the same network after learning steps under the random rule
    (the gate does not enter the heads' targets there), and the gate has moved."""
    batch = (torch.randn(32, 16), torch.randint(0, 9, (32,)), torch.rand(32, 10), torch.randn(32, 16), torch.zeros(32))
    a, b = rt.Agent("sum", 10, rule="random", seed=5), rt.Agent("B", 10, rule="random", seed=5)
    for _ in range(3):
        a.learn(*batch)
        b.learn(*batch)
    assert all(torch.equal(p, q) for p, q in zip(a.heads.parameters(), b.heads.parameters()))
    assert not torch.equal(b.gate.c, torch.full_like(b.gate.c, 4.0))


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("passed", name)
