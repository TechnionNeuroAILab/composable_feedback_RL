"""Checks of the bike lane heads. Run (env cleanrl_dqn_repro, which has no pytest): python test_bike_heads.py"""
import numpy as np
import torch

import bike_heads as bh

LANES = 5


def random_steps(n=3000, seed=0, record_falls=False, level=1):
    """Random-policy transitions: (features, action, scaled reward, info). With record_falls, info['fall_lanes'] lists
    the lane of every fall of the step as the base environment reports it."""
    env = bh.make_env(seed, level=level)
    rng = np.random.default_rng(seed)
    falls = []
    if record_falls:
        inner = env.base.step

        def step(action):
            out = inner(action)
            if out[4]["fell"]:
                falls.append(out[4]["lane"])
            return out

        env.base.step = step
    obs, _ = env.reset(seed=seed)
    out = []
    for _ in range(n):
        del falls[:]
        action = int(rng.integers(bh.n_actions(level)))
        obs2, r, term, trunc, info = env.step(bh.env_action(action, level))
        out.append((obs, action, float(r), dict(info, fall_lanes=list(falls)), obs2))
        obs = obs2
        if term or trunc:
            obs, _ = env.reset()
    return env, out


def test_head_rewards_sum_to_the_reward():
    _, steps = random_steps()
    assert sum(s[3]["reward_hole_fall"] < 0 for s in steps) > 100          # the sample contains many falls
    for arm in bh.ARMS:
        for _, _, r, info, _ in steps:
            assert abs(bh.head_rewards(arm, LANES, r, info).sum() - r) < 1e-5


def test_head_rewards_at_the_levels_with_speed_and_balance():
    """Levels 2 and 4.1: the rewards still sum to the reward, and each term goes to the head named after it."""
    for level, extra, term in [(2, "speed", "reward_speeding"), ("4.1", "balance", "reward_balance")]:
        _, steps = random_steps(4000, level=level)
        assert sum(s[3][term] < 0 for s in steps) > 20
        for arm in ("abs", "ego_share", "single"):
            names, inputs = bh.head_spec(arm, LANES, level)
            for _, _, r, info, _ in steps:
                hr = bh.head_rewards(arm, LANES, r, info, level=level)
                assert len(hr) == len(names) == len(inputs)
                assert abs(hr.sum() - r) < 1e-4
                if arm != "single":
                    assert abs(hr[names.index(extra)] - info[term] / 20) < 1e-6
                    assert abs(hr[names.index("progress")] - info["reward_progress"] / 20) < 1e-4
        agent = bh.Agent("abs", LANES, level=level)
        assert agent.heads(torch.zeros(2, agent.n_features)).shape == (2, len(agent.names), 9)
    assert [tuple(bh.env_action(a, 2)) for a in range(9)] == [(s, t) for s in range(3) for t in range(3)]
    assert tuple(bh.env_action(2, 1)) == (2, bh.HOLD)


def test_fall_is_credited_to_the_lane_it_happened_in():
    """lane_after (what head_rewards uses) is the lane the base environment reports for the fall."""
    _, steps = random_steps(record_falls=True)
    fall_steps = [s for s in steps if s[3]["fall_lanes"]]
    assert len(fall_steps) > 100
    for _, _, r, info, _ in fall_steps:
        assert set(info["fall_lanes"]) == {info["lane_after"]}
        assert abs(info["lane_after"] - info["lane_before"]) <= 1
        r_abs = bh.head_rewards("abs", LANES, r, info)
        assert r_abs[info["lane_after"]] == info["reward_hole_fall"] / 20 and (r_abs[:LANES] != 0).sum() == 1


def test_absolute_and_ego_views_agree():
    """The distance of absolute lane (bike lane + o) is the value of ego slot o; slots outside the board are walls."""
    env, steps = random_steps(500)
    n_slots = LANES + LANES // 2
    for obs, *_ in steps:
        x = bh.features(obs, LANES, env.row)
        lane = int(x[bh.N_BASE:bh.N_BASE + LANES].argmax())
        assert x[bh.N_BASE:bh.N_BASE + LANES].sum() == 1
        for i in range(n_slots):
            target = lane + i - n_slots // 2
            if 0 <= target < LANES:
                assert x[1 + i] == x[bh.N_BASE + LANES + target]
            else:
                assert x[1 + i] == -1.0


def test_a_head_sees_only_its_own_inputs():
    for arm, level in [(a, 1) for a in bh.ARMS] + [("abs", 2), ("ego_share", "4.1"), ("single", "4.1")]:
        agent = bh.Agent(arm, LANES, seed=1, level=level)
        x = torch.randn(8, agent.n_features)
        q = agent.heads(x)
        for k, ix in enumerate(agent.inputs):
            other = [i for i in range(agent.n_features) if i not in ix]
            x2 = x.clone()
            x2[:, other] = torch.randn(8, len(other))
            assert torch.allclose(agent.heads(x2)[:, k], q[:, k], atol=1e-6)
            x3 = x.clone()
            x3[:, ix] += 1.0
            assert not torch.allclose(agent.heads(x3)[:, k], q[:, k], atol=1e-6)


def test_targets_sum_to_the_dqn_target():
    """With all weights 1: sum_k target_k = r + gamma * max_a sum_k Q_k^target(s', a)."""
    agent = bh.Agent("abs", LANES, seed=2)
    k = len(agent.names)
    x, x2 = torch.randn(16, agent.n_features), torch.randn(16, agent.n_features)
    reward, term = torch.randn(16, k), (torch.rand(16) < 0.2).float()
    q2 = agent.target(x2)
    a_star = q2.sum(1).argmax(1)
    per_head = reward + agent.gamma * (1 - term).unsqueeze(-1) * q2.gather(2, a_star.view(-1, 1, 1).expand(-1, k, 1)).squeeze(-1)
    dqn = reward.sum(1) + agent.gamma * (1 - term) * q2.sum(1).max(1).values
    assert torch.allclose(per_head.sum(1), dqn, atol=1e-5)


def test_near_weights():
    agent = bh.Agent("abs_near", LANES)
    x = torch.zeros(LANES, agent.n_features)
    for lane in range(LANES):
        x[lane, bh.N_BASE + lane] = 1.0
    w = agent.weights(None, x)
    for lane in range(LANES):
        for l in range(LANES):
            assert w[lane, l] == float(abs(l - lane) <= 1)
        assert w[lane, LANES] == 1.0                                       # the progress head counts by default
    assert (bh.Agent("abs", LANES, progress_vote=False).weights(None, x)[:, LANES] == 0).all()


def test_learning_step_moves_only_through_own_error():
    """A reward given to one head changes that head's parameters and no other head's."""
    agent = bh.Agent("abs", LANES, seed=3)
    k = len(agent.names)
    x, x2 = torch.rand(32, agent.n_features), torch.rand(32, agent.n_features)
    action, term = torch.randint(0, 3, (32,)), torch.zeros(32)
    q = agent.heads(x)
    q_sa = q.gather(2, action.view(-1, 1, 1).expand(-1, k, 1)).squeeze(-1)
    loss = (q_sa[:, 2] ** 2).sum()                                          # an error on head 2 only
    loss.backward()
    for w in agent.heads.w:
        g = w.grad.abs().flatten(1).sum(1)
        assert g[2] > 0 and (g[[i for i in range(k) if i != 2]] == 0).all()


def test_random_rule():
    """Fruit rule on the bike: every head's target is the mean over the next actions, whatever the weights."""
    x, x2 = torch.rand(16, 23), torch.rand(16, 23)
    action, term, reward = torch.randint(0, 3, (16,)), torch.zeros(16), torch.randn(16, 6)
    agents = [bh.Agent(arm, LANES, seed=6, rule="random") for arm in ("abs", "abs_near", "abs_A_orig", "abs_B")]
    for agent in agents:
        agent.learn(x, action, reward, x2, term)
    for agent in agents[1:]:                       # the weights do not touch the heads: identical after a step
        for p, p0 in zip(agent.heads.parameters(), agents[0].heads.parameters()):
            assert torch.equal(p, p0)
    control = bh.Agent("abs_near", LANES, seed=6)
    control.learn(x, action, reward, x2, term)
    assert not all(torch.equal(p, p0) for p, p0 in zip(control.heads.parameters(), agents[0].heads.parameters()))


def test_weight_function_a():
    """A: each margin is divided by the head's own average, then by the largest; A_orig skips the own average."""
    q, x = torch.randn(7, 6, 3), torch.zeros(7, 23)
    margin = q.max(-1).values - q.mean(-1)
    orig = bh.Agent("abs_A_orig", LANES)
    assert torch.allclose(orig.weights(q, x), margin / margin.max(1, keepdim=True).values)
    a = bh.Agent("abs_A", LANES)
    assert torch.allclose(a.weights(q, x), orig.weights(q, x))               # before the first update: no average yet
    a.margin_avg = torch.tensor([1.0, 2.0, 4.0, 0.5, 1.0, 100.0])
    c = margin / a.margin_avg
    w = a.weights(q, x)
    assert torch.allclose(w, c / c.max(1, keepdim=True).values)
    assert torch.allclose(w.max(1).values, torch.ones(7)) and (w >= 0).all()
    # a head with large values but its usual margin no longer wins: scaling one head and its average changes nothing
    q2 = q.clone()
    q2[:, 5] *= 50.0
    a.margin_avg = a.margin_avg * torch.tensor([1, 1, 1, 1, 1, 50.0])
    assert torch.allclose(a.weights(q2, x), w, atol=1e-5)


def test_weight_function_b():
    """B: starts open; a gate unit reads its own head's inputs only; the gate's error never reaches the heads."""
    b, plain = bh.Agent("abs_B", LANES, seed=5), bh.Agent("abs", LANES, seed=5)
    x, x2 = torch.rand(32, b.n_features), torch.rand(32, b.n_features)
    assert torch.allclose(b.weights(None, x), torch.full((32, 6), float(torch.sigmoid(torch.tensor(4.0)))))
    action, term, reward = torch.randint(0, 3, (32,)), torch.zeros(32), torch.randn(32, 6)
    b.learn(x, action, reward, x2, term)
    plain.learn(x, action, reward, x2, term)
    # equal weights at the start give the same greedy action, so the heads' step is the plain one
    for p, p0 in zip(b.heads.parameters(), plain.heads.parameters()):
        assert torch.equal(p, p0)
    assert b.gate.c.grad.abs().sum() > 0 and not torch.equal(b.gate.c, torch.full((6,), 4.0))
    assert (b.gate.u.grad[b.gate.mask == 0] == 0).all()
    w = b.weights(None, x)
    for k, ix in enumerate(b.inputs):
        other = [i for i in range(b.n_features) if i not in ix]
        x3 = x.clone()
        x3[:, other] = torch.rand(32, len(other))
        assert torch.allclose(b.weights(None, x3)[:, k], w[:, k])


if __name__ == "__main__":      # the env cleanrl_dqn_repro has no pytest: python test_bike_heads.py
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("passed", name)
