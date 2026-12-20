"""Checks of the HalfCheetah joint heads. Run (env cleanrl_dqn_repro, which has no pytest): python test_halfcheetah_heads.py"""
import gymnasium as gym
import numpy as np
import torch

import halfcheetah_heads as hh


def test_reward_parts_and_scales():
    """forward - sum of joint costs is the environment's reward; the head rewards average to the task reward; the
    fixed scales are the measured ones; the task is the standard one with control-cost weight 0.28."""
    env, rng = gym.make(hh.ENV_ID), np.random.default_rng(0)
    env.reset(seed=0)
    for _ in range(300):
        a = rng.integers(0, 3, 6)
        _, r, _, _, info = env.step(hh.torques(a))
        fwd, cost = hh.reward_parts(a, info)
        assert abs(fwd - cost.sum() - r) < 1e-5
        joints = hh.head_rewards("joints", fwd, cost, r)
        assert joints.shape == (6,) and abs(joints.mean() - hh.head_rewards("single", fwd, cost, r)[0]) < 1e-5
        assert abs(hh.head_rewards("single_standard", fwd, cost, r)[0] - r) < 1e-6
        assert abs(hh.head_rewards("joints_standard", fwd, cost, r).mean() - r) < 1e-5
        weight = hh.COST_WEIGHT * hh.SIGMA_FWD / (6 * hh.SIGMA_COST)
        assert abs(joints.mean() * hh.SIGMA_FWD - (fwd - weight * (hh.torques(a) ** 2).sum())) < 1e-4
        assert 0.27 < weight < 0.29
    s_fwd, s_cost = hh.measure()
    assert abs(s_fwd - hh.SIGMA_FWD) < 0.02 and abs(s_cost - hh.SIGMA_COST) < 0.001


def test_a_joint_head_sees_the_torso_and_its_own_joint_only():
    agent = hh.Agent("joints", (64, 48), seed=1)
    assert sorted(i for ix in agent.inputs for i in ix if i not in hh.TORSO) == list(range(2, 8)) + list(range(11, 17))
    x = torch.randn(8, hh.N_OBS)
    q = agent.heads(x)
    assert q.shape == (8, 6, 18)
    for k, ix in enumerate(agent.inputs):
        other = [i for i in range(hh.N_OBS) if i not in ix]
        x2 = x.clone()
        x2[:, other] = torch.randn(8, len(other))
        assert torch.allclose(agent.heads(x2)[:, k], q[:, k], atol=1e-6)
        x3 = x.clone()
        x3[:, ix] += 1.0
        assert not torch.allclose(agent.heads(x3)[:, k], q[:, k], atol=1e-6)


def test_full_view_heads_differ_from_joint_heads_only_in_the_view():
    """joints_full: 6 heads, every one reads all 17 numbers; rewards as in joints (same for the standard pair)."""
    agent = hh.Agent("joints_full", (64, 48), seed=1)
    assert agent.names == list(hh.JOINTS) and all(ix == list(range(hh.N_OBS)) for ix in agent.inputs)
    x = torch.randn(8, hh.N_OBS)
    q = agent.heads(x)
    assert q.shape == (8, 6, 18)
    for i in range(hh.N_OBS):
        x2 = x.clone()
        x2[:, i] += 1.0
        assert all(not torch.allclose(agent.heads(x2)[:, k], q[:, k], atol=1e-6) for k in range(6))
    fwd, cost = 0.7, np.array([0.1, 0, 0.1, 0, 0, 0.1])
    assert np.array_equal(hh.head_rewards("joints_full", fwd, cost, 0.4), hh.head_rewards("joints", fwd, cost, 0.4))
    assert np.array_equal(hh.head_rewards("joints_full_standard", fwd, cost, 0.4),
                          hh.head_rewards("joints_standard", fwd, cost, 0.4))


def test_leg_heads():
    """Two heads; each sees the torso and its own leg only; their rewards average to the task / standard reward;
    together they have as many weights as the single head (within 1%)."""
    agent = hh.Agent("legs", (80, 60), seed=1)
    assert agent.names == ["back leg", "front leg"]
    assert agent.inputs[0] == hh.TORSO + [2, 3, 4, 11, 12, 13] and agent.inputs[1] == hh.TORSO + [5, 6, 7, 14, 15, 16]
    x = torch.randn(8, hh.N_OBS)
    q = agent.heads(x)
    assert q.shape == (8, 2, 18)
    for k, ix in enumerate(agent.inputs):
        other = [i for i in range(hh.N_OBS) if i not in ix]
        x2 = x.clone()
        x2[:, other] = torch.randn(8, len(other))
        assert torch.allclose(agent.heads(x2)[:, k], q[:, k], atol=1e-6)
        for i in ix:
            x3 = x.clone()
            x3[:, i] += 1.0
            assert not torch.allclose(agent.heads(x3)[:, k], q[:, k], atol=1e-6)
    rng = np.random.default_rng(0)
    for _ in range(50):
        fwd, cost, r = rng.normal(), 0.1 * rng.integers(0, 2, 6).astype(np.float32), rng.normal()
        legs = hh.head_rewards("legs", fwd, cost, r)
        assert legs.shape == (2,) and abs(legs.mean() - hh.head_rewards("single", fwd, cost, r)[0]) < 1e-5
        assert abs(hh.head_rewards("legs_standard", fwd, cost, r).mean() - (fwd - cost.sum())) < 1e-5
    single = hh.Agent("single", (120, 84)).heads.used_parameters()
    assert abs(agent.heads.used_parameters() - single) < 0.01 * single


def test_own_vote_heads():
    """joints_own: head j has 3 outputs and alone decides joint j; its view and reward are those of joints; its
    target is r_j + gamma * max of its own target Q; a learning step on head j's data leaves the other heads alone."""
    agent = hh.Agent("joints_own", (64, 48), seed=5)
    assert agent.inputs == hh.Agent("joints", (64, 48)).inputs
    x = torch.randn(8, hh.N_OBS)
    q = agent.heads(x)
    assert q.shape == (8, 6, 3)
    obs = x[0].numpy()
    assert np.array_equal(agent.act(obs), q[0].argmax(-1).numpy())
    for j, ix in enumerate(agent.inputs):                      # joint j's torque depends on head j's view only
        other = [i for i in range(hh.N_OBS) if i not in ix]
        x2 = x.clone()
        x2[:, other] = torch.randn(8, len(other))
        assert all(agent.act(x2[b].numpy())[j] == agent.act(x[b].numpy())[j] for b in range(8))
    reward = torch.randn(8, 6)
    expected = reward + agent.gamma * agent.target(x).max(-1).values
    assert torch.allclose(agent.targets(reward, x), expected)
    fwd, cost = 0.7, np.array([0.1, 0, 0.1, 0, 0, 0.1])
    assert np.array_equal(hh.head_rewards("joints_own", fwd, cost, 0.4), hh.head_rewards("joints", fwd, cost, 0.4))
    assert np.array_equal(hh.head_rewards("joints_own_standard", fwd, cost, 0.4),
                          hh.head_rewards("joints_standard", fwd, cost, 0.4))
    # at the task's price a head pays a sixth of the cost; the forward part is unchanged
    still = np.zeros(6)
    for a, b in (("joints_own_taskcost", "joints_own"), ("joints_own_taskcost_standard", "joints_own_standard")):
        assert np.allclose(hh.head_rewards(a, fwd, still, 0.4), hh.head_rewards(b, fwd, still, 0.4))
        paid = hh.head_rewards(a, fwd, still, 0.4) - hh.head_rewards(a, fwd, cost, 0.4)
        assert np.allclose(6 * paid, hh.head_rewards(b, fwd, still, 0.4) - hh.head_rewards(b, fwd, cost, 0.4), atol=1e-6)
    assert np.allclose(hh.head_rewards("joints_own_taskcost_standard", fwd, cost, 0.4), fwd - cost)
    assert hh.Agent("joints_own_taskcost", (64, 48)).own and hh.Agent("joints_own_taskcost_standard", (64, 48)).own
    # head 2's reward alone is changed: after one step from the same start, only head 2's weights differ
    action, x2 = torch.randint(0, 3, (8, 6)), torch.randn(8, hh.N_OBS)
    a, b = hh.Agent("joints_own", (64, 48), seed=5), hh.Agent("joints_own", (64, 48), seed=5)
    reward_b = reward.clone()
    reward_b[:, 2] += 1.0
    a.learn(x, action, reward, x2)
    b.learn(x, action, reward_b, x2)
    for wa, wb in zip(a.heads.parameters(), b.heads.parameters()):
        same = [torch.equal(wa[k], wb[k]) for k in range(6)]
        assert same == [True, True, False, True, True, True]


def test_informed_votes():
    """A head votes only on joints it sees; a joint's torque is the argmax of the mean over its voters; a head's
    Q-value and target use its own joints only; rewards as described; a head's view is its leg (or everything)."""
    back, front = hh.leg_inputs([0, 1, 2]), hh.leg_inputs([3, 4, 5])
    spec = {"legview_own": (torch.eye(6), [back] * 3 + [front] * 3),
            "legview_legvote": (torch.block_diag(torch.ones(3, 3), torch.ones(3, 3)), [back] * 3 + [front] * 3),
            "legs_own": (torch.tensor([[1., 1, 1, 0, 0, 0], [0, 0, 0, 1, 1, 1]]), [back, front]),
            "full_own": (torch.eye(6), [list(range(hh.N_OBS))] * 6)}
    x, x2 = torch.randn(8, hh.N_OBS), torch.randn(8, hh.N_OBS)
    action = torch.randint(0, 3, (8, 6))
    fwd, cost = 0.7, np.array([0.1, 0, 0.1, 0, 0, 0.1])
    for arm, (vote, inputs) in spec.items():
        for name in (arm, arm + "_standard"):
            agent = hh.Agent(name, (80, 60) if arm == "legs_own" else (64, 48), seed=6)
            assert torch.equal(agent.vote, vote) and agent.inputs == inputs
            for k, ix in enumerate(inputs):                    # a head votes only on joints inside its view
                assert all(2 + j in ix for j in range(6) if vote[k, j])
            qb = agent.branch(agent.heads(x))
            for j in range(6):
                voters = [k for k in range(len(inputs)) if vote[k, j]]
                assert torch.allclose(agent.combined(agent.heads(x))[:, j], qb[:, voters, j].mean(1), atol=1e-6)
            assert np.array_equal(agent.act(x[0].numpy()), agent.combined(agent.heads(x[:1])).argmax(-1)[0].numpy())
            reward = torch.randn(8, len(inputs))
            q2 = agent.branch(agent.target(x2))
            a_star = agent.combined(agent.target(x2)).argmax(-1)
            target = agent.targets(reward, x2)
            for k in range(len(inputs)):
                own = [j for j in range(6) if vote[k, j]]
                v = torch.stack([q2[torch.arange(8), k, j, a_star[:, j]] for j in own], 1).mean(1)
                assert torch.allclose(target[:, k], reward[:, k] + agent.gamma * v, atol=1e-5)
            # a head's loss does not touch the outputs for joints it does not vote on
            before = [p.detach().clone() for p in agent.heads.parameters()]
            agent.learn(x, action, reward, x2)
            last_w = list(agent.heads.parameters())[len(before) // 2 - 1]      # last weight matrix (K, hidden, 18)
            moved = (last_w.detach() != before[len(before) // 2 - 1]).view(len(inputs), -1, 6, 3).any(1).any(-1)
            assert torch.equal(moved, vote.bool())
    # rewards: task's price = a sixth of the own price; legs_own pays for its three joints; legvote keeps joints' reward
    assert np.allclose(hh.head_rewards("legview_own", fwd, cost, 0.4), hh.head_rewards("joints_own_taskcost", fwd, cost, 0.4))
    assert np.allclose(hh.head_rewards("full_own_standard", fwd, cost, 0.4), fwd - cost)
    assert np.allclose(hh.head_rewards("legview_legvote", fwd, cost, 0.4), hh.head_rewards("joints", fwd, cost, 0.4))
    assert np.allclose(hh.head_rewards("legview_legvote_standard", fwd, cost, 0.4), hh.head_rewards("joints_standard", fwd, cost, 0.4))
    assert np.allclose(hh.head_rewards("legs_own", fwd, cost, 0.4),
                       [fwd / hh.SIGMA_FWD - 0.2 / (6 * hh.SIGMA_COST), fwd / hh.SIGMA_FWD - 0.1 / (6 * hh.SIGMA_COST)])
    assert np.allclose(hh.head_rewards("legs_own_standard", fwd, cost, 0.4), [fwd - 0.2, fwd - 0.1])
    # the control: one head whose torque costs a third of a joint's own cost (what three voters share), twice the task's
    one = np.array([0.1, 0, 0, 0, 0, 0])
    paid = hh.head_rewards("single_legprice", fwd, 0 * one, 0.4)[0] - hh.head_rewards("single_legprice", fwd, one, 0.4)[0]
    own = hh.head_rewards("joints", fwd, 0 * one, 0.4)[0] - hh.head_rewards("joints", fwd, one, 0.4)[0]
    task = hh.head_rewards("single", fwd, 0 * one, 0.4)[0] - hh.head_rewards("single", fwd, one, 0.4)[0]
    assert abs(paid - own / 3) < 1e-5 and abs(paid - 2 * task) < 1e-5
    # at the task's price the costs in the heads' rewards add up to the cost in the task reward
    assert abs(hh.head_rewards("legview_own", 0.0, cost, 0.4).sum() - hh.head_rewards("single", 0.0, cost, 0.4)[0]) < 1e-5
    assert abs(hh.head_rewards("legs_own", 0.0, cost, 0.4).sum() - hh.head_rewards("single", 0.0, cost, 0.4)[0]) < 1e-5


def test_targets_average_to_the_factored_dqn_target():
    """mean_k target_k = mean_k r_k + gamma * mean_j max_a (mean_k Q_k^target)[j, a]."""
    agent = hh.Agent("joints", (64, 48), seed=2)
    x2, reward = torch.randn(16, hh.N_OBS), torch.randn(16, 6)
    q2 = agent.branch(agent.target(x2)).mean(1)                                  # (B, joints, torques)
    dqn = reward.mean(1) + agent.gamma * q2.max(-1).values.mean(-1)
    assert torch.allclose(agent.targets(reward, x2).mean(1), dqn, atol=1e-5)


def test_act_is_the_per_joint_argmax_of_the_mean():
    agent = hh.Agent("joints", (64, 48), seed=3)
    obs = np.random.default_rng(0).normal(size=hh.N_OBS).astype(np.float32)
    q = agent.heads(torch.tensor(obs)[None])[0].view(6, 6, 3).mean(0)
    assert np.array_equal(agent.act(obs), q.argmax(-1).numpy())


def test_confidence_weights_per_joint():
    agent = hh.Agent("joints_A", (64, 48), seed=4)
    qb = agent.branch(agent.heads(torch.randn(5, hh.N_OBS)))
    w = agent.weights(qb)
    margin = qb.max(-1).values - qb.mean(-1)
    assert w.shape == (5, 6, 6) and torch.allclose(w.max(1).values, torch.ones(5, 6))
    assert torch.allclose(w, margin / margin.max(1, keepdim=True).values) and (w >= 0).all()
    assert (hh.Agent("joints", (64, 48)).weights(qb) == 1).all()


def test_gate_b():
    """joints_B: one weight per head and joint from the head's own view; starts as the plain mean; the gate's step
    does not move the heads and the heads' step does not move the gate; with all weights 1 the gate's target is the
    mean of the heads' targets."""
    torch.manual_seed(0)
    agent = hh.Agent("joints_B", (64, 48), gamma=0.85, lr=5e-4, seed=5, gate_lr=0.01)
    x, x2 = torch.randn(8, hh.N_OBS), torch.randn(8, hh.N_OBS)
    action, reward = torch.randint(0, 3, (8, 6)), torch.randn(8, 6)
    w = agent.gate(x)
    assert w.shape == (8, 6, 6) and torch.allclose(w, torch.full_like(w, float(torch.sigmoid(torch.tensor(4.0)))))
    plain = hh.Agent("joints", (64, 48), seed=5)                       # same heads: equal weights = the plain mean
    assert torch.equal(torch.as_tensor(agent.act(x[0].numpy())), torch.as_tensor(plain.act(x[0].numpy())))
    # a head's weights depend on its own view only
    with torch.no_grad():
        agent.gate.u.normal_()
    x_other = x.clone()
    x_other[:, 2 + 3] += 1.0                                           # the angle of joint 3: only head 3 sees it
    changed = (agent.gate(x) - agent.gate(x_other)).abs().amax((0, 2)) > 0
    assert changed.tolist() == [False, False, False, True, False, False]
    # the two learners do not touch each other
    heads0 = [p.clone() for p in agent.heads.parameters()]
    q_taken = torch.randn(8, 6, 6)
    agent.learn_gate(x, q_taken, reward, x2)
    assert all(torch.equal(a, b) for a, b in zip(heads0, agent.heads.parameters()))
    gate0 = [p.clone() for p in agent.gate.parameters()]
    step_gate, agent.learn_gate = agent.learn_gate, lambda *a: None    # a heads-only step
    agent.learn(x, action, reward, x2)
    agent.learn_gate = step_gate
    assert all(torch.equal(a, b) for a, b in zip(gate0, agent.gate.parameters()))
    assert not all(torch.equal(a, b) for a, b in zip(heads0, agent.heads.parameters()))
    # all weights 1: the gate's target is the mean over the heads of the heads' targets
    ones = hh.Agent("joints_B", (64, 48), gamma=0.85, seed=6, gate_bias=1e4)
    q_all = ones.branch(ones.target(x2))
    a_star = q_all.mean(1).argmax(-1)
    v2 = q_all.gather(3, a_star.view(-1, 1, 6, 1).expand(-1, 6, -1, -1)).squeeze(-1)
    want = reward.mean(1) + 0.85 * v2.mean((1, 2))
    assert torch.allclose(ones.targets(reward, x2).mean(1), want, atol=1e-5)
    q = ones.branch(ones.heads(x))
    taken = q.gather(3, action.view(-1, 1, 6, 1).expand(-1, 6, -1, -1)).squeeze(-1).detach()
    loss = ones.learn_gate(x, taken, reward, x2)
    assert abs(loss - float(((want - taken.mean((1, 2))) ** 2).mean().detach())) < 1e-5


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("passed", name)
