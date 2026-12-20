"""Checks of the two MO-Gymnasium tasks with one head per reward.
Run (env cleanrl_dqn_repro, no pytest): python test_reward_heads.py"""
import numpy as np
import torch

import reward_heads as rh


def test_the_environments_are_the_mo_gymnasium_files():
    for task, name in (("minecart", "Minecart"), ("lunarlander", "MOLunarLander")):
        env = rh.TASKS[task](0)
        assert type(env.env).__name__ == name
        assert type(env.env).step.__code__.co_filename.startswith(rh.MO_ENVS)
        state = env.reset()
        assert state.shape == (env.n_features,) and len(env.inputs) == len(env.heads)
        assert all(max(ix) < env.n_features for ix in env.inputs)


def test_minecart_rewards():
    """The head rewards are the environment's own three rewards and sum to the task reward; ore is paid only in
    the step that ends the episode; the fuel head pays in every step and never sees the cargo."""
    env, rng = rh.MinecartTask(0), np.random.RandomState(0)
    assert env.inputs[0][-1] == 5 and env.inputs[1][-1] == 6 and max(env.inputs[2]) == 4
    paid = ended = 0
    for _ in range(40):
        env.reset()
        for _ in range(300):
            cargo = env.env.cart.content.copy()
            _, head_reward, reward, term, ok = env.step(rng.randint(env.n_actions))
            assert abs(reward - head_reward.sum()) < 1e-6 and head_reward[2] < 0
            assert (head_reward[:2] > 0).any() <= term and ok == (head_reward[:2].sum() > 0)
            if term:
                assert np.allclose(head_reward[:2], cargo, atol=1e-6)     # the ore on board is what is paid
                paid, ended = paid + ok, ended + 1
                break
    assert ended > 5


def test_minecart_trip_and_fixed_draws():
    """A hand-written trip (drive to the far mine, mine, turn, drive back) delivers a full cart; with the same
    episode seed the mines give the same amounts."""
    def trip(seed):
        env = rh.MinecartTask(0)
        env.reset(seed)
        total, steps = np.zeros(3), 0

        def do(action):
            nonlocal total, steps
            _, head_reward, _, term, _ = env.step(action)
            total, steps = total + head_reward, steps + 1
            return term
        do(3)                                                          # accelerate towards the far corner
        while min(m.distance(env.env.cart) for m in env.env.mines) > 0.13:
            do(5)
        for action in [4, 0] + [2] * 4 + [3] * 3:                      # brake, mine, turn round, accelerate
            do(action)
        while not do(5):
            assert steps < 100
        return total, steps
    a, steps = trip(5)
    assert steps < 40 and 1.4 < a[:2].sum() <= 1.5 + 1e-6 and a[0] > 0 and a[1] > 0
    b, _ = trip(5)
    c, _ = trip(6)
    assert np.array_equal(a, b) and not np.array_equal(a, c)


def test_lunarlander_rewards():
    """The head rewards are the environment's four rewards times LunarLander's weights. They sum to LunarLander's
    own reward in every step but the last; the landing head is paid only in the last step."""
    env, rng = rh.LunarLanderTask(0), np.random.RandomState(0)
    ended = 0
    for _ in range(15):
        env.reset()
        for _ in range(rh.MAX_STEPS):
            action = rng.randint(env.n_actions)
            _, head_reward, reward, term, ok = env.step(action)
            assert abs(head_reward[2] + 0.3 * (action == 2)) < 1e-6
            assert abs(head_reward[3] + 0.03 * (action in (1, 3))) < 1e-6
            if term:
                assert abs(head_reward[0]) == 100 and reward == head_reward[0] and ok == (reward > 0)
                ended += 1
                break
            assert head_reward[0] == 0 and abs(head_reward.sum() - reward) < 1e-3
    assert ended == 15


def test_lunarlander_fixed_episodes():
    """The same episode seed and actions give the same episode; another seed gives another."""
    def play(seed):
        env, rng, out = rh.LunarLanderTask(0), np.random.RandomState(3), []
        out.append(env.reset(seed))
        for _ in range(60):
            out.append(env.step(rng.randint(4))[0])
        return np.array(out)
    assert np.array_equal(play(11), play(11)) and not np.array_equal(play(11), play(12))


def test_heads_see_only_their_view():
    """Changing a number outside a head's view does not change that head's Q-values."""
    for task in rh.TASKS.values():
        agent = rh.Agent("sum", task.n_features, task.inputs, task.n_actions, seed=0)
        x = torch.randn(5, task.n_features)
        q = agent.heads(x)
        for k, ix in enumerate(task.inputs):
            hidden = [d for d in range(task.n_features) if d not in ix]
            if hidden:
                x2 = x.clone()
                x2[:, hidden] += 3.0
                assert torch.allclose(agent.heads(x2)[:, k], q[:, k])
            x3 = x.clone()
            x3[:, ix[0]] += 3.0
            assert not torch.allclose(agent.heads(x3)[:, k], q[:, k])


def test_single_network_size():
    """The single network sees everything, has one output set, and about as many weights as all the heads."""
    for task in rh.TASKS.values():
        heads = rh.Agent("sum", task.n_features, task.inputs, task.n_actions, seed=0)
        single = rh.Agent("dqn", task.n_features, task.inputs, task.n_actions, seed=0)
        assert single.inputs == [list(range(task.n_features))]
        assert single.heads(torch.zeros(2, task.n_features)).shape == (2, 1, task.n_actions)
        a, b = heads.heads.used_parameters(), single.heads.used_parameters()
        assert abs(a - b) / a < 0.03, (a, b)


def test_weights_and_own_play_target():
    task = rh.LunarLanderTask
    q = torch.tensor([[[1.0, 3.0, 2.0, 2.0], [0.0, 0.0, 0.0, 4.0], [5.0, 5.0, 5.0, 5.0], [-1.0, -2.0, -1.0, -2.0]]])
    a = rh.Agent("A", task.n_features, task.inputs, task.n_actions, seed=0)
    assert torch.allclose(a.weights(q, None), torch.tensor([[1 / 3, 1.0, 0.0, 0.5 / 3]]))
    s = rh.Agent("sum", task.n_features, task.inputs, task.n_actions, seed=0)
    assert torch.equal(s.weights(q, None), torch.ones(1, 4))
    b = rh.Agent("B", task.n_features, task.inputs, task.n_actions, seed=0)
    x = torch.randn(6, task.n_features)
    assert torch.allclose(b.weights(b.heads(x), x), torch.full((6, 4), torch.sigmoid(torch.tensor(4.0)).item()))
    # own play: every head is evaluated at the action that maximises the weighted sum at the next state
    for agent in (s, a, b):
        x2, reward, term = torch.randn(6, task.n_features), torch.randn(6, 4), torch.tensor([0, 0, 1, 0, 1, 0.0])
        with torch.no_grad():
            q2 = agent.target(x2)
            w2 = agent.weights(q2, x2, target=True)
            a_star = (w2.unsqueeze(-1) * q2).sum(1).argmax(1)
            want = reward + agent.gamma * (1 - term).unsqueeze(-1) * q2[torch.arange(6), :, a_star]
            got, v_tot = agent.targets(reward, x2, term)
        assert torch.allclose(got, want) and torch.allclose(v_tot, (w2 * q2[torch.arange(6), :, a_star]).sum(1))


def test_learning_steps():
    """A learning step moves the heads; the gate's own step moves only the gate; the single network learns the
    sum of the head rewards."""
    task = rh.MinecartTask
    torch.manual_seed(0)
    batch = (torch.randn(32, 7), torch.randint(0, 6, (32,)), torch.randn(32, 3), torch.randn(32, 7), torch.zeros(32))
    b = rh.Agent("B", task.n_features, task.inputs, task.n_actions, seed=0)
    s = rh.Agent("sum", task.n_features, task.inputs, task.n_actions, seed=0)
    gate0 = [p.clone() for p in b.gate.parameters()]
    b.learn(*batch)
    s.learn(*batch)
    assert any(not torch.equal(p, p0) for p, p0 in zip(b.gate.parameters(), gate0))
    # with an open gate that has not moved yet, B's heads take the same first step as the plain sum's heads
    assert all(torch.allclose(p, p2, atol=1e-6) for p, p2 in zip(b.heads.parameters(), s.heads.parameters()))
    d = rh.Agent("dqn", task.n_features, task.inputs, task.n_actions, gamma=0.0, lr=1e-2, seed=0)
    x, action, reward = batch[0], batch[1], batch[2]
    for _ in range(600):
        d.learn(x, action, reward, batch[3], batch[4])
    q = d.heads(x)[:, 0].gather(1, action.view(-1, 1)).squeeze(1)
    assert (q - reward.sum(1)).abs().mean() < 0.15, (q - reward.sum(1)).abs().mean()


if __name__ == "__main__":
    tests = [(name, f) for name, f in sorted(globals().items()) if name.startswith("test_")]
    for name, f in tests:
        f()
        print("ok", name)
    print(f"{len(tests)} passed")
