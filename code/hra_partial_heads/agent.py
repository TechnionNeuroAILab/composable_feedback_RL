"""Partial-observation heads with a weight function over their Q-vectors (fruit-collection task).

Each of the K heads sees only its own partial observation, [agent position (100, one-hot), fruit bit k], and
outputs one Q-vector (4 actions). The Q-vectors are never merged inside the network. A weight function gives
every head one weight w_k in [0, 1], and the action is argmax_a sum_k w_k Q_k(a).

Weight functions (`weights`):
  sum     w_k = 1. This is HRA+1 of van Seijen et al. (2017).
  oracle  w_k = fruit bit k. Hand-coded reference, the gate of the paper's HRA+2.
  A       confidence coefficients from the head's own Q-values:
          margin_k = max_a Q_k - mean_a Q_k,  w_k = k_min + (1 - k_min) * margin_k / max_j margin_j.
  B       learned gate on the head's own partial observation: w_k = sigmoid(u_k . o_k + c_k).
          Trained on the TOTAL reward through the weighted sum, with the heads held fixed.

`gate_learning` makes the weights enter the heads' own learning as well:
  target_k = r_k + gamma * w_k(s') * mean_a' Q_k(s', a')   and   loss_k is scaled by w_k(s).
With `weights="oracle"` this is the paper's HRA+2 with a network: a head learns only while its fruit is on the
board, and eating the fruit ends the head's episode.

`rule` chooses what the heads learn:
  random   (the paper, and every earlier result) data from a uniformly random policy, and each head evaluates that
           random policy: target_k = r_k + gamma * mean_a' Q_k(s', a').
  control  (the rule of bike_heads.py) epsilon-greedy data, and each head evaluates the action the agent takes:
           a* = argmax_a sum_k w_k(s') Q_k(s', a),  target_k = r_k + gamma * Q_k(s', a*).
           With all weights 1 the sum of the heads follows the ordinary DQN update. The gate of B is then fitted to
           r + gamma * sum_k w_k(s') Q_k(s', a*).

`n_pos` is the number of board cells (100 on the fruit board; fourroom.py uses 169). `single=True` replaces the heads
by one network that sees the position and every bit and learns the total reward (an ordinary DQN with rule
"control"): the single-network reference of fourroom.py.

The heads follow the released HRA code (dqn/model.py, dqn/ai.py): 101 -> 25 ReLU -> 4 linear per head,
he_uniform weights, zero biases, summed squared error, RMSprop(rho 0.95, eps 1e-7), mean over next actions.
"""
import copy

import numpy as np
import torch

N_POS = 100


class PartialHeads(torch.nn.Module):
    """K independent networks. Head k: [position one-hot, fruit bit k] -> n_hidden ReLU -> n_actions linear."""

    def __init__(self, n_heads=10, n_hidden=25, n_actions=4, generator=None, n_pos=N_POS):
        super().__init__()
        lim1 = float(np.sqrt(6.0 / (n_pos + 1)))  # he_uniform, fan_in = 101
        lim2 = float(np.sqrt(6.0 / n_hidden))

        def uniform(shape, lim):
            return torch.nn.Parameter((torch.rand(shape, generator=generator) * 2 - 1) * lim)

        first = uniform((n_heads, n_pos + 1, n_hidden), lim1)
        self.w1_pos = torch.nn.Parameter(first[:, :n_pos, :].detach().clone())   # position entries
        self.w1_fruit = torch.nn.Parameter(first[:, n_pos, :].detach().clone())  # the head's own fruit bit
        self.b1 = torch.nn.Parameter(torch.zeros(n_heads, n_hidden))
        self.w2 = uniform((n_heads, n_hidden, n_actions), lim2)
        self.b2 = torch.nn.Parameter(torch.zeros(n_heads, n_actions))

    def forward(self, pos, fruit):
        """pos: (B,) long index of the one-hot position. fruit: (B, K) float. Returns Q of shape (B, K, A).

        Indexing w1_pos with the position is the product of the one-hot position with the first-layer weights.
        Head k receives fruit[:, k] and no other fruit bit.
        """
        hidden = self.w1_pos[:, pos, :].permute(1, 0, 2) + fruit.unsqueeze(-1) * self.w1_fruit + self.b1
        return torch.einsum("bkh,kha->bka", torch.relu(hidden), self.w2) + self.b2


class FullHead(torch.nn.Module):
    """One network that sees everything: [position one-hot, all K bits] -> n_hidden ReLU -> n_actions linear.
    Same initialisation as a head. forward returns (B, 1, A), so it stands in for a set of one head."""

    def __init__(self, n_bits, n_hidden, n_actions=4, generator=None, n_pos=N_POS):
        super().__init__()
        lim1, lim2 = float(np.sqrt(6.0 / (n_pos + n_bits))), float(np.sqrt(6.0 / n_hidden))

        def uniform(shape, lim):
            return torch.nn.Parameter((torch.rand(shape, generator=generator) * 2 - 1) * lim)

        self.w1_pos = uniform((n_pos, n_hidden), lim1)
        self.w1_fruit = uniform((n_bits, n_hidden), lim1)
        self.b1 = torch.nn.Parameter(torch.zeros(n_hidden))
        self.w2 = uniform((n_hidden, n_actions), lim2)
        self.b2 = torch.nn.Parameter(torch.zeros(n_actions))

    def forward(self, pos, fruit):
        hidden = self.w1_pos[pos] + fruit @ self.w1_fruit + self.b1
        return (torch.relu(hidden) @ self.w2 + self.b2).unsqueeze(1)


class Gate(torch.nn.Module):
    """Option B. One logistic unit per head, on that head's own partial observation (102 parameters per head)."""

    def __init__(self, n_heads=10, init_bias=4.0, n_pos=N_POS):
        super().__init__()
        self.u_pos = torch.nn.Parameter(torch.zeros(n_heads, n_pos))
        self.u_fruit = torch.nn.Parameter(torch.zeros(n_heads))
        self.c = torch.nn.Parameter(torch.full((n_heads,), float(init_bias)))  # sigmoid(4) = 0.98: starts open

    def forward(self, pos, fruit):
        return torch.sigmoid(self.u_pos[:, pos].T + fruit * self.u_fruit + self.c)  # (B, K)


def confidence_weights(q, k_min):
    """Option A. q: (..., K, A). Relative action margin of each head, mapped to [k_min, 1]."""
    margin = q.max(-1).values - q.mean(-1)
    top = margin.max(-1, keepdim=True).values
    rel = torch.where(top > 0, margin / top.clamp_min(1e-12), torch.ones_like(margin))
    return k_min + (1.0 - k_min) * rel


class Agent:
    def __init__(self, weights="sum", gate_learning=False, n_heads=10, n_hidden=25, n_actions=4, gamma=0.99,
                 lr=1e-3, gate_lr=1e-3, k_min=0.0, gate_bias=4.0, minibatch=32, update_freq=100, seed=0,
                 rule="random", n_pos=N_POS, single=False, optimizer="rmsprop"):
        assert weights in ("sum", "oracle", "A", "B") and rule in ("random", "control")
        assert not single or (weights == "sum" and not gate_learning), "the single network has no weight function"
        self.n_pos, self.single = n_pos, single
        assert not (gate_learning and rule == "control"), "the action + learning arms exist for the random rule only"
        self.weights, self.gate_learning, self.rule = weights, gate_learning, rule
        self.n_heads, self.n_actions, self.gamma, self.k_min = (1 if single else n_heads), n_actions, gamma, k_min
        self.minibatch, self.update_freq, self.update_counter = minibatch, update_freq, 0
        gen = torch.Generator().manual_seed(seed)
        if single:
            self.heads = FullHead(n_heads, n_hidden, n_actions, gen, n_pos)
        else:
            self.heads = PartialHeads(n_heads, n_hidden, n_actions, gen, n_pos)
        self.target_heads = copy.deepcopy(self.heads)
        def make_optimizer(params, rate):       # rmsprop: the released HRA code. adam: as the arm and bike code.
            if optimizer == "adam":
                return torch.optim.Adam(params, lr=rate)
            return torch.optim.RMSprop(params, lr=rate, alpha=0.95, eps=1e-7)

        assert optimizer in ("rmsprop", "adam")
        self.opt_heads = make_optimizer(self.heads.parameters(), lr)
        self.gate = self.target_gate = self.opt_gate = None
        if weights == "B":
            self.gate = Gate(n_heads, gate_bias, n_pos)
            self.target_gate = copy.deepcopy(self.gate)
            self.opt_gate = make_optimizer(self.gate.parameters(), gate_lr)
        self._np = None

    # ------------------------------------------------------------------ weights
    def head_weights(self, q, pos, fruit, target=False):
        """Weights w of shape (B, K) for Q-vectors q (B, K, A) at the states (pos, fruit). No gradient to q."""
        if self.weights == "sum":
            return q.new_ones(q.shape[:2])
        if self.weights == "oracle":
            return fruit
        if self.weights == "A":
            return confidence_weights(q.detach(), self.k_min)
        return (self.target_gate if target else self.gate)(pos, fruit)

    # ------------------------------------------------------------------ learning
    def next_values(self, q2, pos2, fruit2):
        """Value of the next state for every head, (B, K), from the target Q-vectors q2 (B, K, A).
        random: mean over the next actions. control: the value of the action the agent takes in the next state.
        Also returns the weights used to choose that action (None for the random rule)."""
        if self.rule == "random":
            return q2.mean(-1), None
        w2 = self.head_weights(q2, pos2, fruit2, target=True)
        a_star = (w2.unsqueeze(-1) * q2).sum(1).argmax(-1)
        return q2.gather(2, a_star.view(-1, 1, 1).expand(-1, self.n_heads, 1)).squeeze(-1), w2

    def learn(self, batch):
        pos, fruit, action, reward, pos2, fruit2, term = batch
        if self.single:
            reward = reward.sum(1, keepdim=True)
        not_term = (1.0 - term).unsqueeze(-1)
        q = self.heads(pos, fruit)                                                   # (B, K, A)
        q_sa = q.gather(2, action.view(-1, 1, 1).expand(-1, self.n_heads, 1)).squeeze(-1)  # (B, K)
        with torch.no_grad():
            q2 = self.target_heads(pos2, fruit2)                                     # (B, K, A)
            v2, w2 = self.next_values(q2, pos2, fruit2)
            loss_weight = torch.ones_like(v2)
            if self.gate_learning:
                v2 = self.head_weights(q2, pos2, fruit2, target=True) * v2
                loss_weight = self.head_weights(q, pos, fruit).detach()
            target = reward + self.gamma * not_term * v2                             # one target per head
        loss_heads = (loss_weight * (target - q_sa) ** 2).sum()
        self.opt_heads.zero_grad()
        loss_heads.backward()
        self.opt_heads.step()

        loss_gate = 0.0
        if self.weights == "B":
            # The gate is fitted to the total reward through the weighted sum; the heads' Q-values are constants here.
            w = self.gate(pos, fruit)
            q_tot = (w * q_sa.detach()).sum(1)
            with torch.no_grad():
                if self.rule == "control":
                    v_tot2 = (w2 * v2).sum(1)                                        # weighted sum at the action taken
                else:
                    w2 = self.target_gate(pos2, fruit2)
                    v_tot2 = (w2.unsqueeze(-1) * q2).sum(1).mean(-1)
                target_tot = reward.sum(1) + self.gamma * (1.0 - term) * v_tot2
            loss_gate = ((target_tot - q_tot) ** 2).sum()
            self.opt_gate.zero_grad()
            loss_gate.backward()
            self.opt_gate.step()
            loss_gate = float(loss_gate.detach())

        # same counter logic as the released code (dqn/ai.py, learn)
        if self.update_counter == self.update_freq:
            self.target_heads.load_state_dict(self.heads.state_dict())
            if self.gate is not None:
                self.target_gate.load_state_dict(self.gate.state_dict())
            self.update_counter = 0
        else:
            self.update_counter += 1
        self._np = None
        return float(loss_heads.detach()), loss_gate

    # ------------------------------------------------------------------ acting (numpy, one state)
    def _numpy_params(self):
        if self._np is None:
            p = {k: v.detach().numpy() for k, v in self.heads.named_parameters()}
            if self.gate is not None:
                p.update({"g_" + k: v.detach().numpy() for k, v in self.gate.named_parameters()})
            self._np = p
        return self._np

    def q_and_weights(self, state):
        """state: the environment's vector [position one-hot, bits]. Returns Q (K, A) and w (K,)."""
        p = self._numpy_params()
        pos = int(np.argmax(state[:self.n_pos]))
        fruit = state[self.n_pos:].astype(np.float32)
        if self.single:
            hidden = np.maximum(p["w1_pos"][pos] + fruit @ p["w1_fruit"] + p["b1"], 0.0)
            return (hidden @ p["w2"] + p["b2"])[None], np.ones(1, dtype=np.float32)
        hidden = np.maximum(p["w1_pos"][:, pos, :] + fruit[:, None] * p["w1_fruit"] + p["b1"], 0.0)
        q = np.einsum("kh,kha->ka", hidden, p["w2"]) + p["b2"]
        if self.weights == "sum":
            w = np.ones(self.n_heads, dtype=np.float32)
        elif self.weights == "oracle":
            w = fruit
        elif self.weights == "A":
            margin = q.max(1) - q.mean(1)
            top = margin.max()
            w = self.k_min + (1.0 - self.k_min) * (margin / top if top > 0 else np.ones_like(margin))
        else:
            logit = p["g_u_pos"][:, pos] + fruit * p["g_u_fruit"] + p["g_c"]
            w = 1.0 / (1.0 + np.exp(-logit))
        return q, w

    def act(self, state):
        q, w = self.q_and_weights(state)
        return int(np.argmax((w[:, None] * q).sum(0)))

    def state_dict(self):
        out = {"heads": self.heads.state_dict()}
        if self.gate is not None:
            out["gate"] = self.gate.state_dict()
        return out
