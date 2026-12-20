"""Heads on the bike task (bike v3.0): which way of splitting the lanes into heads works, alone (level 1) and
together with a speed head (level 2) or a balance head (level 4.1)?

Every head is its own small network, sees only its own part of the observation, learns only its own part of the
reward, and outputs one Q-vector over the actions: the 3 steer actions (left / stay / right) at level 1, the 9 joint
(steer, throttle) actions at the other levels. The action is argmax_a sum_k w_k Q_k(a).

Arms (--arm):
  single     one head, the whole route observation (speed + 7 ego-relative lane slots), the whole reward.
             An ordinary DQN in this loop: the reference.
  abs        one head per ABSOLUTE lane (5 heads). Head L sees [which lane the bike is in (one-hot), distance to the
             nearest hole in lane L] and gets the fall penalty of falls that happen in lane L.
  abs_near   as abs, with a hand-coded weight: w_L = 1 if lane L is the bike's lane or next to it, else 0.
  abs_A      as abs, with weight function A (confidence coefficients, no parameters). The margin of head k is
             m_k = max_a Q_k - mean_a Q_k. Because the heads here have very different reward sizes, a margin is first
             divided by that head's own running average margin (average over replay batches, rate --ema):
                 c_k = m_k / average(m_k),      w_k = c_k / max_j c_j.
             The head that is most decided compared with its own usual level gets weight 1.
  abs_A_orig as abs_A without the division by the own average: w_k = m_k / max_j m_j, the formula of the fruit task.
  abs_B      as abs, with weight function B (learned gate): w_k = sigmoid(u_k . o_k + c_k) on head k's own inputs o_k.
             It starts open (weight 0.98) and is trained on the total reward with the heads held fixed:
             sum_k w_k Q_k(s, a) is fitted to r + gamma * sum_k w_k(s') Q_k(s', a*). The heads never get this error.
  ego_split  one head per EGO-RELATIVE slot (7 heads: 3 left ... bike's lane ... 3 right). Head o sees only the
             distance to the nearest hole in slot o (-1 for a wall). The fall penalty goes to the slot the bike moved
             into, so only the slots -1, 0, +1 ever get a reward.
  ego_share  the same 7 heads and views; every head gets an equal share (1/7) of the fall penalty.
Further heads of the head arms (the single head sees all of it instead):
  progress   every level. Sees the speed (constant at level 1) and gets the progress reward.
  speed      level 2. Sees the speed block (speed, current limit, next limit, rows to the next zone); speeding cost.
  balance    level 4.1. Sees the lean and the speed; balance cost and the balance-fall penalty.
In every arm the head rewards sum exactly to the environment's reward.

--rule random switches to the learning rule of the fruit task: data from a uniformly random policy, and every head
evaluates that random policy, target_k = r_k + gamma * mean_a' Q_k(s', a'). The weights then only enter the action
choice at evaluation, so the arms of one seed share exactly the same heads (as on the fruit task). The gate of B is
fitted to r + gamma * mean_a' sum_k w_k(s') Q_k(s', a').

Learning (--rule control, the default; the same for every arm): epsilon-greedy data, and every head evaluates the
policy that acts,
    a* = argmax_a sum_k w_k(s') Q_k^target(s', a),      target_k = r_k + gamma * Q_k^target(s', a*).
With all weights 1 the sum of the heads follows the ordinary DQN update. The weights never scale a head's error.
Loop and settings are those of code/code_reproduction/multi_benchmark/cleanrl_dqn_bike.py (Adam 2.5e-4, replay 10,000,
batch 128, one update per 10 steps, target copy every 500 steps, epsilon 1 -> 0.05 over the first half, reward / 20).

Evaluation is the protocol of common_bike.greedy_return: no exploration, 10 fresh boards (reset seeds 5000..5009),
raw return; a fall-free episode scores 4900. Output: <out>/<arm>_seed<k>/eval.csv, train.csv, config.json, model.pt.
"""
import argparse
import copy
import json
import os
import sys
import time

import gymnasium as gym
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "code_reproduction", "multi_benchmark"))

import common_bike as cb  # noqa: E402
from heads import Heads  # noqa: E402

ARMS = ("single", "abs", "abs_near", "ego_split", "ego_share", "abs_A", "abs_A_orig", "abs_B")
WEIGHT_FN = {"abs_near": "near", "abs_A": "A", "abs_A_orig": "A_orig", "abs_B": "B"}     # every other arm: plain sum
N_ACTIONS = 3     # level 1: steer only
HOLD = 1          # throttle "hold"; the throttle does nothing at level 1
I_SPEED, I_THETA = 8, 12    # observation entries: speed / 5 (first of the 4-number speed block), lean / 4


def parse_level(level):
    return cb.load_bike3().parse_level(level)             # 1, 2 or "4.1"


def n_actions(level):
    return 3 if parse_level(level) == 1 else 9


def env_action(action, level):
    """Agent action -> the environment's (steer, throttle)."""
    return np.array([action, HOLD] if parse_level(level) == 1 else divmod(int(action), 3))
N_BASE = 13       # bike v3.0 observation: 8 route numbers + 4 speed + 1 balance


# ---------------------------------------------------------------------------------------------------- environment
class LaneView(gym.Wrapper):
    """Appends [the bike's lane (one-hot), distance to the nearest hole in every absolute lane] to the observation
    and reports the bike's lane before and after the step. The environment itself is unchanged."""

    def __init__(self, env):
        super().__init__(env)
        b3, fw = cb.load_bike3(), env
        while not isinstance(fw, b3.FactorsWrapper):
            fw = fw.env
        self.base = fw._base
        self.n_lanes = int(self.base.config.n_lanes)
        self.row = float(self.base.board.config.row_spacing)      # distance between two rows of the board
        n = env.observation_space.shape[0] + 2 * self.n_lanes
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (n,), np.float32)

    def _extend(self, obs):
        lane = self.base._current_lane()
        onehot = np.zeros(self.n_lanes, np.float32)
        onehot[lane] = 1.0
        dist = [self.base._relative_hole_distance(l) for l in range(self.n_lanes)]
        return np.concatenate([np.asarray(obs, np.float32), onehot, np.asarray(dist, np.float32)])

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        return self._extend(obs), info

    def step(self, action):
        lane0 = self.base._current_lane()
        obs, reward, terminated, truncated, info = self.env.step(action)
        info = dict(info, lane_before=lane0, lane_after=self.base._current_lane())
        return self._extend(obs), reward, terminated, truncated, info


def make_env(seed, lanes=5, solutions=8, reward_scale=cb.REWARD_SCALE, level=1):
    return LaneView(cb.make_bike3_env(seed, level=parse_level(level), reward_scale=reward_scale, lanes=lanes,
                                      solutions=solutions))


def features(obs, n_lanes, row):
    """The extended observation with hole distances counted in rows. Layout (also the index space of the heads):
    [speed / 5 | 7 ego slots: distance in rows, wall = -1 | speed block (4) | balance (1) |
     bike lane one-hot | per absolute lane: distance in rows].
    A hole in the next row is 0.75 rows away and one row further is 1.75, so the number that decides a fall changes
    by 1 between the two cases. (Dividing by the 25-unit visibility instead made that difference 0.08, and the
    absolute-lane heads then ignored the distance: results/bike_short_dist25.)"""
    x = np.array(obs, np.float32)
    n_slots = n_lanes + n_lanes // 2
    x[0] /= 5.0
    slots = x[1:1 + n_slots]
    x[1:1 + n_slots] = np.where(slots < 0, -1.0, slots / row)
    x[N_BASE + n_lanes:] /= row
    return x


# ---------------------------------------------------------------------------------------------------- heads
def head_spec(arm, n_lanes, level=1):
    """Returns (names, inputs): the head names and, per head, the feature indices it sees."""
    level = parse_level(level)
    n_slots = n_lanes + n_lanes // 2
    slot = lambda i: 1 + i                               # noqa: E731  feature index of ego slot i (0 = leftmost)
    lane_bits = list(range(N_BASE, N_BASE + n_lanes))
    lane_dist = lambda l: N_BASE + n_lanes + l           # noqa: E731
    if arm == "single":
        return ["all"], [list(range(0, 1 + n_slots if level == 1 else N_BASE))]
    if arm.startswith("abs"):
        names, inputs = [f"lane{l}" for l in range(n_lanes)], [lane_bits + [lane_dist(l)] for l in range(n_lanes)]
    else:
        start = -(n_slots // 2)
        names, inputs = [f"slot{start + i:+d}" for i in range(n_slots)], [[slot(i)] for i in range(n_slots)]
    names, inputs = names + ["progress"], inputs + [[0] if level == 1 else [I_SPEED]]
    if level == 2:
        names, inputs = names + ["speed"], inputs + [list(range(I_SPEED, I_SPEED + 4))]
    if level == "4.1":
        names, inputs = names + ["balance"], inputs + [[I_THETA, I_SPEED]]
    return names, inputs


def head_rewards(arm, n_lanes, reward, info, scale=cb.REWARD_SCALE, level=1):
    """The reward of every head for one step, in the order of head_spec. They sum to `reward` (the scaled reward)."""
    level = parse_level(level)
    n_slots = n_lanes + n_lanes // 2
    if arm == "single":
        return np.array([reward], np.float32)
    fall = float(info["reward_hole_fall"]) / scale
    speeding = float(info["reward_speeding"]) / scale if level == 2 else 0.0
    balance = float(info["reward_balance"]) / scale if level == "4.1" else 0.0
    if arm.startswith("abs"):
        lanes = np.zeros(n_lanes, np.float32)
        lanes[info["lane_after"]] = fall                  # after a fall the bike stands in the lane it fell in
    else:
        lanes = np.zeros(n_slots, np.float32)
        if arm == "ego_split":
            lanes[info["lane_after"] - info["lane_before"] + n_slots // 2] = fall
        else:
            lanes[:] = fall / n_slots
    extra = [reward - fall - speeding - balance]          # progress: what is left of the reward
    if level == 2:
        extra.append(speeding)
    if level == "4.1":
        extra.append(balance)
    return np.concatenate([lanes, np.array(extra, np.float32)])


class Gate(torch.nn.Module):
    """Weight function B: one logistic unit per head, on that head's own inputs. forward: (B, D) -> (B, K)."""

    def __init__(self, mask, init_bias=4.0):
        super().__init__()
        self.register_buffer("mask", mask.clone())
        self.u = torch.nn.Parameter(torch.zeros_like(mask))
        self.c = torch.nn.Parameter(torch.full((mask.shape[0],), float(init_bias)))      # sigmoid(4) = 0.98: starts open

    def forward(self, x):
        return torch.sigmoid(x @ (self.u * self.mask).T + self.c)


def make_optimizer(name, params, lr):
    """adam: this code's own optimiser. rmsprop: the optimiser of the fruit code (agent.py), with its settings."""
    if name == "rmsprop":
        return torch.optim.RMSprop(params, lr=lr, alpha=0.95, eps=1e-7)
    return torch.optim.Adam(params, lr=lr)


class Agent:
    def __init__(self, arm, n_lanes=5, hidden=(32, 32), gamma=0.99, lr=2.5e-4, seed=0, progress_vote=True, level=1,
                 gate_lr=2.5e-3, gate_bias=4.0, ema=0.01, rule="control", optimizer="adam"):
        assert arm in ARMS and rule in ("control", "random")
        self.rule = rule
        self.arm, self.n_lanes, self.gamma, self.level = arm, n_lanes, gamma, parse_level(level)
        self.wfn, self.ema = WEIGHT_FN.get(arm, "sum"), ema
        self.names, self.inputs = head_spec(arm, n_lanes, level)
        self.n_features = N_BASE + 2 * n_lanes
        gen = torch.Generator().manual_seed(seed)
        self.heads = Heads(self.n_features, self.inputs, hidden, n_actions(level), gen)
        self.target = copy.deepcopy(self.heads)
        self.opt = make_optimizer(optimizer, self.heads.parameters(), lr)
        self.vote = torch.ones(len(self.names))
        if not progress_vote and arm != "single":
            self.vote[self.names.index("progress")] = 0.0   # it still learns; it is left out of the action choice
        self.margin_avg = None                               # A: running average margin of every head
        self.gate = self.target_gate = self.opt_gate = None
        if self.wfn == "B":
            self.gate = Gate(self.heads.mask, gate_bias)
            self.target_gate = copy.deepcopy(self.gate)
            self.opt_gate = make_optimizer(optimizer, self.gate.parameters(), gate_lr)

    def weights(self, q, x, target=False):
        """One weight per head, (B, K), for the Q-vectors q (B, K, A) at the states x. No gradient reaches q."""
        if self.wfn == "near":       # lane heads next to the bike's lane (or on it) count, the other lanes do not
            w = torch.ones(x.shape[0], len(self.names))
            lane = x[:, N_BASE:N_BASE + self.n_lanes].argmax(1, keepdim=True)            # (B, 1)
            near = (torch.arange(self.n_lanes).unsqueeze(0) - lane).abs() <= 1           # (B, lanes)
            w[:, :self.n_lanes] = near.float()
        elif self.wfn in ("A", "A_orig"):
            margin = (q.max(-1).values - q.mean(-1)).detach()                            # (B, K)
            if self.wfn == "A" and self.margin_avg is not None:                          # None until the first update
                margin = margin / self.margin_avg.clamp_min(1e-8)
            top = margin.max(1, keepdim=True).values
            w = torch.where(top > 0, margin / top.clamp_min(1e-12), torch.ones_like(margin))
        elif self.wfn == "B":
            w = (self.target_gate if target else self.gate)(x)
        else:
            w = torch.ones(x.shape[0], len(self.names))
        return w * self.vote

    def combined(self, q, x, target=False):
        return (self.weights(q, x, target).unsqueeze(-1) * q).sum(1)                      # (B, A)

    @torch.no_grad()
    def act(self, x, with_weights=False):
        x = torch.as_tensor(x, dtype=torch.float32).unsqueeze(0)
        q = self.heads(x)
        w = self.weights(q, x)
        action = int((w.unsqueeze(-1) * q).sum(1).argmax(1))
        return (action, w[0].numpy()) if with_weights else action

    def learn(self, x, action, reward, x2, term):
        q = self.heads(x)                                                                 # (B, K, A)
        k = q.shape[1]
        q_sa = q.gather(2, action.view(-1, 1, 1).expand(-1, k, 1)).squeeze(-1)            # (B, K)
        with torch.no_grad():
            q2 = self.target(x2)
            w2 = self.weights(q2, x2, target=True)
            if self.rule == "random":
                v2 = q2.mean(-1)                                                          # the random policy's value
                v_tot2 = (w2.unsqueeze(-1) * q2).sum(1).mean(-1)
            else:
                a_star = (w2.unsqueeze(-1) * q2).sum(1).argmax(1)                         # the action the agent takes
                v2 = q2.gather(2, a_star.view(-1, 1, 1).expand(-1, k, 1)).squeeze(-1)
                v_tot2 = (w2 * v2).sum(1)
            target = reward + self.gamma * (1.0 - term).unsqueeze(-1) * v2                # one target per head
        loss = ((target - q_sa) ** 2).sum(1).mean()
        self.opt.zero_grad()
        loss.backward()
        self.opt.step()
        if self.wfn == "A":
            m = (q.max(-1).values - q.mean(-1)).detach().mean(0)                          # (K,)
            self.margin_avg = m if self.margin_avg is None else (1 - self.ema) * self.margin_avg + self.ema * m
        if self.wfn == "B":
            # the gate is fitted to the total reward through the weighted sum; the heads' Q-values are constants here
            q_tot = (self.gate(x) * self.vote * q_sa.detach()).sum(1)
            with torch.no_grad():
                target_tot = reward.sum(1) + self.gamma * (1.0 - term) * v_tot2
            loss_gate = ((target_tot - q_tot) ** 2).mean()
            self.opt_gate.zero_grad()
            loss_gate.backward()
            self.opt_gate.step()
        return float(loss.detach())

    def sync_target(self):
        self.target.load_state_dict(self.heads.state_dict())
        if self.gate is not None:
            self.target_gate.load_state_dict(self.gate.state_dict())

    def weight_columns(self):
        return [f"w_{n}" for n in self.names] + ["w_lane_same", "w_lane_next", "w_lane_far"]


# ---------------------------------------------------------------------------------------------------- training
class Replay:
    def __init__(self, capacity, n_features, n_heads, rng):
        self.capacity, self.rng, self.size, self.ptr = capacity, rng, 0, 0
        self.x = np.zeros((capacity, n_features), np.float32)
        self.x2 = np.zeros((capacity, n_features), np.float32)
        self.action = np.zeros(capacity, np.int64)
        self.reward = np.zeros((capacity, n_heads), np.float32)
        self.term = np.zeros(capacity, np.float32)

    def add(self, x, action, reward, x2, term):
        i = self.ptr
        self.x[i], self.action[i], self.reward[i], self.x2[i], self.term[i] = x, action, reward, x2, float(term)
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, n):
        idx = self.rng.integers(0, self.size, size=n)
        return tuple(torch.from_numpy(a[idx]) for a in (self.x, self.action, self.reward, self.x2, self.term))


def evaluate(agent, args):
    """Greedy policy on the fixed evaluation boards: mean raw return, hole falls, balance falls, speeding rows.
    Second result: the mean weight of every head over all evaluation steps, then the mean weight of a lane head when
    its lane is the bike's lane, a neighbouring lane, or further away (None for arms without a weight function)."""
    cb._EVAL_BOARDS["active"] = True
    try:
        env = make_env(args.eval_seed0, args.lanes, args.solutions, reward_scale=1.0, level=args.level)
        out, n_heads = [], len(agent.names)
        w_sum, steps = np.zeros(n_heads), 0
        by_distance, by_count = np.zeros(3), np.zeros(3)
        for i in range(args.eval_episodes):
            obs, _ = env.reset(seed=args.eval_seed0 + i)
            done, ret = False, 0.0
            while not done:
                x = features(obs, env.n_lanes, env.row)
                action, w = agent.act(x, with_weights=True)
                if agent.wfn != "sum":
                    w_sum += w
                    steps += 1
                    lane = int(x[N_BASE:N_BASE + env.n_lanes].argmax())
                    for l in range(env.n_lanes):
                        by_distance[min(abs(l - lane), 2)] += w[l]
                        by_count[min(abs(l - lane), 2)] += 1
                obs, r, term, trunc, info = env.step(env_action(action, args.level))
                ret += float(r)
                done = term or trunc
            out.append((ret, info["ep_hole_falls"], info["ep_balance_falls"], info["ep_speeding_rows"]))
        env.close()
    finally:
        cb._EVAL_BOARDS["active"] = False
    weights = None if steps == 0 else list(w_sum / steps) + list(by_distance / np.maximum(by_count, 1))
    return tuple(float(v) for v in np.mean(out, 0)), weights


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=ARMS)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rule", choices=("control", "random"), default="control")
    ap.add_argument("--level", default="1", help="bike v3.0 level: 1 (route), 2 (+ speed limits), 4.1 (+ balance)")
    ap.add_argument("--total-steps", type=int, default=150_000)
    ap.add_argument("--lanes", type=int, default=5)
    ap.add_argument("--solutions", type=int, default=8)
    ap.add_argument("--hidden", type=int, nargs="+", default=None, help="default: 120 84 for single, 32 32 per head")
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--lr", type=float, default=2.5e-4)
    ap.add_argument("--buffer-size", type=int, default=10_000)
    ap.add_argument("--optimizer", choices=("adam", "rmsprop"), default="adam",
                    help="rmsprop: the optimiser of the fruit code (alpha 0.95, eps 1e-7)")
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--learning-starts", type=int, default=10_000)
    ap.add_argument("--train-frequency", type=int, default=10)
    ap.add_argument("--target-frequency", type=int, default=500)
    ap.add_argument("--start-e", type=float, default=1.0)
    ap.add_argument("--end-e", type=float, default=0.05)
    ap.add_argument("--exploration-fraction", type=float, default=0.5)
    ap.add_argument("--progress-vote", choices=("on", "off"), default="on",
                    help="off: the progress head (constant view at level 1) is left out of the action choice")
    ap.add_argument("--gate-lr", type=float, default=2.5e-3, help="B: learning rate of the gate (10 x the heads')")
    ap.add_argument("--gate-bias", type=float, default=4.0, help="B: initial bias of the gate")
    ap.add_argument("--ema", type=float, default=0.01, help="A: rate of the running average margin")
    ap.add_argument("--eval-every", type=int, default=10_000)
    ap.add_argument("--eval-episodes", type=int, default=10)
    ap.add_argument("--eval-seed0", type=int, default=5000)
    args = ap.parse_args()
    if args.hidden is None:
        args.hidden = [120, 84] if args.arm == "single" else [32, 32]

    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    env = make_env(args.seed * 100, args.lanes, args.solutions, level=args.level)
    n_act = n_actions(args.level)
    agent = Agent(args.arm, args.lanes, tuple(args.hidden), args.gamma, args.lr, args.seed,
                  progress_vote=args.progress_vote == "on", level=args.level, gate_lr=args.gate_lr,
                  gate_bias=args.gate_bias, ema=args.ema, rule=args.rule, optimizer=args.optimizer)
    replay = Replay(args.buffer_size, agent.n_features, len(agent.names), rng)

    run_dir = os.path.join(args.out, f"{args.arm}_seed{args.seed}")
    os.makedirs(run_dir, exist_ok=True)
    n_params = agent.heads.used_parameters()
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump({**vars(args), "heads": agent.names, "inputs": agent.inputs, "used_parameters": n_params}, f, indent=1)
    eval_file = open(os.path.join(run_dir, "eval.csv"), "w", buffering=1)
    eval_file.write("global_step,greedy_return,greedy_falls,balance_falls,speeding_rows\n")
    weight_file = None
    if agent.wfn != "sum":
        weight_file = open(os.path.join(run_dir, "weights.csv"), "w", buffering=1)
        weight_file.write("global_step," + ",".join(agent.weight_columns()) + "\n")
    train_file = open(os.path.join(run_dir, "train.csv"), "w", buffering=1)
    train_file.write("global_step,episodic_return\n")

    obs, _ = env.reset(seed=args.seed)
    x = features(obs, env.n_lanes, env.row)
    start = time.time()
    for step in range(args.total_steps + 1):
        if step > 0 and step % args.eval_every == 0:
            (ret, falls, bal, speeding), weights = evaluate(agent, args)
            if weight_file is not None:
                weight_file.write(f"{step}," + ",".join(f"{v:.4f}" for v in weights) + "\n")
            eval_file.write(f"{step},{ret},{falls},{bal},{speeding}\n")
            print(f"step {step}: greedy return {ret:.1f}  hole falls {falls:.1f}  balance falls {bal:.1f}  "
                  f"speeding rows {speeding:.1f}  {time.time() - start:.0f}s", flush=True)
        if step == args.total_steps:
            break
        frac = min(1.0, step / (args.exploration_fraction * args.total_steps))
        epsilon = 1.0 if args.rule == "random" else args.start_e + frac * (args.end_e - args.start_e)
        action = int(rng.integers(n_act)) if rng.random() < epsilon else agent.act(x)
        obs, reward, terminated, truncated, info = env.step(env_action(action, args.level))
        x2 = features(obs, env.n_lanes, env.row)
        replay.add(x, action, head_rewards(args.arm, args.lanes, float(reward), info, level=args.level), x2, terminated)
        x = x2
        if terminated or truncated:
            train_file.write(f"{step},{float(np.squeeze(info['episode']['r']))}\n")
            obs, _ = env.reset()
            x = features(obs, env.n_lanes, env.row)
        if step > args.learning_starts:
            if step % args.train_frequency == 0:
                agent.learn(*replay.sample(args.batch_size))
            if step % args.target_frequency == 0:
                agent.sync_target()
    torch.save(agent.heads.state_dict(), os.path.join(run_dir, "model.pt"))
    if agent.gate is not None:
        torch.save(agent.gate.state_dict(), os.path.join(run_dir, "gate.pt"))
    if agent.margin_avg is not None:
        np.savetxt(os.path.join(run_dir, "margin_avg.csv"), agent.margin_avg.numpy()[None], delimiter=",",
                   header=",".join(agent.names), comments="")
    print("done", flush=True)


if __name__ == "__main__":
    main()
