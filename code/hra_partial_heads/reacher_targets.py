"""Partial-observation heads on a robot arm: the fruit task with the arm of MO-Reacher.

The arm is MO-Gymnasium's `mo-reacher-v4` (two joints, 9 actions: torque -1, 0 or +1 on each joint; observation:
cos and sin of the two joint angles and their two angular velocities). The environment class is the authors' file,
loaded unmodified from the conda env `mo_tasks`; this script runs in `cleanrl_dqn_repro`, which has MuJoCo.

What is changed to make it the fruit task (all of it in ReacherTargets below, nothing in the environment):
  spots     fixed points the fingertip can reach. --spots 4: the four targets of MO-Reacher (all on one circle of
            radius 0.14). --spots 10: those four and six more (three at radius 0.07, three at radius 0.19).
  on / off  at the start of an episode a random --on of the spots hold a target (default: 2 of 4, 5 of 10).
  reward    +1 when the fingertip touches a target (it is within 0.02 of it at the end of a step, which is the
            two spheres touching). The target is then gone. An episode ends when no target is left, or after
            200 steps. MO-Reacher's own reward (closeness to all four targets at every step) is not used.
  start     the arm starts at rest in a random pose, with the fingertip at least 0.04 from every target.
The score, as in the fruit task, is the number of steps until all targets are collected (fewer is better).

Heads: one per spot. Head k sees the arm (6 numbers) and its own bit "my target is there" and learns +1 when its
own target is collected. The head rewards sum to the task reward at every step (test_reacher_targets.py).

Arms (--arm): the weight functions of the fruit task, used for the action only.
  sum      plain sum of the heads (HRA+1)
  oracle   hand-coded: the bit "my target is there" as the weight
  A        confidence coefficients: margin_k = max_a Q_k - mean_a Q_k,  w_k = margin_k / max_j margin_j
  B        learned gate on each head's own view, w_k = sigmoid(u_k . o_k + c_k), fitted to the total reward with
           the heads held fixed; it starts open (0.98)
  dqn      one network that sees the arm and all the bits and learns the task reward. With --rule control it is an
           ordinary DQN; with --rule random it learns the value of random play from random play, as the heads do.
           Its two hidden layers are sized so that it has as many weights as all the heads together.

Learning rules (--rule), as in the other tasks:
  random   data from a uniformly random policy; every head evaluates that random policy (the HRA paper):
           target_k = r_k + gamma * mean_a' Q_k(s', a').
  control  epsilon-greedy data; every head evaluates the action the agent takes (the bike's rule):
           a* = argmax_a sum_k w_k(s') Q_k(s', a),  target_k = r_k + gamma * Q_k(s', a*).

Every --eval-every steps the greedy policy plays --eval-episodes episodes from a fixed list of starting states
(drawn once with seed 1234: the same list for every arm, seed and time).
Output: <out>/<arm>_seed<k>/eval.csv with the targets collected, the steps of the episode (200 if it did not
finish), the share of episodes that finished, and the mean weight of the heads whose target is there (w_on) and of
those whose target is not (w_off); config.json; model.pt.
"""
import argparse
import copy
import csv
import importlib.util
import json
import os
import time

import numpy as np
import torch

from heads import Heads

MO_REACHER_FILE = os.environ.get("MO_REACHER_FILE", os.path.expanduser(
    "~/miniconda3/envs/mo_tasks/lib/python3.11/site-packages/mo_gymnasium/envs/mujoco/reacher_v4.py"))
ARMS = ("sum", "oracle", "A", "B", "dqn")
N_ARM, N_ACTIONS, MAX_STEPS = 6, 9, 200
TOUCH, CLEAR = 0.02, 0.04          # a target is collected within TOUCH; the arm starts at least CLEAR from targets


def polar(radius, degrees):
    return [radius * np.cos(np.radians(degrees)), radius * np.sin(np.radians(degrees))]


EXTRA_SPOTS = [polar(0.07, a) for a in (45, 165, 285)] + [polar(0.19, a) for a in (105, 225, 345)]


def load_mo_reacher():
    """The class MOReacherEnv from the MO-Gymnasium file itself."""
    spec = importlib.util.spec_from_file_location("mo_reacher_v4", MO_REACHER_FILE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.MOReacherEnv


class ReacherTargets:
    """The arm with targets that are on or off. State: [arm (6), bits 'target k is there' (n_spots)]."""

    def __init__(self, n_spots=4, n_on=2, seed=0):
        assert n_spots in (4, 10) and 1 <= n_on <= n_spots
        self.env = load_mo_reacher()()
        self.env.reset(seed=seed)
        own = np.array(self.env.goal, dtype=np.float64).reshape(4, 2)          # MO-Reacher's four targets
        self.spots = own if n_spots == 4 else np.concatenate([own, np.array(EXTRA_SPOTS)])
        self.n_spots, self.n_on = n_spots, n_on
        self.bits, self.arm = np.zeros(n_spots, np.float32), None

    def fingertip(self):
        return self.env.get_body_com("fingertip")[:2].copy()

    def draw_start(self, rng):
        """A starting state: (shoulder angle, elbow angle, indices of the spots that hold a target)."""
        on = np.sort(rng.choice(self.n_spots, size=self.n_on, replace=False))
        while True:
            shoulder, elbow = rng.uniform(-np.pi, np.pi), rng.uniform(-2.6, 2.6)
            tip = np.array([0.1 * np.cos(shoulder) + 0.11 * np.cos(shoulder + elbow),
                            0.1 * np.sin(shoulder) + 0.11 * np.sin(shoulder + elbow)])
            if np.linalg.norm(self.spots[on] - tip, axis=1).min() >= CLEAR:
                return float(shoulder), float(elbow), tuple(int(k) for k in on)

    def reset(self, start):
        shoulder, elbow, on = start
        self.env.reset()
        qpos, qvel = self.env.data.qpos.copy(), np.zeros(self.env.model.nv)
        qpos[:2] = shoulder, elbow
        self.env.set_state(qpos, qvel)
        self.arm = np.asarray(self.env._get_obs(), dtype=np.float32)
        self.bits = np.zeros(self.n_spots, np.float32)
        self.bits[list(on)] = 1.0
        return self.state()

    def state(self):
        return np.concatenate([self.arm, self.bits])

    def step(self, action):
        """Returns next state, reward of every head (n_spots), task reward, terminated."""
        obs, _, _, _, _ = self.env.step(int(action))
        self.arm = np.asarray(obs, dtype=np.float32)
        near = np.linalg.norm(self.spots - self.fingertip(), axis=1) < TOUCH
        head_reward = (near & (self.bits > 0)).astype(np.float32)
        self.bits = self.bits - head_reward
        return self.state(), head_reward, float(head_reward.sum()), bool(self.bits.sum() == 0)


class Gate(torch.nn.Module):
    """Weight function B: one logistic unit per head, on that head's own inputs. forward: (B, D) -> (B, K)."""

    def __init__(self, mask, init_bias=4.0):
        super().__init__()
        self.register_buffer("mask", mask.clone())
        self.u = torch.nn.Parameter(torch.zeros_like(mask))
        self.c = torch.nn.Parameter(torch.full((mask.shape[0],), float(init_bias)))    # sigmoid(4) = 0.98: open

    def forward(self, x):
        return torch.sigmoid(x @ (self.u * self.mask).T + self.c)


def n_weights(n_in, hidden, n_out=N_ACTIONS):
    sizes = [n_in] + list(hidden) + [n_out]
    return sum(a * b + b for a, b in zip(sizes[:-1], sizes[1:]))


def single_hidden(n_spots, hidden):
    """Width of the single network's hidden layers that brings it closest to the weights of all the heads."""
    goal = n_spots * n_weights(N_ARM + 1, hidden)
    width = min(range(8, 600), key=lambda h: abs(n_weights(N_ARM + n_spots, [h] * len(hidden)) - goal))
    return [width] * len(hidden)


def make_optimizer(name, params, lr):
    """adam: this code's own optimiser. rmsprop: the optimiser of the fruit code (agent.py), with its settings."""
    if name == "rmsprop":
        return torch.optim.RMSprop(params, lr=lr, alpha=0.95, eps=1e-7)
    return torch.optim.Adam(params, lr=lr)


class Agent:
    def __init__(self, arm, n_spots, hidden=(32, 32), gamma=0.95, lr=5e-4, gate_lr=5e-3, gate_bias=4.0,
                 rule="control", seed=0, optimizer="adam"):
        assert arm in ARMS and rule in ("random", "control")
        self.arm, self.rule, self.gamma, self.n_spots, self.single = arm, rule, gamma, n_spots, arm == "dqn"
        if self.single:
            self.inputs, hidden = [list(range(N_ARM + n_spots))], single_hidden(n_spots, hidden)
        else:
            self.inputs = [list(range(N_ARM)) + [N_ARM + k] for k in range(n_spots)]
        self.hidden = list(hidden)
        gen = torch.Generator().manual_seed(seed)
        self.heads = Heads(N_ARM + n_spots, self.inputs, self.hidden, N_ACTIONS, gen)
        self.target = copy.deepcopy(self.heads)
        self.opt = make_optimizer(optimizer, self.heads.parameters(), lr)
        self.gate = self.target_gate = self.opt_gate = None
        if arm == "B":
            self.gate = Gate(self.heads.mask, gate_bias)
            self.target_gate = copy.deepcopy(self.gate)
            self.opt_gate = make_optimizer(optimizer, self.gate.parameters(), gate_lr)

    def weights(self, q, x, target=False):
        """One weight per head, (B, K), for the Q-vectors q (B, K, A) at the states x. No gradient reaches q."""
        if self.arm == "oracle":
            return x[:, N_ARM:]
        if self.arm == "A":
            margin = (q.max(-1).values - q.mean(-1)).detach()
            top = margin.max(1, keepdim=True).values
            return torch.where(top > 0, margin / top.clamp_min(1e-12), torch.ones_like(margin))
        if self.arm == "B":
            return (self.target_gate if target else self.gate)(x)
        return q.new_ones(q.shape[:2])

    @torch.no_grad()
    def act(self, state, with_weights=False):
        x = torch.as_tensor(state, dtype=torch.float32).unsqueeze(0)
        q = self.heads(x)
        w = self.weights(q, x)
        action = int((w.unsqueeze(-1) * q).sum(1).argmax(1))
        return (action, w[0].numpy()) if with_weights else action

    def targets(self, reward, x2, term):
        """One target per head (B, K), and the value of the weighted sum at the next state (B,)."""
        q2 = self.target(x2)
        w2 = self.weights(q2, x2, target=True)
        if self.rule == "random":
            v2 = q2.mean(-1)                                                   # the random policy's value
            v_tot2 = (w2.unsqueeze(-1) * q2).sum(1).mean(-1)
        else:
            a_star = (w2.unsqueeze(-1) * q2).sum(1).argmax(1)                  # the action the agent takes
            v2 = q2.gather(2, a_star.view(-1, 1, 1).expand(-1, q2.shape[1], 1)).squeeze(-1)
            v_tot2 = (w2 * v2).sum(1)
        return reward + self.gamma * (1.0 - term).unsqueeze(-1) * v2, v_tot2

    def learn(self, x, action, reward, x2, term):
        if self.single:
            reward = reward.sum(1, keepdim=True)
        q = self.heads(x)                                                      # (B, K, A)
        q_sa = q.gather(2, action.view(-1, 1, 1).expand(-1, q.shape[1], 1)).squeeze(-1)
        with torch.no_grad():
            target, v_tot2 = self.targets(reward, x2, term)
        loss = ((target - q_sa) ** 2).sum(1).mean()
        self.opt.zero_grad()
        loss.backward()
        self.opt.step()
        if self.gate is not None:
            # the gate is fitted to the total reward through the weighted sum; the heads' Q-values are constants here
            q_tot = (self.gate(x) * q_sa.detach()).sum(1)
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

    def state_dict(self):
        out = {"heads": self.heads.state_dict()}
        if self.gate is not None:
            out["gate"] = self.gate.state_dict()
        return out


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
        idx = self.rng.randint(0, self.size, size=n)
        return tuple(torch.from_numpy(a[idx]) for a in (self.x, self.action, self.reward, self.x2, self.term))


def evaluate_one(env, agent, start):
    """One greedy episode: targets collected, steps (MAX_STEPS if not finished), finished, w_on, w_off."""
    state, collected, steps, term = env.reset(start), 0.0, 0, False
    w_on = w_off = 0.0
    n_on = n_off = 0
    while not term and steps < MAX_STEPS:
        action, w = agent.act(state, with_weights=True)
        if len(w) == env.n_spots:
            there = state[N_ARM:] > 0
            w_on, n_on = w_on + w[there].sum(), n_on + there.sum()
            w_off, n_off = w_off + w[~there].sum(), n_off + (~there).sum()
        state, _, reward, term = env.step(action)
        collected, steps = collected + reward, steps + 1
    return [collected, steps, float(term), w_on / max(n_on, 1), w_off / max(n_off, 1)]


def evaluate(env, agent, starts):
    return list(np.mean([evaluate_one(env, agent, start) for start in starts], 0))


COLUMNS = ["step", "collected", "steps", "finished", "w_on", "w_off", "seconds"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=ARMS)
    ap.add_argument("--rule", choices=("random", "control"), default="control")
    ap.add_argument("--spots", type=int, choices=(4, 10), default=4)
    ap.add_argument("--on", type=int, default=None, help="targets per episode (default: half of the spots)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", required=True)
    ap.add_argument("--total-steps", type=int, default=300_000)
    ap.add_argument("--eval-every", type=int, default=5000)
    ap.add_argument("--eval-episodes", type=int, default=30)
    ap.add_argument("--hidden", type=int, nargs="+", default=[32, 32], help="per head; the single network is sized to match")
    ap.add_argument("--gamma", type=float, default=0.95)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--gate-lr", type=float, default=5e-3)
    ap.add_argument("--gate-bias", type=float, default=4.0)
    ap.add_argument("--start-e", type=float, default=1.0)
    ap.add_argument("--end-e", type=float, default=0.05)
    ap.add_argument("--exploration-fraction", type=float, default=0.5)
    ap.add_argument("--optimizer", choices=("adam", "rmsprop"), default="adam",
                    help="rmsprop: the optimiser of the fruit code (alpha 0.95, eps 1e-7)")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--buffer-size", type=int, default=10_000)
    ap.add_argument("--learning-starts", type=int, default=1000)
    ap.add_argument("--train-frequency", type=int, default=4)
    ap.add_argument("--target-frequency", type=int, default=500)
    args = ap.parse_args()
    args.on = args.on or args.spots // 2

    torch.set_num_threads(1)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    rng = np.random.RandomState(args.seed)
    env, eval_env = ReacherTargets(args.spots, args.on, args.seed), ReacherTargets(args.spots, args.on, args.seed)
    agent = Agent(args.arm, args.spots, tuple(args.hidden), args.gamma, args.lr, args.gate_lr, args.gate_bias,
                  args.rule, args.seed, optimizer=args.optimizer)
    replay = Replay(args.buffer_size, N_ARM + args.spots, args.spots, rng)

    run_dir = os.path.join(args.out, f"{args.arm}_seed{args.seed}")
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump({**vars(args), "hidden_used": agent.hidden, "used_parameters": agent.heads.used_parameters()},
                  f, indent=1)
    with open(os.path.join(run_dir, "eval.csv"), "w", newline="") as f:
        csv.writer(f).writerow(COLUMNS)

    start_rng, eval_rng = np.random.RandomState(args.seed + 1000), np.random.RandomState(1234)
    eval_starts = [eval_env.draw_start(eval_rng) for _ in range(args.eval_episodes)]
    state, ep_steps, start = env.reset(env.draw_start(start_rng)), 0, time.time()
    for step in range(1, args.total_steps + 1):
        epsilon = 1.0
        if args.rule == "control":
            frac = min(1.0, step / (args.exploration_fraction * args.total_steps))
            epsilon = args.start_e + frac * (args.end_e - args.start_e)
        action = int(rng.randint(N_ACTIONS)) if rng.rand() < epsilon else agent.act(state)
        next_state, head_reward, _, term = env.step(action)
        replay.add(state, action, head_reward, next_state, term)
        state, ep_steps = next_state, ep_steps + 1
        if term or ep_steps >= MAX_STEPS:
            state, ep_steps = env.reset(env.draw_start(start_rng)), 0
        if step >= args.learning_starts:
            if step % args.train_frequency == 0:
                agent.learn(*replay.sample(args.batch_size))
            if step % args.target_frequency == 0:
                agent.sync_target()
        if step % args.eval_every == 0:
            row = evaluate(eval_env, agent, eval_starts)
            with open(os.path.join(run_dir, "eval.csv"), "a", newline="") as f:
                csv.writer(f).writerow([step] + row + [round(time.time() - start, 1)])
            if step % (10 * args.eval_every) == 0 or step == args.total_steps:
                print(f"step {step}: collected {row[0]:.2f} of {args.on}  steps {row[1]:.0f}  finished {row[2]:.2f}  "
                      f"w_on {row[3]:.2f}  w_off {row[4]:.2f}  {time.time() - start:.0f}s", flush=True)
    torch.save(agent.state_dict(), os.path.join(run_dir, "model.pt"))
    print("done", flush=True)


if __name__ == "__main__":
    main()
