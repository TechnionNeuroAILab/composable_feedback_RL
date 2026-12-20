"""Partial-observation heads on two MO-Gymnasium tasks, with one head per reward: Minecart and MO-LunarLander.

Both environment classes are the MO-Gymnasium files themselves, loaded unmodified from the conda env `mo_tasks`.
This script runs in `cleanrl_dqn_repro`, which has Box2D (MO-LunarLander there sits on the LunarLander of
gymnasium 0.29.1, whose step is the same as the one in the MO-Gymnasium file apart from the reward vector).

Minecart (--task minecart). A cart starts at its base in a corner of a square field with 5 mines. It turns,
accelerates, brakes and mines (6 actions); a mine gives a random amount of two kinds of ore, and the cart holds 1.5
in all. Coming back to the base ends the episode and pays the ore on board. Every step costs fuel (more when
accelerating or mining). Observation (7): position (2), speed, sin and cos of the heading, cargo of ore 1, of ore 2.
The environment's 3 rewards are ore 1 delivered, ore 2 delivered and fuel; the task reward is their sum.
--fuel-weight 0 is the task without the fuel cost (the fuel head then learns a reward of 0).
  heads: ore 1   sees the cart (position, speed, heading) and the cargo of ore 1; learns ore 1 delivered
         ore 2   sees the cart and the cargo of ore 2; learns ore 2 delivered
         fuel    sees the cart; learns the fuel cost

LunarLander (--task lunarlander). Land a craft between two flags with a main engine and two side engines
(4 actions). Observation (8): x, y, the two speeds, angle, angular speed, left and right leg on the ground.
The environment's 4 rewards are the landing result (+100 landed, -100 crashed or out of the screen), the approach
(the change of LunarLander's shaping term: closer, slower, more upright, legs down), 1 per step of main engine and
1 per step of side engine. The heads learn them with LunarLander's own weights 1, 1, 0.3, 0.03; the task reward is
their sum. The score that is reported is the return of the ordinary LunarLander (it differs from that sum only in
the last step of an episode, where LunarLander drops the approach and fuel terms).
  heads: landing        sees all 8 numbers (the result depends on all of them)
         approach       sees all 8 numbers (so does the shaping term)
         main engine    sees height, vertical speed and the two legs
         side engines   sees x, horizontal speed, angle and angular speed

Methods (--arm), as in the other tasks; the weights are used for the action only:
  dqn   one network that sees everything and learns the task reward; sized to have as many weights as all heads
  sum   plain sum of the heads (HRA+1)
  A     confidence coefficients: margin_k = max_a Q_k - mean_a Q_k,  w_k = margin_k / max_j margin_j
  B     learned gate on each head's own view, w_k = sigmoid(u_k . o_k + c_k), fitted to the task reward with the
        heads held fixed; it starts open (0.98)
Learning rule: own play. Epsilon-greedy data; a* = argmax_a sum_k w_k(s') Q_k(s', a), target_k = r_k + gamma *
Q_k(s', a*). The defaults are the one setting of the other tasks: discount 0.85, learning rate 0.0005, Adam, batch
size 32, an update every 4 steps, target network copied every 500 steps, gate learning rate 0.01.

An episode lasts at most 1000 steps (the limit of both environments). Every --eval-every steps the greedy policy
plays --eval-episodes episodes that are the same at every evaluation and for every method and seed (LunarLander:
fixed episode seeds; Minecart: the amounts the mines give are drawn from a fixed seed).
Output: <out>/<arm>_seed<k>/eval.csv with the return, the steps, the share of successful episodes (LunarLander:
landed; Minecart: some ore delivered), the return of every head (r_...) and its mean weight (w_...); config.json;
model.pt.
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
from reacher_targets import Gate, Replay, make_optimizer, n_weights

MO_ENVS = os.environ.get("MO_ENVS", os.path.expanduser(
    "~/miniconda3/envs/mo_tasks/lib/python3.11/site-packages/mo_gymnasium/envs"))
ARMS = ("dqn", "sum", "A", "B")
MAX_STEPS = 1000
EVAL_SEED = 1234


def load_class(path, name):
    """A class from an MO-Gymnasium file itself."""
    file = os.path.join(MO_ENVS, path)
    spec = importlib.util.spec_from_file_location(name.lower() + "_file", file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return getattr(module, name)


class MinecartTask:
    heads = ("ore1", "ore2", "fuel")
    n_features, n_actions = 7, 6
    inputs = [[0, 1, 2, 3, 4, 5], [0, 1, 2, 3, 4, 6], [0, 1, 2, 3, 4]]

    def __init__(self, seed=0, fuel_weight=1.0):
        self.fuel_weight = fuel_weight
        self.env = load_class("minecart/minecart.py", "Minecart")()
        self.rng = np.random.RandomState(seed)             # the amounts the mines give are drawn from here
        for mine in self.env.mines:
            for dist in mine.distributions:
                dist.random_state = self.rng

    def reset(self, seed=None):
        if seed is not None:
            self.rng.seed(seed)
        return self.env.reset()[0]

    def step(self, action):
        """Returns next state, reward of every head, the reward that is scored, terminated, success."""
        obs, vector, terminated, _, _ = self.env.step(int(action))
        vector = vector.astype(np.float32)
        vector[2] *= self.fuel_weight
        return obs, vector, float(vector.sum()), bool(terminated), bool(vector[:2].sum() > 0)


class LunarLanderTask:
    heads = ("landing", "approach", "main", "side")
    n_features, n_actions = 8, 4
    inputs = [list(range(8)), list(range(8)), [1, 3, 6, 7], [0, 2, 4, 5]]
    weights = np.array([1.0, 1.0, 0.3, 0.03], np.float32)   # LunarLander's own weights of the four parts

    def __init__(self, seed=0):
        self.env = load_class("lunar_lander/lunar_lander.py", "MOLunarLander")()
        self.first_seed = seed

    def reset(self, seed=None):
        if seed is None and self.first_seed is not None:    # the first episode seeds the environment
            seed, self.first_seed = self.first_seed, None
        return self.env.reset(seed=seed)[0]

    def step(self, action):
        obs, vector, terminated, _, info = self.env.step(int(action))
        head_reward = vector.astype(np.float32) * self.weights
        return obs, head_reward, float(info["original_reward"]), bool(terminated), bool(vector[0] > 0)


TASKS = {"minecart": MinecartTask, "lunarlander": LunarLanderTask}


def single_hidden(n_features, inputs, hidden, n_actions):
    """Width of the single network's hidden layers that brings it closest to the weights of all the heads."""
    goal = sum(n_weights(len(ix), hidden, n_actions) for ix in inputs)
    width = min(range(8, 600), key=lambda h: abs(n_weights(n_features, [h] * len(hidden), n_actions) - goal))
    return [width] * len(hidden)


class Agent:
    def __init__(self, arm, n_features, inputs, n_actions, hidden=(32, 32), gamma=0.85, lr=5e-4, gate_lr=1e-2,
                 gate_bias=4.0, seed=0, optimizer="adam"):
        assert arm in ARMS
        self.arm, self.gamma, self.single = arm, gamma, arm == "dqn"
        if self.single:
            inputs, hidden = [list(range(n_features))], single_hidden(n_features, inputs, hidden, n_actions)
        self.inputs, self.hidden = [list(ix) for ix in inputs], list(hidden)
        gen = torch.Generator().manual_seed(seed)
        self.heads = Heads(n_features, self.inputs, self.hidden, n_actions, gen)
        self.target = copy.deepcopy(self.heads)
        self.opt = make_optimizer(optimizer, self.heads.parameters(), lr)
        self.gate = self.target_gate = self.opt_gate = None
        if arm == "B":
            self.gate = Gate(self.heads.mask, gate_bias)
            self.target_gate = copy.deepcopy(self.gate)
            self.opt_gate = make_optimizer(optimizer, self.gate.parameters(), gate_lr)

    def weights(self, q, x, target=False):
        """One weight per head, (B, K), for the Q-vectors q (B, K, A) at the states x. No gradient reaches q."""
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
        a_star = (w2.unsqueeze(-1) * q2).sum(1).argmax(1)                      # the action the agent takes
        v2 = q2.gather(2, a_star.view(-1, 1, 1).expand(-1, q2.shape[1], 1)).squeeze(-1)
        return reward + self.gamma * (1.0 - term).unsqueeze(-1) * v2, (w2 * v2).sum(1)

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
            # the gate is fitted to the task reward through the weighted sum; the heads' Q-values are constants here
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


def evaluate_one(env, agent, seed):
    """One greedy episode: return, steps, success, the return of every head, the mean weight of every head."""
    k = len(env.heads)
    state, ret, steps, term, success = env.reset(seed), 0.0, 0, False, False
    head_return, w_sum = np.zeros(k), np.zeros(k)
    while not term and steps < MAX_STEPS:
        action, w = agent.act(state, with_weights=True)
        if len(w) == k:
            w_sum += w
        state, head_reward, reward, term, ok = env.step(action)
        ret, steps, success, head_return = ret + reward, steps + 1, success or ok, head_return + head_reward
    return [ret, steps, float(success)] + list(head_return) + list(w_sum / steps)


def evaluate(env, agent, episodes):
    return list(np.mean([evaluate_one(env, agent, EVAL_SEED + i) for i in range(episodes)], 0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=sorted(TASKS))
    ap.add_argument("--arm", required=True, choices=ARMS)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", required=True)
    ap.add_argument("--total-steps", type=int, default=300_000)
    ap.add_argument("--eval-every", type=int, default=5000)
    ap.add_argument("--eval-episodes", type=int, default=10)
    ap.add_argument("--hidden", type=int, nargs="+", default=[32, 32], help="per head; the single network is sized to match")
    ap.add_argument("--gamma", type=float, default=0.85)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--gate-lr", type=float, default=1e-2)
    ap.add_argument("--gate-bias", type=float, default=4.0)
    ap.add_argument("--start-e", type=float, default=1.0)
    ap.add_argument("--end-e", type=float, default=0.05)
    ap.add_argument("--exploration-fraction", type=float, default=0.5)
    ap.add_argument("--optimizer", choices=("adam", "rmsprop"), default="adam")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--buffer-size", type=int, default=10_000)
    ap.add_argument("--learning-starts", type=int, default=1000)
    ap.add_argument("--train-frequency", type=int, default=4)
    ap.add_argument("--target-frequency", type=int, default=500)
    ap.add_argument("--fuel-weight", type=float, default=1.0, help="Minecart: weight of the fuel cost in the reward")
    args = ap.parse_args()

    torch.set_num_threads(1)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    rng = np.random.RandomState(args.seed)
    options = {"fuel_weight": args.fuel_weight} if args.task == "minecart" else {}
    env, eval_env = TASKS[args.task](args.seed, **options), TASKS[args.task](args.seed, **options)
    agent = Agent(args.arm, env.n_features, env.inputs, env.n_actions, tuple(args.hidden), args.gamma, args.lr,
                  args.gate_lr, args.gate_bias, args.seed, args.optimizer)
    replay = Replay(args.buffer_size, env.n_features, len(env.heads), rng)

    run_dir = os.path.join(args.out, f"{args.arm}_seed{args.seed}")
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump({**vars(args), "heads": env.heads, "inputs": agent.inputs, "hidden_used": agent.hidden,
                   "used_parameters": agent.heads.used_parameters()}, f, indent=1)
    columns = (["step", "return", "steps", "success"] + [f"r_{h}" for h in env.heads]
               + [f"w_{h}" for h in env.heads] + ["seconds"])
    with open(os.path.join(run_dir, "eval.csv"), "w", newline="") as f:
        csv.writer(f).writerow(columns)

    state, ep_steps, start = env.reset(), 0, time.time()
    for step in range(1, args.total_steps + 1):
        frac = min(1.0, step / (args.exploration_fraction * args.total_steps))
        epsilon = args.start_e + frac * (args.end_e - args.start_e)
        action = int(rng.randint(env.n_actions)) if rng.rand() < epsilon else agent.act(state)
        next_state, head_reward, _, term, _ = env.step(action)
        replay.add(state, action, head_reward, next_state, term)
        state, ep_steps = next_state, ep_steps + 1
        if term or ep_steps >= MAX_STEPS:
            state, ep_steps = env.reset(), 0
        if step >= args.learning_starts:
            if step % args.train_frequency == 0:
                agent.learn(*replay.sample(args.batch_size))
            if step % args.target_frequency == 0:
                agent.sync_target()
        if step % args.eval_every == 0:
            row = evaluate(eval_env, agent, args.eval_episodes)
            with open(os.path.join(run_dir, "eval.csv"), "a", newline="") as f:
                csv.writer(f).writerow([step] + row + [round(time.time() - start, 1)])
            if step % (10 * args.eval_every) == 0 or step == args.total_steps:
                print(f"step {step}: return {row[0]:.2f}  steps {row[1]:.0f}  success {row[2]:.2f}  "
                      f"{time.time() - start:.0f}s", flush=True)
    torch.save(agent.state_dict(), os.path.join(run_dir, "model.pt"))
    print("done", flush=True)


if __name__ == "__main__":
    main()
