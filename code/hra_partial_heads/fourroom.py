"""Partial-observation heads on Four-room (MO-Gymnasium `four-room-v0`, the environment imported unmodified).

The task. A 13 x 13 map of four rooms. The agent starts bottom-left and moves left / up / right / down. 12 items lie
at fixed cells; stepping on one collects it (+1). Stepping on the goal cell (top-right) ends the episode and gives +1
in each of the environment's 3 reward components. Here the task reward is the sum of the 3 components: +1 per item,
+3 at the goal, best return 15. An episode lasts at most 200 steps (the environment's limit). Nothing is random.
The observation is the position and 12 bits "item k collected".

Heads (the fruit agent of agent.py, with a 169-cell board):
  12 item heads   head k sees [position (one-hot), bit "item k still there"] and learns +1 when item k is collected.
  1 goal head     sees the position (its bit is always 1) and learns +3 at the goal.
The head rewards sum to the task reward at every step (test_fourroom.py).

Arms (--arm): the weight functions of agent.py, used for the action only.
  sum      plain sum of the heads (HRA+1)
  oracle   hand-coded: the bit "still there" as the weight
  A        confidence coefficients from each head's own Q-values
  B        learned gate on each head's own view
  dqn      one network that sees the position and all 12 bits (and the constant bit of the goal head) and learns
           the task reward (ordinary DQN, always with --rule control). It has as many hidden units as all heads
           together.

Learning rules (--rule), as in train.py:
  random          data from a uniformly random policy; every head evaluates that random policy (the HRA paper).
  control         epsilon-greedy data; every head evaluates the action the agent takes (the bike's rule).
  control_random  the target of control with random-policy data.

Fruit-style version (--items K --random-start): the map, the moves and the rewards stay the environment's own, only
the state an episode starts from changes. A random K of the 12 items are there (the others start as "collected") and
the agent starts at a random free cell (not a wall, the goal or an item cell). Best return K + 3. This is what the
fruit task has: episodes differ, so one route is not enough. Evaluation then runs --eval-episodes greedy episodes
from a fixed list of starting states (drawn once with seed 1234), the same list for every arm, seed and time.

Collect-only version (--collect-only, a control): the goal pays nothing, so the task reward is the items alone,
and an episode also ends when every item that was there is collected. The goal cell still ends the episode, as in
the environment. The goal head stays in the network with its bit at 0 and a reward of 0, like a fruit head whose
fruit is never there. With --items 6 --random-start this is the fruit task on the Four-room map; best return 6.

The budget is counted in training steps. Every --eval-every steps one greedy episode is run (the environment and
the greedy policy are deterministic, so one episode is exact).
Output: <out>/<arm>_seed<k>/eval.csv with return, items collected, goal reached, steps, the mean weight of the
heads whose item is still there (w_on), of those whose item is collected (w_off) and of the goal head, and the
share of episodes in which every item was collected (all_collected).
"""
import argparse
import csv
import json
import os
import random
import time

import mo_gymnasium as mo
import numpy as np
import torch

from agent import Agent

SIZE, N_POS, N_ITEMS, N_HEADS, N_ACTIONS, MAX_STEPS = 13, 169, 12, 13, 4, 200
ARMS = ("sum", "oracle", "A", "B", "dqn")


class FourRoomHeads:
    """The environment with the state and the rewards laid out for the heads."""

    def __init__(self, collect_only=False):
        self.collect_only, self.at_goal = collect_only, False
        self.env = mo.make("four-room-v0").unwrapped        # the 200-step limit is applied by the loops below
        assert len(self.env.shape_ids) == N_ITEMS and self.env.maze.shape == (SIZE, SIZE)
        self.obs = None
        taken = set(self.env.occupied) | set(self.env.shape_ids) | {self.env.goal}
        self.free_cells = [(r, c) for r in range(SIZE) for c in range(SIZE) if (r, c) not in taken]

    def reset(self, start=None):
        """start None: the environment's own start. Otherwise (cell, items there): see draw_start."""
        self.obs, _ = self.env.reset()
        if start is not None:
            cell, there = start
            self.env.state = (tuple(cell), tuple(0 if k in there else 1 for k in range(N_ITEMS)))
            self.obs = self.env.state_to_array(self.env.state)
        return self.state()

    def draw_start(self, rng, n_items, random_start):
        """A starting state of the fruit-style version: (cell, set of the items that are there)."""
        there = set(int(k) for k in rng.choice(N_ITEMS, size=n_items, replace=False))
        cell = self.free_cells[rng.randint(len(self.free_cells))] if random_start else self.env.initial[0]
        return cell, there

    def state(self):
        """[position one-hot (169), 12 bits 'item still there', 1 (the goal head's bit)]."""
        s = np.zeros(N_POS + N_HEADS, dtype=np.float32)
        s[int(self.obs[0]) * SIZE + int(self.obs[1])] = 1.0
        s[N_POS:N_POS + N_ITEMS] = 1.0 - self.obs[2:]
        s[-1] = 0.0 if self.collect_only else 1.0
        return s

    def step(self, action):
        """Returns next state, reward of every head (13), task reward, terminated."""
        obs2, vector, terminated, _, _ = self.env.step(int(action))
        head_reward = np.zeros(N_HEADS, dtype=np.float32)
        head_reward[:N_ITEMS] = obs2[2:] - self.obs[2:]      # the item collected in this step, if any
        self.obs, self.at_goal = obs2, bool(terminated)
        if self.collect_only:                                # the goal pays nothing; done when nothing is left
            done = bool(terminated) or obs2[2:].sum() == N_ITEMS
            return self.state(), head_reward, float(head_reward.sum()), bool(done)
        if terminated:
            head_reward[-1] = vector.sum()                   # the goal
        return self.state(), head_reward, float(vector.sum()), bool(terminated)


class Replay:
    def __init__(self, capacity, rng):
        self.capacity, self.rng, self.size, self.ptr = capacity, rng, 0, 0
        self.pos = np.zeros(capacity, dtype=np.int64)
        self.bits = np.zeros((capacity, N_HEADS), dtype=np.float32)
        self.pos2 = np.zeros(capacity, dtype=np.int64)
        self.bits2 = np.zeros((capacity, N_HEADS), dtype=np.float32)
        self.action = np.zeros(capacity, dtype=np.int64)
        self.reward = np.zeros((capacity, N_HEADS), dtype=np.float32)
        self.term = np.zeros(capacity, dtype=np.float32)

    def add(self, state, action, head_reward, next_state, term):
        i = self.ptr
        self.pos[i], self.bits[i] = np.argmax(state[:N_POS]), state[N_POS:]
        self.pos2[i], self.bits2[i] = np.argmax(next_state[:N_POS]), next_state[N_POS:]
        self.action[i], self.reward[i], self.term[i] = action, head_reward, float(term)
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, n):
        idx = self.rng.randint(0, self.size, size=n)
        return tuple(torch.from_numpy(x[idx]) for x in
                     (self.pos, self.bits, self.action, self.reward, self.pos2, self.bits2, self.term))


def evaluate(env, agent, starts=(None,)):
    """Greedy episodes from the given starting states; the mean of evaluate_one over them."""
    return list(np.mean([evaluate_one(env, agent, start) for start in starts], 0))


def evaluate_one(env, agent, start=None):
    """One greedy episode. Returns return, items collected, goal reached, steps, w_on, w_off, w_goal, all collected."""
    state, ret, steps, term = env.reset(start), 0.0, 0, False
    at_start = state[N_POS:N_POS + N_ITEMS].sum()
    w_on = w_off = w_goal = 0.0
    n_on = n_off = 0
    while not term and steps < MAX_STEPS:
        q, w = agent.q_and_weights(state)
        if len(w) == N_HEADS:
            there = state[N_POS:N_POS + N_ITEMS] > 0
            w_on, n_on = w_on + w[:N_ITEMS][there].sum(), n_on + there.sum()
            w_off, n_off = w_off + w[:N_ITEMS][~there].sum(), n_off + (~there).sum()
            w_goal += w[-1]
        state, _, reward, term = env.step(int(np.argmax((w[:, None] * q).sum(0))))
        ret, steps = ret + reward, steps + 1
    left = state[N_POS:N_POS + N_ITEMS].sum()
    return [ret, int(at_start - left), int(env.at_goal), steps, w_on / max(n_on, 1), w_off / max(n_off, 1),
            w_goal / steps, int(left == 0)]


def make_agent(args):
    single = args.arm == "dqn"
    return Agent(weights="sum" if single else args.arm, n_heads=N_HEADS,
                 n_hidden=args.hidden_per_head * N_HEADS if single else args.hidden_per_head, n_actions=N_ACTIONS,
                 gamma=args.gamma, lr=args.lr, gate_lr=args.gate_lr, gate_bias=args.gate_bias,
                 minibatch=args.minibatch, update_freq=args.update_freq, seed=args.seed,
                 rule="random" if args.rule == "random" else "control", n_pos=N_POS, single=single,
                 optimizer=getattr(args, "optimizer", "rmsprop"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=ARMS)
    ap.add_argument("--rule", choices=("random", "control", "control_random"), default="random")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", required=True)
    ap.add_argument("--total-steps", type=int, default=300_000)
    ap.add_argument("--eval-every", type=int, default=3000)
    ap.add_argument("--items", type=int, default=N_ITEMS, help="items there at the start of an episode (random subset)")
    ap.add_argument("--random-start", action="store_true", help="start at a random free cell")
    ap.add_argument("--eval-episodes", type=int, default=20, help="fruit-style version only")
    ap.add_argument("--collect-only", action="store_true", help="control: no goal reward, done when nothing is left")
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--gate-lr", type=float, default=1e-2)
    ap.add_argument("--gate-bias", type=float, default=4.0)
    ap.add_argument("--hidden-per-head", type=int, default=25)
    ap.add_argument("--start-e", type=float, default=1.0)
    ap.add_argument("--end-e", type=float, default=0.05)
    ap.add_argument("--exploration-fraction", type=float, default=0.5)
    ap.add_argument("--optimizer", choices=("rmsprop", "adam"), default="rmsprop",
                    help="rmsprop: the released HRA code. adam: the optimiser of the arm and bike code")
    ap.add_argument("--minibatch", type=int, default=32)
    ap.add_argument("--replay-max", type=int, default=10000)
    ap.add_argument("--replay-min", type=int, default=1000)
    ap.add_argument("--learning-frequency", type=int, default=4)
    ap.add_argument("--update-freq", type=int, default=100)
    args = ap.parse_args()
    assert args.arm != "dqn" or args.rule == "control", "the single network is an ordinary DQN: --rule control"

    torch.set_num_threads(1)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    rng = np.random.RandomState(args.seed)
    env, eval_env = FourRoomHeads(args.collect_only), FourRoomHeads(args.collect_only)
    agent = make_agent(args)
    replay = Replay(args.replay_max, rng)

    run_dir = os.path.join(args.out, f"{args.arm}_seed{args.seed}")
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump(vars(args), f, indent=1)
    with open(os.path.join(run_dir, "eval.csv"), "w", newline="") as f:
        csv.writer(f).writerow(["step", "return", "items", "goal", "steps", "w_on", "w_off", "w_goal", "all_collected",
                                "seconds"])

    fruit_style = args.items < N_ITEMS or args.random_start
    start_rng, eval_rng = np.random.RandomState(args.seed + 1000), np.random.RandomState(1234)
    eval_starts = (None,)
    if fruit_style:
        eval_starts = [eval_env.draw_start(eval_rng, args.items, args.random_start) for _ in range(args.eval_episodes)]

    def new_episode():
        return env.reset(env.draw_start(start_rng, args.items, args.random_start) if fruit_style else None)

    state, ep_steps, start = new_episode(), 0, time.time()
    for step in range(1, args.total_steps + 1):
        if args.rule == "control":
            frac = min(1.0, step / (args.exploration_fraction * args.total_steps))
            epsilon = args.start_e + frac * (args.end_e - args.start_e)
        else:
            epsilon = 1.0
        action = int(rng.randint(N_ACTIONS)) if rng.rand() < epsilon else agent.act(state)
        next_state, head_reward, _, term = env.step(action)
        replay.add(state, action, head_reward, next_state, term)
        state, ep_steps = next_state, ep_steps + 1
        if replay.size >= args.replay_min and step % args.learning_frequency == 0:
            agent.learn(replay.sample(args.minibatch))
        if term or ep_steps >= MAX_STEPS:
            state, ep_steps = new_episode(), 0
        if step % args.eval_every == 0:
            row = evaluate(eval_env, agent, eval_starts)
            with open(os.path.join(run_dir, "eval.csv"), "a", newline="") as f:
                csv.writer(f).writerow([step] + row + [round(time.time() - start, 1)])
            if step % (10 * args.eval_every) == 0:
                print(f"step {step}: return {row[0]:.2f}  items {row[1]:.2f}  goal {row[2]:.2f}  steps {row[3]:.0f}  "
                      f"w_on {row[4]:.2f}  w_off {row[5]:.2f}  {time.time() - start:.0f}s", flush=True)
    torch.save(agent.state_dict(), os.path.join(run_dir, "model.pt"))
    print("done", flush=True)


if __name__ == "__main__":
    main()
