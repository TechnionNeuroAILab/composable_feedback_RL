"""Train partial-observation heads on the fruit-collection task.

The loop follows the released HRA code (dqn/experiment.py, dqn/train.py, dqn/config.yaml): data from a uniformly
random policy, replay of 10,000 transitions, one minibatch of 32 every 4 steps once 1,000 transitions are stored,
and after every 10 training episodes a greedy evaluation whose mean number of steps is logged.
The environment is the authors' file, imported unmodified. As in their code its random stream is always seeded
with 1234, so every run and every arm sees the same sequence of fruit placements and start positions.

Arms (--arm):
  sum           HRA+1 (port check against the Keras runs in code/code_reproduction/hra/results)
  oracle        fruit bit as the weight, action choice only
  oracle_learn  fruit bit as the weight, action choice and learning (HRA+2 with a network)
  A, A_learn    confidence coefficients from the heads' own Q-values
  B, B_learn    learned gate on each head's own partial observation
  dqn           one network that sees the position and every bit and learns the total reward; it has the hidden
                units of all heads together (250). With --rule control it is an ordinary DQN on its own play; with
                --rule random it learns the value of random play from random play, as the heads do; with
                --rule control_random it is the paper's DQN (random play, maximum over the next actions).

--rule control switches to the learning rule of the bike code: epsilon-greedy data (epsilon from --start-e to --end-e
over the first --exploration-fraction of the run) and heads that evaluate the action the agent takes (agent.py).
Greedy episodes are short, so the budget is then counted in steps: an "epoch" is eps-per-epoch x episode-max-len
(3000) training steps, and the run has the same number of epochs as the random rule. The column `episode` of
steps.csv keeps counting 10 per epoch, so curves of the two rules line up by training steps.

--rule control_random keeps the heads of --rule control (they evaluate the action the agent takes) but the data comes
from the uniformly random policy, as in the paper. It separates the two parts of the bike's rule: data and target.

--n-options / --n-fruits change how many cells can hold a fruit (= heads) and how many fruits an episode has
(fruit_variants.py); the defaults 10 / 5 are the paper's task and use the authors' class directly.
"""
import argparse
import csv
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
HRA_DIR = os.path.join(HERE, "..", "code_reproduction", "hra")
sys.path.insert(0, HRA_DIR)
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

from environment.fruit_collection import FruitCollectionMini  # noqa: E402  (authors' environment, unmodified)

from agent import N_POS, Agent  # noqa: E402
from fruit_variants import FruitCollectionMiniK  # noqa: E402

ARMS = {
    "sum": dict(weights="sum", gate_learning=False),
    "oracle": dict(weights="oracle", gate_learning=False),
    "oracle_learn": dict(weights="oracle", gate_learning=True),
    "A": dict(weights="A", gate_learning=False),
    "A_learn": dict(weights="A", gate_learning=True),
    "B": dict(weights="B", gate_learning=False),
    "B_learn": dict(weights="B", gate_learning=True),
    "dqn": dict(weights="sum", gate_learning=False, single=True),
}


class Replay:
    def __init__(self, capacity, n_heads, rng):
        self.capacity, self.rng, self.size, self.ptr = capacity, rng, 0, 0
        self.pos = np.zeros(capacity, dtype=np.int64)
        self.fruit = np.zeros((capacity, n_heads), dtype=np.float32)
        self.pos2 = np.zeros(capacity, dtype=np.int64)
        self.fruit2 = np.zeros((capacity, n_heads), dtype=np.float32)
        self.action = np.zeros(capacity, dtype=np.int64)
        self.reward = np.zeros((capacity, n_heads), dtype=np.float32)
        self.term = np.zeros(capacity, dtype=np.float32)

    def add(self, state, action, head_reward, next_state, term):
        i = self.ptr
        self.pos[i], self.fruit[i] = np.argmax(state[:N_POS]), state[N_POS:]
        self.pos2[i], self.fruit2[i] = np.argmax(next_state[:N_POS]), next_state[N_POS:]
        self.action[i], self.reward[i], self.term[i] = action, head_reward, float(term)
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, n):
        idx = self.rng.randint(0, self.size, size=n)
        return tuple(torch.from_numpy(x[idx]) for x in
                     (self.pos, self.fruit, self.action, self.reward, self.pos2, self.fruit2, self.term))


def train_episode(env, agent, replay, rng, args, epsilon=None):
    """epsilon None: uniformly random behaviour policy (the paper). Otherwise a function step -> epsilon."""
    env.reset()
    state, steps, term = env.get_state(), 0, False
    while not term:
        steps += 1
        if epsilon is None or rng.rand() < epsilon(steps):
            action = int(rng.randint(env.nb_actions))
        else:
            action = agent.act(state)
        next_state, _, game_over, info = env.step(action)
        replay.add(state, action, info["head_reward"], next_state, game_over)
        state, term = next_state, game_over
        if replay.size >= args.replay_min and steps % args.learning_frequency == 0:
            agent.learn(replay.sample(args.minibatch))
        if steps >= args.episode_max_len:
            term = True
    return steps


def eval_episode(env, agent, args, stats):
    env.reset()
    state, steps, score, term = env.get_state(), 0, 0.0, False
    while not term:
        steps += 1
        q, w = agent.q_and_weights(state)
        if agent.single:                                   # one network: no heads, so no weight statistics
            state, reward, term, _ = env.step(int(np.argmax(q[0])))
            score += reward
            term = term or steps >= args.episode_max_len
            continue
        present = state[N_POS:] > 0
        margin = q.max(1) - q.mean(1)
        stats["w_on"] += w[present].sum()
        stats["w_off"] += w[~present].sum()
        stats["m_on"] += margin[present].sum()
        stats["m_off"] += margin[~present].sum()
        stats["n_on"] += present.sum()
        stats["n_off"] += (~present).sum()
        state, reward, term, _ = env.step(int(np.argmax((w[:, None] * q).sum(0))))
        score += reward
        if steps >= args.episode_max_len:
            term = True
    return steps, score


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=sorted(ARMS))
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", required=True)
    ap.add_argument("--total-eps", type=int, default=5000)
    ap.add_argument("--eps-per-epoch", type=int, default=10)
    ap.add_argument("--eps-per-test", type=int, default=100)
    ap.add_argument("--episode-max-len", type=int, default=300)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--gate-lr", type=float, default=1e-2, help="option B: learning rate of the gate")
    ap.add_argument("--k-min", type=float, default=0.0, help="option A: lowest weight; 1 gives the plain sum")
    ap.add_argument("--gate-bias", type=float, default=4.0, help="option B: initial bias of the gate")
    ap.add_argument("--num-units", type=int, default=250, help="hidden units in total, split over the heads")
    ap.add_argument("--hidden-per-head", type=int, default=0, help="if > 0: hidden units of every head (overrides --num-units)")
    ap.add_argument("--rule", choices=("random", "control", "control_random"), default="random")
    ap.add_argument("--start-e", type=float, default=1.0)
    ap.add_argument("--end-e", type=float, default=0.05)
    ap.add_argument("--exploration-fraction", type=float, default=0.5)
    ap.add_argument("--n-options", type=int, default=10, help="board cells that can hold a fruit = heads (paper: 10)")
    ap.add_argument("--n-fruits", type=int, default=5, help="fruits placed per episode (paper: 5)")
    ap.add_argument("--optimizer", choices=("rmsprop", "adam"), default="rmsprop",
                    help="rmsprop: the released HRA code. adam: the optimiser of the arm and bike code")
    ap.add_argument("--minibatch", type=int, default=32)
    ap.add_argument("--replay-max", type=int, default=10000)
    ap.add_argument("--replay-min", type=int, default=1000)
    ap.add_argument("--learning-frequency", type=int, default=4)
    ap.add_argument("--update-freq", type=int, default=100)
    args = ap.parse_args()

    torch.set_num_threads(1)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    rng = np.random.RandomState(args.seed)
    if (args.n_options, args.n_fruits) == (10, 5):
        env = FruitCollectionMini(rendering=False, game_length=args.episode_max_len, state_mode="mini")
    else:
        env = FruitCollectionMiniK(args.n_options, args.n_fruits, rendering=False, game_length=args.episode_max_len,
                                   state_mode="mini")
    n_heads = len(env.possible_fruits)
    per_head = args.hidden_per_head or args.num_units // n_heads
    agent = Agent(n_heads=n_heads, n_hidden=per_head * n_heads if args.arm == "dqn" else per_head,
                  n_actions=env.nb_actions, gamma=args.gamma,
                  lr=args.lr, gate_lr=args.gate_lr, k_min=args.k_min, gate_bias=args.gate_bias,
                  minibatch=args.minibatch, update_freq=args.update_freq, seed=args.seed,
                  rule="random" if args.rule == "random" else "control", optimizer=args.optimizer,
                  **ARMS[args.arm])
    replay = Replay(args.replay_max, n_heads, rng)

    run_dir = os.path.join(args.out, f"{args.arm}_seed{args.seed}")
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump(vars(args), f, indent=1)
    fields = ["episode", "steps", "score", "train_steps", "w_on", "w_off", "margin_on", "margin_off", "seconds"]
    with open(os.path.join(run_dir, "steps.csv"), "w", newline="") as f:
        csv.writer(f).writerow(fields)

    episode, train_steps, start = 0, 0, time.time()
    while episode < args.total_eps:
        if args.rule in ("random", "control_random"):
            for _ in range(args.eps_per_epoch):
                train_steps += train_episode(env, agent, replay, rng, args)
        else:
            total = args.total_eps * args.episode_max_len
            epoch_end = train_steps + args.eps_per_epoch * args.episode_max_len
            while train_steps < epoch_end:
                done = train_steps

                def epsilon(step_in_episode):
                    frac = min(1.0, (done + step_in_episode) / (args.exploration_fraction * total))
                    return args.start_e + frac * (args.end_e - args.start_e)

                train_steps += train_episode(env, agent, replay, rng, args, epsilon)
        episode += args.eps_per_epoch
        stats = dict(w_on=0.0, w_off=0.0, m_on=0.0, m_off=0.0, n_on=0, n_off=0)
        results = [eval_episode(env, agent, args, stats) for _ in range(args.eps_per_test)]
        row = [episode, np.mean([r[0] for r in results]), np.mean([r[1] for r in results]), train_steps,
               stats["w_on"] / max(stats["n_on"], 1), stats["w_off"] / max(stats["n_off"], 1),
               stats["m_on"] / max(stats["n_on"], 1), stats["m_off"] / max(stats["n_off"], 1),
               round(time.time() - start, 1)]
        with open(os.path.join(run_dir, "steps.csv"), "a", newline="") as f:
            csv.writer(f).writerow(row)
        if episode % (10 * args.eps_per_epoch) == 0:
            print(f"episode {episode}: steps {row[1]:.1f}  w_on {row[4]:.2f}  w_off {row[5]:.2f}  "
                  f"{row[-1]:.0f}s", flush=True)
    torch.save(agent.state_dict(), os.path.join(run_dir, "model.pt"))
    print("done", flush=True)


if __name__ == "__main__":
    main()
