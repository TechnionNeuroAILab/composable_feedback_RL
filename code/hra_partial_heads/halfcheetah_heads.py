"""Joint heads on HalfCheetah-v4 with discrete torques (each of the 6 joints: -1, 0 or +1).

Reward. The environment's reward is forward - 0.1 * sum_j torque_j^2. Here the forward reward and a joint's own
control cost are put on the same scale: each is divided by its standard deviation under a uniformly random policy,
measured once and then fixed (SIGMA_FWD, SIGMA_COST; --measure repeats the measurement). No mean is subtracted.
    r_j  = forward / SIGMA_FWD - cost_j / SIGMA_COST          cost_j = 0.1 * torque_j^2     (reward of joint head j)
    task = mean_j r_j = forward / SIGMA_FWD - mean_j cost_j / SIGMA_COST                    (reward of the task)
The task is HalfCheetah with a control-cost weight of 0.1 * SIGMA_FWD / (6 * SIGMA_COST) = 0.28 instead of 0.1.
Every run also reports the standard return (the environment's own reward).

Arms (--arm):
  joints           6 heads. Head j sees the torso (height, pitch, their velocities, forward velocity: 5 numbers) and its
                   own joint (angle, angular velocity) and learns r_j. Every head outputs Q-values for all 6 joints x 3
                   torques, so every head votes on every joint.
  single           one head, the whole observation, the task reward. An ordinary factored DQN: the reference.
  single_standard  one head, the whole observation, the environment's standard reward (what the rescaling changes).
  joints_standard  the 6 joint heads on the standard reward, split per joint: r_j = forward - 6 * cost_j, whose mean
                   over the heads is the standard reward (control: do joint heads learn to run at the usual cost?).

  joints_full      the joints arm, but every head sees the whole observation (17 numbers). Rewards, head sizes and
                   everything else are those of joints. Check: is the narrow view what stops the joint heads?
  joints_full_standard   the same for joints_standard.
  legs             2 heads, back leg and front leg. A head sees the torso and the 3 joints of its own leg (11 numbers)
                   and learns forward / SIGMA_FWD - (mean cost of its 3 joints) / SIGMA_COST; the mean of the two is
                   the task reward. Each head has 80 and 60 hidden units, so the two together have as many weights
                   as the single head. A wider partial view than joints: does it let the heads run?
  legs_standard    the same on the standard reward: r_leg = forward - 2 * (sum of the cost of its 3 joints).
  joints_own       the joints arm, but a head votes only on its own joint: head j has 3 outputs, the Q-values of the
                   3 torques of joint j, and joint j's torque is the argmax of head j alone. Head j learns
                       target_j = r_j + gamma * max_a Q_j^target(s')[a]
                   (the action taken at s' on its own joint; it no longer evaluates the other joints' torques).
                   Six independent learners, each with its own view, reward and joint. Check: do the joint heads
                   run once the heads that cannot see a joint no longer vote on it?
  joints_own_standard    the same on the standard reward split per joint (r_j = forward - 6 * cost_j).
  joints_own_taskcost    joints_own, but a head pays for its torque what the task charges for it, a sixth of the
                   above: r_j = forward / SIGMA_FWD - cost_j / (6 * SIGMA_COST). With own votes nobody else weighs
                   joint j's cost, so in joints_own the whole cost in r_j (6 times the task's) decides the torque.
                   Control: is that price what keeps the own-vote heads standing?
  joints_own_taskcost_standard   the same at the standard price: r_j = forward - cost_j.
  Informed votes (2026-12-15): a head votes only on joints it can see. The agent's torque for joint j is the argmax
  of the mean Q over the heads that vote on j; head k learns
      Q_k(s, a) = mean over its joints j of Q_k(s)[j, a_j],  target_k = r_k + gamma * mean_j Q_k^target(s')[j, a*_j].
  "Task's price": a head pays for a torque what the task charges (cost_j / (6 * SIGMA_COST), or cost_j on the standard
  reward), as in joints_own_taskcost. Each of these arms has a _standard twin.
  legview_own      6 heads. Head j sees the torso and its whole leg (11 numbers), decides joint j alone, and learns
                   forward minus the cost of joint j at the task's price.
  legs_own         2 leg heads. A head sees its leg, decides the 3 joints of its leg alone, and learns forward minus
                   the cost of its 3 joints at the task's price. (legs: the same heads, but each votes on all 6.)
  legview_legvote  6 heads. Head j sees its whole leg and votes on the 3 joints of its leg, so every joint has 3
                   informed voters. The reward is the one of joints, unchanged (forward / SIGMA_FWD - cost_j /
                   SIGMA_COST: forward and own cost on the same scale); the three voters share a joint's cost.
  single_legprice  one head on the rescaled reward with the price of a torque that legview_legvote ends up with
                   (a third of a joint's own cost = twice the task's). Control: is that price what slows it?
  full_own         6 heads. Head j sees everything, decides joint j alone, task's price. Reference: what own votes
                   cost when the view is not the limit.
  joints_A         the joints arm with weight function A (confidence coefficients), one weight per head and joint:
                   margin_kj = max_a Q_k[j, a] - mean_a Q_k[j, a],   w_kj = margin_kj / max_k' margin_k'j.
                   The head that is most decided about a joint counts fully for that joint. No parameters.
  joints_B         the joints arm with weight function B (learned gate), one weight per head and joint, on the head's
                   own view o_k (torso and own joint):   w_kj = sigmoid(u_kj . o_k + c_kj),   c_kj = 4 at the start
                   (weight 0.98: the plain mean). The gate is fitted to the task reward with the heads held fixed:
                       mean_kj w_kj(s) Q_k(s)[j, a_j]  ->  mean_k r_k + gamma * mean_kj w_kj(s') Q_k(s')[j, a*_j]
                   (target copies of the gate and the heads on the right). The heads never get this error; they
                   learn as in joints, with a* chosen by the weighted mean. With all weights 1 the gate's target
                   is the mean of the heads' targets. eval.csv then has two more columns: the mean weight of a
                   head on its own joint (w_own) and on the other five (w_other).

Acting: per joint, argmax over the 3 torques of mean_k w_kj Q_k[joint, torque] (all weights 1 except in joints_A
and joints_B).
Learning: epsilon-greedy data; every head evaluates the action the agent takes,
    a*_j = argmax of the combined target Q for joint j,      target_k = r_k + gamma * mean_j Q_k^target(s')[j, a*_j],
and Q_k(s, a) = mean_j Q_k(s)[j, a_j] (the factored form of the other HalfCheetah scripts in this project).
With all weights 1 the mean of the heads follows the ordinary factored DQN update on the task reward.
The episode never ends early; the 1000-step limit is not treated as an end (the target always bootstraps).
Settings follow code/code_reproduction/multi_benchmark/cleanrl_dqn_channels.py.

Output: <out>/<arm>_seed<k>/eval.csv (greedy episodes: task return, standard return, mean forward speed, share of
non-zero torques), train.csv (the same per training episode), config.json, model.pt.
"""
import argparse
import copy
import json
import os
import time

import gymnasium as gym
import numpy as np
import torch

from heads import Heads

ENV_ID = "HalfCheetah-v4"
ARMS = ("joints", "single", "single_standard", "joints_standard", "joints_A", "joints_B", "joints_full", "joints_full_standard",
        "legs", "legs_standard", "joints_own", "joints_own_standard", "joints_own_taskcost",
        "joints_own_taskcost_standard")
LEG_OF = [0, 0, 0, 1, 1, 1]              # joint -> leg
# informed votes: arm -> (view of a head, joints a head votes on, price of a torque in its reward)
VOTE_ARMS = {"legview_own": ("leg", "own", "task"), "legs_own": ("leg", "leg", "task"),
             "legview_legvote": ("leg", "leg", "own"), "full_own": ("full", "own", "task")}
ARMS += tuple(VOTE_ARMS) + tuple(a + "_standard" for a in VOTE_ARMS) + ("single_legprice",)
OWN_VOTE = ("joints_own", "joints_own_standard", "joints_own_taskcost", "joints_own_taskcost_standard")   # head j
#                                                                  outputs Q-values for joint j only
JOINTS = ("back thigh", "back shin", "back foot", "front thigh", "front shin", "front foot")
LEGS = {"back leg": [0, 1, 2], "front leg": [3, 4, 5]}
N_JOINTS, N_BINS, N_OBS = 6, 3, 17
TORSO = [0, 1, 8, 9, 10]            # height, pitch, forward velocity, vertical velocity, pitch velocity
SIGMA_FWD, SIGMA_COST = 0.78, 0.047   # sd per step under a uniformly random policy (5,000 steps, see --measure)
COST_WEIGHT = 0.1


def joint_inputs(j):
    return TORSO + [2 + j, 11 + j]   # joint angle, joint angular velocity


def leg_inputs(joints):
    return TORSO + [2 + j for j in joints] + [11 + j for j in joints]


def torques(action):
    return np.asarray(action, np.float32) - 1.0


def reward_parts(action, info):
    """Forward reward and the control cost of every joint (positive numbers), from one environment step."""
    return float(info["reward_run"]), COST_WEIGHT * torques(action) ** 2


def head_rewards(arm, forward, cost, standard):
    if arm == "single_legprice":
        return np.array([forward / SIGMA_FWD - 2 * cost.mean() / SIGMA_COST], np.float32)
    base = arm[:-len("_standard")] if arm.endswith("_standard") else arm
    if base in VOTE_ARMS:
        price = VOTE_ARMS[base][2]
        if base == "legs_own":                                 # a leg pays for its three joints
            cost = np.array([cost[j].sum() for j in LEGS.values()])
        if arm.endswith("_standard"):
            return (forward - (cost if price == "task" else N_JOINTS * cost)).astype(np.float32)
        return (forward / SIGMA_FWD - cost / (SIGMA_COST * (N_JOINTS if price == "task" else 1))).astype(np.float32)
    if arm == "single_standard":
        return np.array([standard], np.float32)
    if arm in ("joints_standard", "joints_full_standard", "joints_own_standard"):
        return (forward - N_JOINTS * cost).astype(np.float32)
    if arm == "joints_own_taskcost":
        return (forward / SIGMA_FWD - cost / (N_JOINTS * SIGMA_COST)).astype(np.float32)
    if arm == "joints_own_taskcost_standard":
        return (forward - cost).astype(np.float32)
    if arm == "legs_standard":
        return np.array([forward - 2 * cost[j].sum() for j in LEGS.values()], np.float32)
    if arm == "legs":
        return np.array([forward / SIGMA_FWD - cost[j].mean() / SIGMA_COST for j in LEGS.values()], np.float32)
    r = forward / SIGMA_FWD - cost / SIGMA_COST                # one per joint
    return r.astype(np.float32) if arm.startswith("joints") else np.array([r.mean()], np.float32)


def measure(n=5000, seed=0):
    env, rng = gym.make(ENV_ID), np.random.default_rng(seed)
    env.reset(seed=seed)
    fwd, cost = [], []
    for _ in range(n):
        a = rng.integers(0, N_BINS, N_JOINTS)
        _, _, term, trunc, info = env.step(torques(a))
        f, c = reward_parts(a, info)
        fwd.append(f)
        cost.append(c)
        if term or trunc:
            env.reset()
    return float(np.std(fwd)), float(np.std(np.array(cost)[:, 0]))


class JointGate(torch.nn.Module):
    """Weight function B for the joint heads: one logistic unit per head and joint, on the head's own inputs.
    forward: (B, n_features) -> (B, K, joints)."""

    def __init__(self, mask, init_bias=4.0):
        super().__init__()
        self.register_buffer("mask", mask.clone())                              # (K, n_features)
        self.u = torch.nn.Parameter(torch.zeros(mask.shape[0], N_JOINTS, mask.shape[1]))
        self.c = torch.nn.Parameter(torch.full((mask.shape[0], N_JOINTS), float(init_bias)))   # sigmoid(4) = 0.98

    def forward(self, x):
        return torch.sigmoid(torch.einsum("bd,kjd->bkj", x, self.u * self.mask.unsqueeze(1)) + self.c)


class Agent:
    def __init__(self, arm, hidden, gamma=0.99, lr=2.5e-4, seed=0, gate_lr=None, gate_bias=4.0):
        assert arm in ARMS
        self.arm, self.gamma, self.own = arm, gamma, arm in OWN_VOTE
        self.vote = None                       # informed votes: (K, joints), 1 where head k votes on joint j
        base = arm[:-len("_standard")] if arm.endswith("_standard") else arm
        if base in VOTE_ARMS:
            view, votes, _ = VOTE_ARMS[base]
            if base == "legs_own":
                self.names, self.inputs = list(LEGS), [leg_inputs(j) for j in LEGS.values()]
                self.vote = torch.tensor([[float(LEG_OF[j] == leg) for j in range(N_JOINTS)] for leg in range(2)])
            else:
                self.names = list(JOINTS)
                self.inputs = [list(range(N_OBS)) if view == "full" else leg_inputs(LEGS[list(LEGS)[LEG_OF[j]]])
                               for j in range(N_JOINTS)]
                self.vote = torch.tensor([[float(k == j if votes == "own" else LEG_OF[k] == LEG_OF[j])
                                           for j in range(N_JOINTS)] for k in range(N_JOINTS)])
        elif arm.startswith("joints"):
            full = arm in ("joints_full", "joints_full_standard")
            self.names = list(JOINTS)
            self.inputs = [list(range(N_OBS)) if full else joint_inputs(j) for j in range(N_JOINTS)]
        elif arm.startswith("legs"):
            self.names, self.inputs = list(LEGS), [leg_inputs(j) for j in LEGS.values()]
        else:
            self.names, self.inputs = ["all"], [list(range(N_OBS))]
        gen = torch.Generator().manual_seed(seed)
        self.heads = Heads(N_OBS, self.inputs, hidden, N_BINS if self.own else N_JOINTS * N_BINS, gen)
        self.target = copy.deepcopy(self.heads)
        self.opt = torch.optim.Adam(self.heads.parameters(), lr=lr)
        self.gate = None
        if arm == "joints_B":
            self.gate = JointGate(self.heads.mask, gate_bias)
            self.target_gate = copy.deepcopy(self.gate)
            self.opt_gate = torch.optim.Adam(self.gate.parameters(), lr=10 * lr if gate_lr is None else gate_lr)

    @staticmethod
    def branch(q):
        return q.view(q.shape[0], q.shape[1], N_JOINTS, N_BINS)            # (B, K, joints, torques)

    def weights(self, qb, x=None, target=False):
        """qb: (B, K, joints, torques). One weight per head and joint, (B, K, joints). x (the observations) and
        target (use the target copy of the gate) matter for joints_B only."""
        if self.gate is not None:
            with torch.no_grad():
                return (self.target_gate if target else self.gate)(x)
        if self.arm != "joints_A":
            return torch.ones(qb.shape[:3])
        margin = qb.max(-1).values - qb.mean(-1)
        top = margin.max(1, keepdim=True).values
        return torch.where(top > 0, margin / top.clamp_min(1e-12), torch.ones_like(margin))

    def combined(self, q, x=None, target=False):
        """(B, joints, torques). Without weights the plain mean is kept as it is: multiplying by ones first gives the
        same numbers up to rounding, which is enough for a run to take another course.
        With own votes q is already (B, joints, torques): head j is the only voice on joint j."""
        if self.own:
            return q
        qb = self.branch(q)
        if self.vote is not None:                                          # mean over the heads that vote on a joint
            return (qb * self.vote.view(1, -1, N_JOINTS, 1)).sum(1) / self.vote.sum(0).view(1, N_JOINTS, 1)
        if self.arm not in ("joints_A", "joints_B"):
            return qb.mean(1)
        return (self.weights(qb, x, target).unsqueeze(-1) * qb).mean(1)

    @torch.no_grad()
    def act(self, obs):
        x = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
        return self.combined(self.heads(x), x).argmax(-1)[0].numpy()

    def targets(self, reward, x2):
        """One target per head, (B, K)."""
        q_all = self.target(x2)
        if self.own:
            return reward + self.gamma * q_all.max(-1).values
        q2 = self.branch(q_all)
        a_star = self.combined(q_all, x2, target=True).argmax(-1)           # (B, joints): the action the agent takes
        idx = a_star.view(-1, 1, N_JOINTS, 1).expand(-1, q2.shape[1], -1, -1)
        if self.vote is not None:                                          # mean over the head's own joints
            return reward + self.gamma * (q2.gather(3, idx).squeeze(-1) * self.vote).sum(-1) / self.vote.sum(1)
        return reward + self.gamma * q2.gather(3, idx).squeeze(-1).mean(-1)

    def learn(self, x, action, reward, x2):
        if self.own:
            q_sa = self.heads(x).gather(2, action.unsqueeze(-1)).squeeze(-1)    # (B, K): Q_j of joint j's torque
        else:
            q = self.branch(self.heads(x))
            idx = action.view(-1, 1, N_JOINTS, 1).expand(-1, q.shape[1], -1, -1)
            if self.vote is not None:
                q_sa = (q.gather(3, idx).squeeze(-1) * self.vote).sum(-1) / self.vote.sum(1)
            else:
                q_sa = q.gather(3, idx).squeeze(-1).mean(-1)                    # (B, K)
        with torch.no_grad():
            target = self.targets(reward, x2)
        loss = ((target - q_sa) ** 2).sum(1).mean()
        self.opt.zero_grad()
        loss.backward()
        self.opt.step()
        if self.gate is not None:
            self.learn_gate(x, q.gather(3, idx).squeeze(-1).detach(), reward, x2)
        return float(loss.detach())

    def learn_gate(self, x, q_taken, reward, x2):
        """B: fit the weighted mean to the task reward. q_taken (B, K, joints) = Q_k(s)[j, a_j], constants here."""
        with torch.no_grad():
            q2 = self.branch(self.target(x2))
            w2 = self.target_gate(x2)
            a_star = (w2.unsqueeze(-1) * q2).mean(1).argmax(-1)                # the action the agent takes at s'
            v2 = q2.gather(3, a_star.view(-1, 1, N_JOINTS, 1).expand(-1, q2.shape[1], -1, -1)).squeeze(-1)
            target_tot = reward.mean(1) + self.gamma * (w2 * v2).mean((1, 2))
        q_tot = (self.gate(x) * q_taken).mean((1, 2))
        loss_gate = ((target_tot - q_tot) ** 2).mean()
        self.opt_gate.zero_grad()
        loss_gate.backward()
        self.opt_gate.step()
        return float(loss_gate.detach())

    def sync_target(self):
        self.target.load_state_dict(self.heads.state_dict())
        if self.gate is not None:
            self.target_gate.load_state_dict(self.gate.state_dict())


class Replay:
    def __init__(self, capacity, n_heads, rng):
        self.capacity, self.rng, self.size, self.ptr = capacity, rng, 0, 0
        self.x = np.zeros((capacity, N_OBS), np.float32)
        self.x2 = np.zeros((capacity, N_OBS), np.float32)
        self.action = np.zeros((capacity, N_JOINTS), np.int64)
        self.reward = np.zeros((capacity, n_heads), np.float32)

    def add(self, x, action, reward, x2):
        i = self.ptr
        self.x[i], self.action[i], self.reward[i], self.x2[i] = x, action, reward, x2
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, n):
        idx = self.rng.integers(0, self.size, size=n)
        return tuple(torch.from_numpy(a[idx]) for a in (self.x, self.action, self.reward, self.x2))


class Episode:
    """Sums of one episode: task return, standard return, forward reward, non-zero torques."""

    def __init__(self):
        self.task = self.standard = self.forward = self.used = 0.0
        self.steps = 0

    def add(self, action, standard, info):
        forward, cost = reward_parts(action, info)
        self.task += forward / SIGMA_FWD - cost.mean() / SIGMA_COST
        self.standard += float(standard)
        self.forward += forward
        self.used += float(np.mean(np.asarray(action) != 1))
        self.steps += 1
        return forward, cost

    def row(self):
        return f"{self.task},{self.standard},{self.forward / self.steps},{self.used / self.steps}"


COLUMNS = "task_return,standard_return,mean_forward_speed,torque_use"


def evaluate(agent, args):
    env, rows = gym.make(ENV_ID), []
    own = torch.eye(N_JOINTS, dtype=torch.bool)
    for i in range(args.eval_episodes):
        obs, _ = env.reset(seed=args.eval_seed0 + i)
        ep, done, w_own, w_other = Episode(), False, 0.0, 0.0
        while not done:
            if agent.gate is not None:                     # B: weight of a head on its own joint and on the others
                with torch.no_grad():
                    w = agent.gate(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0))[0]
                w_own, w_other = w_own + float(w[own].mean()), w_other + float(w[~own].mean())
            action = agent.act(obs)
            obs, r, term, trunc, info = env.step(torques(action))
            ep.add(action, r, info)
            done = term or trunc
        rows.append([float(v) for v in ep.row().split(",")]
                    + ([w_own / ep.steps, w_other / ep.steps] if agent.gate is not None else []))
    env.close()
    return np.mean(rows, 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=ARMS)
    ap.add_argument("--measure", action="store_true", help="print the two standard deviations and exit")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out")
    ap.add_argument("--total-steps", type=int, default=300_000)
    ap.add_argument("--hidden", type=int, nargs="+", default=None, help="default: 120 84 for one head, 64 48 per joint head, 80 60 per leg head")
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--lr", type=float, default=2.5e-4)
    ap.add_argument("--buffer-size", type=int, default=10_000)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--learning-starts", type=int, default=10_000)
    ap.add_argument("--train-frequency", type=int, default=10)
    ap.add_argument("--target-frequency", type=int, default=500)
    ap.add_argument("--start-e", type=float, default=1.0)
    ap.add_argument("--end-e", type=float, default=0.05)
    ap.add_argument("--exploration-fraction", type=float, default=0.5)
    ap.add_argument("--gate-lr", type=float, default=None, help="joints_B: learning rate of the gate (default 10 x --lr)")
    ap.add_argument("--gate-bias", type=float, default=4.0, help="joints_B: initial bias of the gate")
    ap.add_argument("--eval-every", type=int, default=25_000)
    ap.add_argument("--eval-episodes", type=int, default=3)
    ap.add_argument("--eval-seed0", type=int, default=5000)
    args = ap.parse_args()
    if args.measure:
        print("sd of the forward reward, sd of one joint's control cost:", measure())
        return
    assert args.arm and args.out, "--arm and --out are required"
    if args.hidden is None:
        args.hidden = [80, 60] if args.arm.startswith("legs") else [120, 84] if args.arm.startswith("single") else [64, 48]

    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    env = gym.make(ENV_ID)
    agent = Agent(args.arm, tuple(args.hidden), args.gamma, args.lr, args.seed, args.gate_lr, args.gate_bias)
    columns = COLUMNS + (",w_own,w_other" if agent.gate is not None else "")
    replay = Replay(args.buffer_size, len(agent.names), rng)

    run_dir = os.path.join(args.out, f"{args.arm}_seed{args.seed}")
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump({**vars(args), "heads": agent.names, "inputs": agent.inputs, "sigma_fwd": SIGMA_FWD,
                   "sigma_cost": SIGMA_COST, "used_parameters": agent.heads.used_parameters()}, f, indent=1)
    eval_file = open(os.path.join(run_dir, "eval.csv"), "w", buffering=1)
    eval_file.write("global_step," + columns + "\n")
    train_file = open(os.path.join(run_dir, "train.csv"), "w", buffering=1)
    train_file.write("global_step," + COLUMNS + "\n")

    obs, _ = env.reset(seed=args.seed)
    ep, start = Episode(), time.time()
    for step in range(args.total_steps + 1):
        if step > 0 and step % args.eval_every == 0:
            row = evaluate(agent, args)
            eval_file.write(f"{step}," + ",".join(str(v) for v in row) + "\n")
            print(f"step {step}: task return {row[0]:.0f}  standard return {row[1]:.0f}  speed {row[2]:.2f}  "
                  f"torque use {row[3]:.2f}  {time.time() - start:.0f}s", flush=True)
        if step == args.total_steps:
            break
        frac = min(1.0, step / (args.exploration_fraction * args.total_steps))
        epsilon = args.start_e + frac * (args.end_e - args.start_e)
        action = rng.integers(0, N_BINS, N_JOINTS) if rng.random() < epsilon else agent.act(obs)
        obs2, standard, terminated, truncated, info = env.step(torques(action))
        forward, cost = ep.add(action, standard, info)
        replay.add(obs, action, head_rewards(args.arm, forward, cost, float(standard)), obs2)
        obs = obs2
        if terminated or truncated:
            train_file.write(f"{step}," + ep.row() + "\n")
            obs, _ = env.reset()
            ep = Episode()
        if step > args.learning_starts:
            if step % args.train_frequency == 0:
                agent.learn(*replay.sample(args.batch_size))
            if step % args.target_frequency == 0:
                agent.sync_target()
    if agent.gate is not None:
        torch.save(agent.gate.state_dict(), os.path.join(run_dir, "gate.pt"))
    torch.save(agent.heads.state_dict(), os.path.join(run_dir, "model.pt"))
    print("done", flush=True)


if __name__ == "__main__":
    main()
