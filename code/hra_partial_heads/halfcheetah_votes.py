"""What do the trained HalfCheetah joint heads vote? (diagnostic for "why do the joint heads stand still")

    python halfcheetah_votes.py            # env cleanrl_dqn_repro; reads results/halfcheetah_short, prints one table

Every head gives 3 Q-values (torque -1, 0, +1) for every joint. For each joint the table compares its owner (the
head that sees this joint and pays for its torque) with the other five heads:
  strength of a vote   max - min of the 3 Q-values (for the other five: of the sum of their Q-values)
  'no torque'          share of states in which the preferred torque is 0
  agreement            how often two of the other five prefer the same torque (3 options, so chance is 0.33)
States: 3,000 steps of a cheetah that runs (the one-head agent of seed 1 with 10% random actions), so all arms are
asked about the same states. Mean over the 3 seeds of an arm.
"""
import json
import os

import gymnasium as gym
import numpy as np
import torch

import halfcheetah_heads as hh

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results", "halfcheetah_short")
ZERO = 1          # index of torque 0


def load(arm, seed):
    folder = os.path.join(RESULTS, f"{arm}_seed{seed}")
    agent = hh.Agent(arm, tuple(json.load(open(os.path.join(folder, "config.json")))["hidden"]), seed=seed)
    agent.heads.load_state_dict(torch.load(os.path.join(folder, "model.pt")))
    return agent


def states(agent, n=3000, epsilon=0.1, seed=0):
    env, rng = gym.make(hh.ENV_ID), np.random.default_rng(seed)
    obs, _ = env.reset(seed=seed)
    out = []
    for _ in range(n):
        action = rng.integers(0, hh.N_BINS, hh.N_JOINTS) if rng.random() < epsilon else agent.act(obs)
        obs, _, term, trunc, _ = env.step(hh.torques(action))
        out.append(obs)
        if term or trunc:
            obs, _ = env.reset()
    return torch.tensor(np.array(out), dtype=torch.float32)


def spread(q):
    return (q.max(-1).values - q.min(-1).values).mean(0).numpy()


def votes(arm, x):
    rows = []
    for seed in (0, 1, 2):
        agent = load(arm, seed)
        with torch.no_grad():
            q = agent.branch(agent.heads(x))                              # (B, 6 heads, 6 joints, 3 torques)
        own = torch.stack([q[:, j, j] for j in range(hh.N_JOINTS)], 1)    # the owner's Q-values for its joint
        others = q.sum(1) - own                                           # the other five, summed
        prefer = q.argmax(-1)
        agree = []
        for j in range(hh.N_JOINTS):
            p = prefer[:, [k for k in range(hh.N_JOINTS) if k != j], j]
            agree.append(np.mean([(p[:, a] == p[:, b]).float().mean().item() for a in range(5) for b in range(a + 1, 5)]))
        rows.append([spread(own).mean(), (own.argmax(-1) == ZERO).float().mean().item(), spread(others).mean(),
                     np.mean(agree), (others.argmax(-1) != ZERO).float().mean().item(),
                     ((own + others).argmax(-1) != ZERO).float().mean().item()])
    return np.mean(rows, 0)


def main():
    x = states(load("single", 1))
    names = ["owner: strength of its vote on its own joint", "owner: share of states it votes 'no torque'",
             "other five together: strength of their vote", "other five: agreement between two of them",
             "other five together: share of states they vote for a torque", "final choice: share of states with a torque"]
    arms = {"joints": "own joint only", "joints_full": "see everything"}
    table = {arm: votes(arm, x) for arm in arms}
    print("| | " + " | ".join(f"6 joint heads, {v}" for v in arms.values()) + " |")
    print("|---|" + "---|" * len(arms))
    for i, name in enumerate(names):
        print(f"| {name} | " + " | ".join(f"{table[arm][i]:.2f}" for arm in arms) + " |")


if __name__ == "__main__":
    main()
