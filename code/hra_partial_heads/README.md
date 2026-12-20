# Partial-observation heads with a weight function (fruit collection)

Our own variation on the Hybrid Reward Architecture (van Seijen et al., 2017), on the paper's fruit-collection
task. It carries over the idea of the ConfGate work (`code/code_reproduction/multi_benchmark/cleanrl_dqn_confgate.py`):
heads that each see only part of the observation, and a function that turns their separate Q-vectors into a
decision. Nothing here changes the learning rate or the discount.

## The design

* **Heads.** 10 heads. Head `k` sees only `[agent position (100, one-hot), fruit bit k]` and is trained on its own
  reward (1 when the fruit at location `k` is eaten). Each head is `101 -> 25 ReLU -> 4 linear`, as in HRA+1.
* **No single Q-value.** The network outputs 10 Q-vectors. They are combined only when an action is chosen:
  `action = argmax_a sum_k w_k Q_k(a)`, with one weight `w_k` in `[0, 1]` per head.
* **Weight functions.**

  | Name | `w_k` | Parameters |
  |---|---|---|
  | plain sum | 1 (this is HRA+1) | none |
  | hand-coded | fruit bit `k` (the gate of the paper's HRA+2); reference only | none |
  | A, confidence coefficients | relative action margin of head `k`: `(max_a Q_k - mean_a Q_k) / max_j (same for head j)` | none |
  | B, learned gate | `sigmoid(u_k . o_k + c_k)` on the head's own partial observation `o_k` | 102 per head |

  The gate of B is trained on the total reward: `sum_k w_k Q_k(s, a)` is fitted to
  `r + gamma * mean_a' sum_k w_k Q_k(s', a')` with the heads held fixed. The heads never receive this error.
* **Two ways the weights are used.**
  * *action only*: the weights enter the action choice; the heads learn exactly as in HRA+1.
  * *action + learning*: head `k` is also trained towards `r_k + gamma * w_k(s') * mean_a' Q_k(s', a')` and its
    error is scaled by `w_k(s)`. With the hand-coded weight this is HRA+2 with a network: a head learns only
    while its fruit is on the board, and eating the fruit ends that head's episode.

For a `[0, 1]` weight on Q-values of the random policy, the mean over next actions is the consistent target for
the gate. A max over next actions would ask the weighted sum for values the weights cannot reach.

## Files

| File | Content |
|---|---|
| `agent.py` | heads, weight functions A and B, learning step |
| `train.py` | training and evaluation loop, following the released HRA code; imports the authors' environment unmodified |
| `run.sh` | launches the arms of a scale |
| `make_figures.py` | comparison figure and summary table; reads the baselines from the existing Keras runs |
| `make_fruit_task_figure.py` | a cartoon of the fruit task, for explaining it: `figures/fruit_task/fruit_task.png` |
| `make_summary_figure.py` | the four methods (DQN, HRA+1, A, B) on every task with the one chosen setting: `figures/one_setting/summary.png`; with `--aligned`, the arm and bike runs that use the fruit code's optimiser and batch size: `summary_aligned.png`; with `--adam`, every task with Adam and batch 32: `summary_adam.png` |
| `make_discount_figure.py` | own play at three discount factors on the fruit task and the arm task, and the table for choosing one setting: `figures/one_setting/discount.png` |
| `make_fruit_rules_figure.py` | fruit task, own play against the paper's rule for one network, HRA+1 and A: `figures/grid_short/fruit_own_play_vs_paper.png` |
| `test_agent.py` | each head sees only its own fruit bit; identity settings equal the plain sum; gate and heads do not share gradients; hand-coded learning equals HRA+2 |
| `fruit_variants.py`, `run_grid.sh`, `make_grid_figure.py`, `test_fruit_variants.py` | the same board with more or fewer fruit locations and fruits (see "Fruit grid") |
| `bike_heads.py`, `run_bike.sh`, `make_bike_figure.py`, `make_bike_levels_figure.py`, `make_bike_weights_figure.py`, `test_bike_heads.py` | lane, progress, speed and balance heads on bike v3.0 (see the two bike sections) |
| `halfcheetah_heads.py`, `run_halfcheetah.sh`, `make_halfcheetah_figure.py`, `make_halfcheetah_curves.py`, `make_halfcheetah_designs.py`, `halfcheetah_votes.py`, `test_halfcheetah_heads.py` | joint heads on HalfCheetah with the rescaled reward (see "HalfCheetah joint heads") |
| `heads.py` | the head network shared by the bike and HalfCheetah code |
| `fourroom.py`, `run_fourroom.sh`, `make_fourroom_figure.py`, `test_fourroom.py` | item heads on Four-room from MO-Gymnasium, with the agent of `agent.py` (see "Four-room") |
| `reacher_targets.py`, `run_reacher.sh`, `make_reacher_figure.py`, `test_reacher_targets.py` | target heads on the arm of MO-Reacher with targets that are on or off (see "Robot arm with on / off targets") |
| `reward_heads.py`, `run_reward_heads.sh`, `make_reward_heads_figure.py`, `test_reward_heads.py` | one head per reward on LunarLander and Minecart from MO-Gymnasium (see "LunarLander and Minecart with one head per reward") |
| `figures/architecture/partial_heads_architectures.tex` | architecture figure: the four HRA variants and the two weight functions, in one grid (`pdflatex` builds the PDF) |

## Running

Uses the conda env `paper_repro` (CPU torch) plus `pygame` and `click`, which the authors' environment imports.

```
pytest test_agent.py
SCALE=smoke ./run.sh                      # 1 seed, 20 episodes
SCALE=short ./run.sh                      # 3 seeds, 1000 episodes, 20 evaluation episodes
python make_figures.py --scale short      # figures/short/comparison.png
python make_fruit_task_figure.py          # figures/fruit_task/fruit_task.png (what the task looks like)
```

Fruit grid and bike:

```
SCALE=short ./run_grid.sh && python make_grid_figure.py --scale short     # figures/grid_short/grid.png
SCALE=short ./run_bike.sh && SCALE=short VOTE=off ./run_bike.sh           # bike: env cleanrl_dqn_repro
python test_bike_heads.py && python make_bike_figure.py --scale short     # figures/bike_short/lane_heads.png
SCALE=short LEVEL=2 ARMS="single abs ego_share" ./run_bike.sh             # also LEVEL=4.1
python make_bike_levels_figure.py --scale short                           # figures/bike_short/levels.png
SCALE=short LEVEL=1 ARMS="abs_A abs_A_orig abs_B" ./run_bike.sh           # also LEVEL=2 and LEVEL=4.1
python make_bike_weights_figure.py --scale short                          # figures/bike_short/weights.png
SCALE=short ./run_halfcheetah.sh && python make_halfcheetah_figure.py     # env cleanrl_dqn_repro for the runs
SCALE=short ARMS="joints_full joints_full_standard" ./run_halfcheetah.sh  # joint heads that see everything
SCALE=short ARMS="legs legs_standard" ./run_halfcheetah.sh                # two leg heads
SCALE=short ARMS="joints_own joints_own_standard joints_own_taskcost joints_own_taskcost_standard" ./run_halfcheetah.sh   # a head votes only on its own joint
V="legview_own legs_own legview_legvote full_own"                         # informed votes (and each with _standard)
SCALE=short ARMS="$V single_legprice" ./run_halfcheetah.sh
python make_halfcheetah_designs.py --scale short                          # figures/halfcheetah_short/designs.png
SCALE=long ARMS="..." ./run_halfcheetah.sh                                # 1,000,000 steps: the 10 designs, each also
python make_halfcheetah_designs.py --scale long                           # with _standard, and single_legprice
```

Four-room (env `mo_tasks`, which has MO-Gymnasium):

```
python test_fourroom.py && SCALE=short ./run_fourroom.sh                  # both rules, fruit settings
SCALE=short RULES=control TAG=_g0.95 EXTRA="--gamma 0.95 --lr 0.0005" ./run_fourroom.sh   # also 0.85
python make_fourroom_figure.py --scale short                              # figures/fourroom_short/return.png
FS="--items 6 --random-start"                                             # the fruit-style version
SCALE=short RULES=random TAG=_fs EXTRA="$FS" ./run_fourroom.sh
SCALE=short RULES=control TAG=_fs_g0.95 EXTRA="$FS --gamma 0.95 --lr 0.0005" ./run_fourroom.sh   # also 0.85
python make_fourroom_figure.py --scale short --variant fs                 # figures/fourroom_short/return_fs.png
CO="$FS --collect-only"                                                   # the collect-only control: TAG=_co,
SCALE=short RULES=random TAG=_co EXTRA="$CO" ./run_fourroom.sh            # _co_g0.95, _co_g0.85; --variant co
```

Robot arm with on / off targets (env `cleanrl_dqn_repro`, which has MuJoCo; the MO-Reacher class is read from the
file in the env `mo_tasks`, set `MO_REACHER_FILE` if it is elsewhere):

```
python test_reacher_targets.py && SCALE=short ./run_reacher.sh            # 4 and 10 spots, both rules, gamma 0.95
SCALE=short RULES=control TAG=_g0.9 EXTRA="--gamma 0.9" ./run_reacher.sh  # all arms at gamma 0.9
SCALE=short RULES=random ARMS="dqn sum A" TAG=_g0.9 EXTRA="--gamma 0.9" ./run_reacher.sh   # paper's rule at gamma 0.9
SCALE=long SPOTS=10 RULES=control TAG=_g0.9 EXTRA="--gamma 0.9" ./run_reacher.sh   # 1,000,000 steps, all arms
SCALE=long SPOTS=10 RULES=control ARMS="dqn sum" ./run_reacher.sh         # the same at gamma 0.95, two arms
python make_reacher_figure.py --scale long                                # figures/reacher_long/steps.png
SCALE=short SPOTS=10 RULES=control ARMS="dqn sum" TAG=_g0.99 EXTRA="--gamma 0.99" ./run_reacher.sh   # checks of the
# single network: also TAG=_lr0.00025 EXTRA="--lr 0.00025" and TAG=_lr0.001 EXTRA="--lr 0.001"
python make_reacher_figure.py --scale short                               # figures/reacher_short/steps.png
```

The learning rules swapped between the two tasks (the gamma 0.85 rows of the table call `train.py` directly with
`--gamma 0.85 --lr 0.0005`, and `--rule control` or `--rule control_random`):

```
SCALE=short RULE=control CONFIGS="10:5 10:8 20:10" ./run_grid.sh          # fruit, bike's rule; also RULE=control_random
G="--gamma 0.85 --lr 0.0005"                                              # own play against the paper's rule:
SCALE=short CONFIGS=10:5 RULE=random SUFFIX=_g0.85 EXTRA="$G" ARMS="dqn sum A" ./run_grid.sh
SCALE=short CONFIGS=10:5 RULE=random ARMS=dqn ./run_grid.sh               # also RULE=control, and RULE=control and
                                                                          # RULE=control_random with SUFFIX and EXTRA
python make_fruit_rules_figure.py                                         # figures/grid_short/fruit_own_play_vs_paper.png
SCALE=short RULE=random LEVEL=1 ARMS="single abs abs_near abs_A_orig abs_B" ./run_bike.sh   # bike, fruit's rule
```

One setting for both tasks (own play, learning rate 0.0005, gamma 0.85 / 0.9 / 0.95; gamma 0.85 on fruit and
0.9 / 0.95 on the arm are the runs above):

```
SCALE=short CONFIGS=10:5 RULE=control SUFFIX=_g0.9 EXTRA="--gamma 0.9 --lr 0.0005" ARMS="dqn sum A" ./run_grid.sh   # also 0.95
SCALE=short SPOTS=10 RULES=control ARMS="dqn sum A" TAG=_g0.85 EXTRA="--gamma 0.85" ./run_reacher.sh
python make_discount_figure.py                                            # figures/one_setting/discount.png
```

The four methods on every task with the chosen setting (Four-room: `RULES=control ARMS="dqn sum A B" TAG=_g0.85
EXTRA="$G"`). Seeds 4 and 5 (bike: 3 and 4): the same lines with `ONLY_SEEDS="4 5"` in front.

```
G="--gamma 0.85 --lr 0.0005"
SCALE=short CONFIGS="10:5 20:10" RULE=control SUFFIX=_g0.85 EXTRA="$G" ARMS="dqn sum A B" ./run_grid.sh
SCALE=short RULES=control ARMS="dqn sum A B" TAG=_g0.85 EXTRA="--gamma 0.85" ./run_reacher.sh
SCALE=short LEVEL=1 ARMS="single abs abs_A_orig abs_B" MORE="$G --gate-lr 0.005" SUFFIX=_g0.85 ./run_bike.sh
# bike levels 4.1 and 2: the same line with LEVEL=4.1 or LEVEL=2 and ONLY_SEEDS="0 1 2 3 4" in front
python make_summary_figure.py                                             # figures/one_setting/summary.png
# the arm and the bike with the fruit code's optimiser and batch size (5 seeds; bike also LEVEL=4.1 and LEVEL=2):
AL="--optimizer rmsprop --batch-size 32 --gate-lr 0.01"
ONLY_SEEDS="1 2 3 4 5" SCALE=short RULES=control ARMS="dqn sum A B" TAG=_g0.85_aligned EXTRA="--gamma 0.85 $AL" ./run_reacher.sh
ONLY_SEEDS="0 1 2 3 4" SCALE=short LEVEL=1 ARMS="single abs abs_A_orig abs_B" MORE="$G $AL --train-frequency 4" SUFFIX=_g0.85_aligned ./run_bike.sh
python make_summary_figure.py --aligned                                   # figures/one_setting/summary_aligned.png
# every task with Adam and batch 32 (fruit and Four-room have batch 32 already):
ONLY_SEEDS="1 2 3 4 5" SCALE=short CONFIGS="10:5 20:10" RULE=control SUFFIX=_g0.85_adam EXTRA="$G --optimizer adam" ARMS="dqn sum A B" ./run_grid.sh
ONLY_SEEDS="1 2 3 4 5" SCALE=short RULES=control ARMS="dqn sum A B" TAG=_g0.85_adam EXTRA="$G --optimizer adam" ./run_fourroom.sh
ONLY_SEEDS="1 2 3 4 5" SCALE=short RULES=control ARMS="dqn sum A B" TAG=_g0.85_adam32 EXTRA="--gamma 0.85 --batch-size 32 --gate-lr 0.01" ./run_reacher.sh
ONLY_SEEDS="0 1 2 3 4" SCALE=short LEVEL=1 ARMS="single abs abs_A_orig abs_B" MORE="$G --batch-size 32 --train-frequency 4 --gate-lr 0.01" SUFFIX=_g0.85_adam32 ./run_bike.sh   # also LEVEL=4.1, 2
ONLY_SEEDS="0 1 2 3 4" SCALE=short ARMS="single joints joints_A joints_B" MORE="$G --batch-size 32 --train-frequency 4 --gate-lr 0.01" SUFFIX=_g0.85_adam32 ./run_halfcheetah.sh   # also SCALE=long
python make_summary_figure.py --adam                                      # figures/one_setting/summary_adam.png
# LunarLander and Minecart, one head per reward (env cleanrl_dqn_repro; the defaults are the one setting):
python test_reward_heads.py
SCALE=smoke ./run_reward_heads.sh
SCALE=short ./run_reward_heads.sh                                         # 2 tasks x 4 methods x 5 seeds
SCALE=short TAG=_g0.99 EXTRA="--gamma 0.99" ./run_reward_heads.sh
SCALE=short TASKS=minecart TAG=_oreonly EXTRA="--fuel-weight 0" ./run_reward_heads.sh
python make_reward_heads_figure.py                                        # figures/reward_heads/curves.png
# the split: TAG=_g0.85_rmsprop64 EXTRA="--gamma 0.85 --optimizer rmsprop" and TAG=_g0.85_adam32 EXTRA="--gamma 0.85 --batch-size 32"
```

The scales are those of `code/code_reproduction/hra/run_reproduction.sh`. DQN, DQN+1, HRA, HRA+1 and tabular
HRA+2 are not re-run: the figure reads them from `code/code_reproduction/hra/results/<scale>`. The arm `sum` is
HRA+1 in this PyTorch code and exists to check the port against those runs.

Data comes from a uniformly random policy, as in the paper. The environment's random stream is fixed (seed 1234
in the authors' code), so every run and every arm is evaluated on the same fruit placements.

## Results

Naming: the figures of the arm task and of Four-room label the bike's rule "own play" (the agent learns from its
own play). The text and tables below keep the name "bike's rule"; the two are the same thing.

### LunarLander and Minecart with one head per reward, short scale, 2026-12-16 (5 seeds, 300,000 steps, 10 greedy episodes per point)

Two more tasks from MO-Gymnasium, tried as a benchmark that is not fruit collection. Code: `reward_heads.py` (the
environment files are loaded unmodified; the file's docstring has every detail). Checks: `test_reward_heads.py`,
9 pass. All 100 runs ended without an error. Figures: `figures/reward_heads/curves.png`
(`make_reward_heads_figure.py`), and two new panels in `figures/one_setting/summary_adam.png`.

| | LunarLander | Minecart |
|---|---|---|
| Task | land a craft between two flags; 4 actions, 8 numbers of state | drive a cart to a mine, fill it with two kinds of ore, bring it back to the base; 6 actions, 7 numbers of state |
| Rewards of the environment | landing result (+100 / -100), approach (LunarLander's shaping term), main-engine fuel, side-engine fuel | ore 1 delivered, ore 2 delivered, fuel |
| Task reward | their sum with LunarLander's own weights (1, 1, 0.3, 0.03) | their sum |
| Heads | one per reward (4) | one per reward (3) |
| What a head sees | landing and approach: all 8 numbers. Main engine: height, vertical speed, legs. Side engines: x, horizontal speed, angle, angular speed | ore heads: the cart (position, speed, heading) and the cargo of their own ore. Fuel head: the cart |
| One network | sees all, 2 x 68 units (the heads: 2 x 32 each; the same number of weights) | sees all, 2 x 59 units |
| Score | return of the ordinary LunarLander (200 = solved; random play gets -178 on the evaluation episodes) | return; standing still until the time limit is -20 |
| Episode limit | 1000 steps | 1000 steps |

The setting is the one setting of the section below (own play, gamma 0.85, learning rate 0.0005, Adam, batch 32, an
update every 4 steps, target copy every 500 steps, gate learning rate 0.01, replay 10,000, heads 2 x 32). The views
of the heads are my choice; on LunarLander two of the four heads see everything, because their reward depends on
everything.

End of training (mean of the last 10 evaluations), seeds in brackets; "error" is the standard error over seeds.

**LunarLander**

| Method | gamma 0.85 (the one setting) | error | landed | gamma 0.99 | error | landed |
|---|---|---|---|---|---|---|
| one network (DQN) | -9 (15, -5, -17, 5, -41) | 10 | 0.29 | 34 (108, -59, -35, 104, 51) | 35 | 0.31 |
| plain sum (HRA+1) | 4 (100, 3, 21, -58, -44) | 28 | 0.28 | 61 (126, 40, -98, 91, 145) | 43 | 0.43 |
| A | -32 (28, -22, 2, -103, -67) | 24 | 0.25 | 41 (-9, -1, 67, -35, 185) | 40 | 0.29 |
| B | 7 (-44, -19, 49, 12, 39) | 17 | 0.30 | 97 (108, 198, 2, 22, 158) | 38 | 0.49 |

Mean weights at the end (landing, approach, main engine, side engines): A 0.21, 0.99, 0.12, 0.03 at gamma 0.85 and
0.68, 0.89, 0.25, 0.07 at gamma 0.99; B 0.82, 0.98, 0.88, 0.59 and 0.82, 0.97, 0.79, 0.53.

**Minecart** (return; in the last column ore delivered, a full cart is 1.5)

| Method | gamma 0.85 (the one setting) | gamma 0.99 | gamma 0.85, no fuel cost |
|---|---|---|---|
| one network (DQN) | -20.00 in every seed | -0.30 (-0.30, -0.30, -0.30, -0.30, -0.30) | 1.49 (1.50, 1.50, 1.48, 1.50, 1.50) |
| plain sum (HRA+1) | -20.00 in every seed | -1.89 (-0.30, -0.30, -0.30, -6.24, -2.28) | 0.15 (0.00, 0.75, 0.00, 0.00, 0.00) |
| A | -20.00 in every seed | -0.31 (-0.32, -0.30, -0.30, -0.31, -0.30) | 0.18 (0.00, 0.90, 0.00, 0.00, 0.00) |
| B | -20.00 in every seed | -3.88 (-2.27, -0.30, -16.22, -0.30, -0.30) | 0.00 (0.00, 0.00, 0.00, 0.00, 0.00) |

* **LunarLander works with the one setting, and the four methods are level.** All of them go from -178 (random
  play) to about 0 and land in about 3 of 10 episodes. The differences (-32 to 7) are within the errors (17 to 28).
  The heads are not behind the one network here, unlike on the bike and HalfCheetah; note that two of the four
  heads see the whole state.
* **Nobody solves it with gamma 0.85.** With gamma 0.99 every method is higher (34 to 97 against -32 to 7) and
  single evaluations reach 200 and more in most runs, but the seeds are far apart (errors 35 to 43), so no method
  is shown to be better than another. B has the highest mean at both gammas.
* **Minecart does not fit gamma 0.85.** Every method learns to stand still (-20.00, all 20 runs). This is what
  gamma 0.85 asks for: the ore is paid only back at the base, 14 steps or more after the start, and fuel is paid in
  every step. Valued from the start with gamma 0.85, a full trip is worth -0.36 (the trips the one network learned
  without fuel cost, replayed with the fuel cost: 15 steps, return +0.19), leaving the base and coming straight
  back -0.16, and standing still -0.13. So standing still is the best of the three.
* **With gamma 0.99 nobody mines either.** A trip is then the best of the three (+0.09 against -0.29 and -2.0), but
  in 300,000 steps every method only learns to leave the base and come straight back (-0.30; that ends the episode
  and stops the fuel cost). No run delivers any ore.
* **Without the fuel cost the one network learns the task and the heads do not** (gamma 0.85): a full cart in 17
  steps in all 5 seeds, against 1 seed of 5 for the plain sum and for A (and not in every episode), and none for B.
  Why the heads fail here was not looked into.
* **As a benchmark:** LunarLander can join the set (level methods, like the arm with 4 spots). Minecart cannot at
  gamma 0.85, and with the fuel cost it is not learned at this scale at all.
* In the scores on one scale (table of the section below) LunarLander gives 0.91 (one network), 0.98 (plain sum),
  0.79 (A) and 1.00 (B), with random play as 0. No method's worst task changes. Minecart has no score: no method
  learned.
* Limits: 5 seeds, 300,000 steps, one choice of views per task. Not run: more seeds on LunarLander at gamma 0.99
  (to see if B's lead is real), LunarLander heads that all have a partial view (the approach reward is itself a sum
  of a position, a speed, an angle and a legs term).

### Every task with Adam and batch size 32: one set of training details, short scale, 2026-12-16 (5 seeds)

The first setting in which every task has the same rule, gamma, learning rate and training details:

| | Every task |
|---|---|
| Rule | own play (the bike's rule), epsilon 1 to 0.05 over the first half of the run |
| gamma, learning rate | 0.85, 0.0005 |
| Optimiser | Adam |
| Batch size, an update every | 32, 4 steps |
| Learning rate of B's gate | 0.01 |
| Still per task | target-update period (100 updates on fruit and Four-room, 500 steps on arm and bike), network sizes, run length |

New option `--optimizer adam` of `train.py` and `fourroom.py` (through `agent.py`); without it both give the
stored results (checked on one fruit run and one Four-room run, every evaluation). Figure:
`figures/one_setting/summary_adam.png` (`make_summary_figure.py --adam`). End of training, mean over 5 seeds, seeds
in brackets.

| Task | Measure | one network (DQN) | plain sum (HRA+1) | A | B |
|---|---|---|---|---|---|
| Fruit, 10 locations, 5 fruits | steps, fewer is better | 62 (64, 64, 72, 50, 61) | 81 (71, 87, 78, 84, 84) | 71 (75, 77, 68, 72, 64) | 77 (90, 75, 68, 95, 56) |
| Fruit, 20 locations, 10 fruits | steps, fewer is better | 150 (153, 161, 153, 123, 158) | 125 (134, 119, 128, 112, 130) | 99 (109, 85, 85, 96, 119) | 95 (95, 85, 118, 96, 83) |
| Arm, 4 spots, 2 targets | steps, fewer is better | 24 (20, 27, 21, 28, 21) | 21 (21, 20, 23, 21, 19) | 21 (18, 21, 20, 19, 25) | 20 (19, 19, 21, 23, 21) |
| Arm, 10 spots, 5 targets | steps, fewer is better | 181 (173, 182, 175, 183, 189) | 68 (70, 66, 69, 69, 67) | 64 (61, 63, 60, 71, 66) | 69 (72, 58, 73, 65, 75) |
| Four-room (original) | return, best 15 | 9.0 (9.0, 9.0, 9.2, 8.9, 8.7) | 6.8 (8.4, 5.6, 7.4, 6.5, 6.0) | 6.6 (6.4, 7.4, 6.9, 6.6, 5.6) | 8.0 (8.3, 8.6, 8.1, 8.0, 6.9) |
| Bike, level 1 (route) | return, more is better | 4894 (4886, 4900, 4900, 4890, 4896) | 4672 (4680, 4759, 4622, 4611, 4688) | 4631 (4677, 4561, 4744, 4758, 4415) | 4592 (4523, 4625, 4543, 4507, 4761) |
| Bike, level 4.1 (route + balance) | return, more is better | 4550 (4572, 4384, 4598, 4600, 4595) | 4392 (4474, 4330, 4521, 4310, 4322) | 4007 (3925, 4102, 3835, 4070, 4105) | 4384 (4395, 4332, 4418, 4418, 4359) |
| Bike, level 2 (route + speed limits) | return, more is better | 4009 (3993, 3972, 4025, 4021, 4033) | 3769 (3759, 3779, 3809, 3747, 3750) | 3352 (3567, 3150, 3058, 3310, 3674) | 3701 (3768, 3759, 3552, 3660, 3769) |
| HalfCheetah, 6 joint heads | forward speed, more is better | 1.03 (0.42, 1.21, 1.22, 1.05, 1.24) | 0.05 (0.07, 0.03, 0.04, 0.06, 0.05) | 0.19 (0.46, 0.20, 0.10, 0.04, 0.14) | 0.04 (0.04, 0.04, 0.04, 0.04, 0.04) |

HalfCheetah (added later the same day): the arms `single`, `joints`, `joints_A` and `joints_B` of
`halfcheetah_heads.py` on the rescaled reward, 300,000 steps, with this setting (before: gamma 0.99, learning rate
0.00025, batch 128, an update every 10 steps; the optimiser was Adam already). `joints_B` is new: weight function
B for the joint heads, one gate per head and joint on the head's own view (torso and own joint), starting at 0.98,
fitted to the task reward with the heads held fixed; the file's docstring has the formulas. The designs with own
votes have no sum over heads, so no weight function applies to them. In the table below 0 = standing still.

On one scale (1.00 = the best method of the task, 0 = no learning, as in the sections below):

| Method | Fruit 10 / 5 | Fruit 20 / 10 | Arm 4 | Arm 10 | Four-room | Bike 1 | Bike 4.1 | Bike 2 | Worst task without HalfCheetah | HalfCheetah |
|---|---|---|---|---|---|---|---|---|---|---|
| one network (DQN) | 1.00 | 0.74 | 0.98 | 0.14 | 1.00 | 1.00 | 1.00 | 1.00 | 0.14 | 1.00 |
| plain sum (HRA+1) | 0.92 | 0.86 | 1.00 | 0.97 | 0.76 | 0.97 | 0.98 | 0.97 | 0.76 | 0.05 |
| A | 0.96 | 0.98 | 1.00 | 1.00 | 0.73 | 0.97 | 0.95 | 0.93 | 0.73 | 0.18 |
| B | 0.94 | 1.00 | 1.00 | 0.97 | 0.89 | 0.97 | 0.98 | 0.97 | 0.89 | 0.04 |

Gain against the plain sum (positive = better), with the standard error of the difference:

| Task | one network (DQN) | A | B |
|---|---|---|---|
| Fruit, 10 locations, 5 fruits (steps) | +19 (error 4) | +10 (error 4) | +4 (error 8) |
| Fruit, 20 locations, 10 fruits (steps) | -25 (error 8) | +25 (error 8) | +29 (error 7) |
| Arm, 4 spots, 2 targets (steps) | -3 (error 2) | 0 (error 1) | 0 (error 1) |
| Arm, 10 spots, 5 targets (steps) | -112 (error 3) | +4 (error 2) | 0 (error 3) |
| Four-room (return) | +2.2 (error 0.5) | -0.2 (error 0.6) | +1.2 (error 0.6) |
| Bike, level 1 (return) | +222 (error 27) | -41 (error 70) | -80 (error 54) |
| Bike, level 4.1 (return) | +158 (error 61) | -384 (error 70) | -7 (error 47) |
| Bike, level 2 (return) | +240 (error 16) | -417 (error 119) | -67 (error 44) |
| HalfCheetah (forward speed) | +0.98 (error 0.15) | +0.14 (error 0.07) | -0.01 (error 0.01) |

The three sets of training details, plain sum only (the other methods are printed by the script):

| Task | Own details | RMSprop, batch 32 | Adam, batch 32 |
|---|---|---|---|
| Fruit, 10 / 5 (steps) | 94 | 94 (the same runs) | 81 |
| Fruit, 20 / 10 (steps) | 134 | 134 (the same runs) | 125 |
| Arm, 4 spots (steps) | 21 | 66 | 21 |
| Arm, 10 spots (steps) | 61 | 181 | 68 |
| Four-room (return) | 8.2 | 8.2 (the same runs) | 6.8 |
| Bike, level 1 (return) | 4761 | 4692 | 4672 |
| Bike, level 4.1 (return) | 4325 | 4310 | 4392 |
| Bike, level 2 (return) | 3703 | 3653 | 3769 |

* **Adam with batch 32 learns every task, so it can be the one set of training details.** RMSprop could not (the
  arm, section below).
* **The main result holds.** The one network is ahead on the small fruit board, Four-room and the bike, level on the
  arm with 4 spots, and behind on both hard sizes: 150 steps against 95 to 125 on the large fruit board, 181 against 64 to 69 on the arm with 10 spots.
* **The fruit task is a little better with Adam** for the heads (81 against 94 steps on the small board, 125 against
  134 on the large one); the one network is the same.
* **Four-room is worse with Adam for the plain sum and A** (6.8 and 6.6 against 8.2 and 7.5 return); B and the one
  network do not change (8.0, 9.0). This is the cost of the one setting.
* **A and B now clearly beat the plain sum on the large fruit board** (25 and 29 steps, three to four errors, and no
  slow seed as under RMSprop). On the small board A gains 10 steps (error 4).
* **B is the safest of the three head methods**: clearly ahead of the plain sum on the large fruit board and on
  Four-room (+1.2 return, two errors), level on the arm, and at most 80 return behind on the bike (1.5 errors). Its
  worst task is 0.89 of the best method, against 0.76 for the plain sum and 0.73 for A.
* **A helps on fruit and the arm and hurts on the bike** at levels 4.1 and 2 (384 and 417 return behind the plain
  sum, both clear).
* **HalfCheetah: the one network learns to run with this setting, the joint heads do not, at 300,000 steps and at
  1,000,000 steps.** Figure of the long run: `figures/one_setting/halfcheetah_long.png`. Forward speed, 5 seeds:

  | Method | 300,000 steps | 1,000,000 steps | 1,000,000 steps, old setting (gamma 0.99; 3 seeds) |
  |---|---|---|---|
  | one network (DQN) | 1.03 | 1.76 (1.87, 1.86, 1.86, 1.41, 1.80) | 2.10 (1.48, 1.98, 2.84) |
  | joint heads, plain mean (HRA+1) | 0.05 | 0.04 (0.04, 0.03, 0.04, 0.03, 0.04) | 1.20 (1.30, 1.34, 0.98) |
  | joint heads, A | 0.19 | 0.37 (0.29, 0.54, 0.43, 0.13, 0.47) | not run |
  | joint heads, B | 0.04 | 0.07 (0.19, 0.03, 0.04, 0.07, 0.04) | not run |

  * At 300,000 steps this is the picture of the old setting too (one network 0.95, joint heads 0.06). At 1,000,000
    steps it is not: with the old setting the joint heads ran (1.20), with the one setting they stand still (0.04,
    torque in 1% of the steps). **So on HalfCheetah the one setting costs the heads their running.** Which part of
    it does this is not known; gamma is the likely one (0.85 looks about 7 steps ahead, and a torque's own cost
    is paid at once while the forward reward comes later). Not run: the one setting with gamma 0.99 on HalfCheetah.
  * **A moves a little** (0.37, all five seeds above the plain mean) **and B does nothing**: its gate stays almost
    open and the same for a head's own joint and for the other five (0.88 and 0.90).
  * The one network loses a little with the one setting (1.76 against 2.10, inside the old seeds' spread).
* **LunarLander and Minecart** (added later the same day, section above) are in the figure too: on LunarLander the
  four methods are level, on Minecart no method learns with this setting.
* Limits: 5 seeds, short runs. The target-update period is still per task (as decided), and so are the network
  sizes. The arm lost a little against its own details (batch 64): 64 to 69 steps against 58 to 61 with 10 spots.

### The arm and the bike with the fruit code's optimiser and batch size, short scale, 2026-12-16 (5 seeds)

The section below shares the rule, gamma and the learning rate between the tasks; the other training details
were still those of each task's code. Here the arm and the bike are re-run with the details of the fruit code
(the HRA paper's), to see whether one set of details can serve every task:

| Detail | Fruit and Four-room | Arm before | Bike before | Arm and bike here |
|---|---|---|---|---|
| Optimiser | RMSprop (alpha 0.95, eps 1e-7) | Adam | Adam | RMSprop (alpha 0.95, eps 1e-7) |
| Batch size | 32 | 64 | 128 | 32 |
| An update every | 4 steps | 4 steps | 10 steps | 4 steps |
| Learning rate of B's gate | 0.01 | 0.005 | 0.005 | 0.01 |
| Target-update period (not changed) | 100 updates | 500 steps | 500 steps | 500 steps |

New option `--optimizer rmsprop` of `reacher_targets.py` and `bike_heads.py`; without it both give exactly the
stored results (checked on one arm run and one bike run, every evaluation). Figure:
`figures/one_setting/summary_aligned.png` (`make_summary_figure.py --aligned`). End of training, mean over 5 seeds.

| Task | Method | Own details (section below) | Fruit code's details |
|---|---|---|---|
| Arm, 4 spots (steps) | one network (DQN) | 20 | 42 (48, 43, 35, 39, 44) |
| Arm, 4 spots (steps) | plain sum (HRA+1) | 21 | 66 (78, 50, 65, 83, 54) |
| Arm, 4 spots (steps) | A | 19 | 58 (74, 45, 51, 62, 58) |
| Arm, 4 spots (steps) | B | 21 | 76 (109, 67, 43, 78, 80) |
| Arm, 10 spots (steps) | one network (DQN) | 190 | 193 (189, 192, 194, 195, 195) |
| Arm, 10 spots (steps) | plain sum (HRA+1) | 61 | 181 (183, 175, 182, 176, 188) |
| Arm, 10 spots (steps) | A | 59 | 170 (156, 168, 180, 161, 187) |
| Arm, 10 spots (steps) | B | 58 | 185 (178, 187, 184, 190, 187) |
| Bike, level 1 (return) | one network (DQN) | 4892 | 4897 (4900, 4896, 4890, 4900, 4900) |
| Bike, level 1 (return) | plain sum (HRA+1) | 4761 | 4692 (4773, 4584, 4684, 4660, 4758) |
| Bike, level 1 (return) | A | 4695 | 4635 (4720, 4711, 4511, 4587, 4644) |
| Bike, level 1 (return) | B | 4599 | 4708 (4668, 4698, 4717, 4722, 4734) |
| Bike, level 4.1 (return) | one network (DQN) | 4576 | 4592 (4603, 4590, 4576, 4589, 4605) |
| Bike, level 4.1 (return) | plain sum (HRA+1) | 4325 | 4310 (4393, 4263, 4206, 4379, 4308) |
| Bike, level 4.1 (return) | A | 4141 | 3912 (3864, 4161, 3939, 3542, 4056) |
| Bike, level 4.1 (return) | B | 4383 | 4279 (4228, 4221, 4371, 4328, 4245) |
| Bike, level 2 (return) | one network (DQN) | 3953 | 4028 (4040, 4004, 4050, 4037, 4010) |
| Bike, level 2 (return) | plain sum (HRA+1) | 3703 | 3653 (3573, 3776, 3472, 3629, 3814) |
| Bike, level 2 (return) | A | 3697 | 3455 (3580, 3670, 3087, 3256, 3679) |
| Bike, level 2 (return) | B | 3760 | 3637 (3573, 3573, 3569, 3672, 3797) |

Which change does it, on the arm (steps, 3 seeds, B's gate not involved):

| Setting, method | Adam, batch 64 (before) | Adam, batch 32 | RMSprop, batch 64 | RMSprop, batch 32 (here) |
|---|---|---|---|---|
| 4 spots, one network | 21 | 23 | 33 | 42 |
| 4 spots, plain sum | 22 | 21 | 32 | 65 |
| 10 spots, one network | 190 | 177 | 191 | 192 |
| 10 spots, plain sum | 57 | 68 | 118 | 180 |

* **The arm learns far more slowly with the fruit code's details.** With 10 spots the heads go from about 60 steps
  to 170 to 185, close to no learning (they are still improving slowly at the end); with 4 spots every method takes
  two to four times as many steps.
* **It is the optimiser.** Adam with batch 32 is close to Adam with batch 64 (68 against 57 with 10 spots, equal
  with 4). RMSprop costs a lot at either batch size, and more with the smaller batch.
* **The bike hardly cares**, except A: the one network, the plain sum and B stay within about 125 of their earlier
  return at every level; A drops by 230 to 240 at levels 4.1 and 2.
* **So the fruit code's details cannot be the one setting.** The heads' large gain over the one network on the arm
  with 10 spots (the main result of the section below) needs Adam. The other direction, Adam on every task, is
  the section above.
* With these details A is the best head method on the arm with 10 spots (170 against 181, error 6), but all of them
  are near the time limit.
* Limits: three details and B's gate rate were changed together on 5 seeds; the split above has 3 seeds, two
  methods and no bike. The loss is still a mean over the batch on the arm and the bike and a sum on the fruit task
  (this changes little under RMSprop and Adam, which rescale the gradient).

### The four methods on every task with one setting, short scale, 2026-12-16 (5 seeds)

The setting chosen in the next section, used unchanged on every task: own play (the bike's rule), gamma 0.85,
learning rate 0.0005. Four methods: one network (DQN), the heads with the plain sum (HRA+1), A and B. Each task
has an easy and a hard size where we have one. Figure: `figures/one_setting/summary.png`
(`make_summary_figure.py`). End of training, mean over 5 seeds, seeds in brackets (first 3 seeds, then 2 more
added the same day).

| Task | Measure | one network (DQN) | plain sum (HRA+1) | A | B |
|---|---|---|---|---|---|
| Fruit, 10 locations, 5 fruits | steps, fewer is better | 64 (65, 68, 58, 79, 51) | 94 (115, 77, 87, 92, 98) | 80 (80, 84, 79, 80, 77) | 81 (95, 82, 72, 65, 92) |
| Fruit, 20 locations, 10 fruits | steps, fewer is better | 151 (165, 156, 147, 144, 146) | 134 (137, 133, 130, 129, 140) | 119 (97, 108, 95, 90, 203) | 129 (90, 116, 107, 120, 211) |
| Arm, 4 spots, 2 targets | steps, fewer is better | 20 (20, 22, 21, 20, 20) | 21 (20, 19, 27, 21, 18) | 19 (21, 18, 18, 18, 19) | 21 (21, 23, 20, 23, 19) |
| Arm, 10 spots, 5 targets | steps, fewer is better | 190 (193, 189, 187, 192, 189) | 61 (62, 58, 52, 64, 71) | 59 (59, 57, 59, 60, 62) | 58 (71, 55, 61, 55, 50) |
| Four-room (original) | return, best 15 | 8.9 (9.0, 9.0, 8.7, 8.9, 8.7) | 8.2 (9.5, 8.7, 7.4, 7.3, 8.2) | 7.5 (8.4, 7.4, 7.0, 7.9, 6.7) | 8.0 (8.0, 8.8, 8.0, 8.0, 7.2) |
| Bike, level 1 (route) | return, more is better | 4892 (4900, 4900, 4872, 4900, 4886) | 4761 (4730, 4736, 4744, 4792, 4805) | 4695 (4650, 4444, 4780, 4765, 4837) | 4599 (4639, 4675, 4285, 4651, 4746) |
| Bike, level 4.1 (route + balance) | return, more is better | 4576 (4612, 4573, 4601, 4543, 4550) | 4325 (4445, 4370, 4266, 4219, 4327) | 4141 (4125, 3856, 4248, 4288, 4190) | 4383 (4399, 4420, 4371, 4388, 4338) |
| Bike, level 2 (route + speed limits) | return, more is better | 3953 (3908, 3965, 3926, 3954, 4012) | 3703 (3773, 3724, 3798, 3723, 3498) | 3697 (3763, 3694, 3746, 3619, 3663) | 3760 (3609, 3864, 3722, 3791, 3812) |

The bike environment has levels 1, 2 and 4.1 only (its old level 3, route + speed + balance, was removed from the
environment file). Level 2 is in the tables and not in the figure.

The same on one scale: 1.00 = the best method of that task, 0 = no learning (the time limit on fruit and arm,
return 0 on Four-room, the bike's first evaluation, about -4000).

| Method | Fruit 10 / 5 | Fruit 20 / 10 | Arm 4 | Arm 10 | Four-room | Bike 1 | Bike 4.1 | Bike 2 | Worst task |
|---|---|---|---|---|---|---|---|---|---|
| one network (DQN) | 1.00 | 0.82 | 0.99 | 0.07 | 1.00 | 1.00 | 1.00 | 1.00 | 0.07 |
| plain sum (HRA+1) | 0.87 | 0.92 | 0.99 | 0.98 | 0.93 | 0.99 | 0.98 | 0.97 | 0.87 |
| A | 0.93 | 1.00 | 1.00 | 0.99 | 0.84 | 0.98 | 0.96 | 0.97 | 0.84 |
| B | 0.93 | 0.94 | 0.99 | 1.00 | 0.90 | 0.97 | 0.98 | 0.98 | 0.90 |

Gain against the plain sum (positive = better than the plain sum), with the standard error of the difference
from the spread of the 5 seeds:

| Task | one network (DQN) | A | B |
|---|---|---|---|
| Fruit, 10 locations, 5 fruits (steps) | +30 (error 8) | +14 (error 6) | +13 (error 9) |
| Fruit, 20 locations, 10 fruits (steps) | -18 (error 5) | +15 (error 21) | +5 (error 21) |
| Arm, 4 spots, 2 targets (steps) | +1 (error 2) | +2 (error 2) | 0 (error 2) |
| Arm, 10 spots, 5 targets (steps) | -129 (error 3) | +2 (error 3) | +3 (error 5) |
| Four-room (return) | +0.6 (error 0.4) | -0.7 (error 0.5) | -0.2 (error 0.5) |
| Bike, level 1 (return) | +130 (error 16) | -66 (error 71) | -162 (error 82) |
| Bike, level 4.1 (return) | +250 (error 42) | -184 (error 86) | +58 (error 42) |
| Bike, level 2 (return) | +250 (error 56) | -6 (error 60) | +57 (error 69) |

* **The one setting learns every task**, the bike included, which had only been run at gamma 0.99 before.
* **The one network is ahead on the small tasks and on the bike at every level, and behind on both hard sizes.**
  Ahead: small fruit board (30 steps), bike (130 at level 1, 250 at levels 4.1 and 2), Four-room (0.6, less clear). Behind: large fruit board (18 steps, clear of the seed spread)
  and the arm with 10 spots, which it does not learn (190 against 58 to 61).
* **The heads are never far behind**: their worst task is 0.84 to 0.90 of the best method, against 0.07 for the one
  network.
* **A and B against the plain sum: a gain on the fruit task only, and with 5 seeds it is clear only for A on the
  small board** (14 steps, error 6). On the large board A is 25 to 40 steps ahead in four seeds and B 9 to 47, but
  in seed 5 both learn slowly (203 and 211 against 140), so the mean gain is not clear (medians: plain sum 133, A
  97, B 116). With 3 seeds this looked like a clear gain; it is not established.
* **Elsewhere the weights do not help**: level on the arm at both sizes, a little behind on Four-room (A by 0.7
  return) and on the bike at level 1 (B by 162, two errors).
* **Bike, harder levels (added later the same day).** All four methods learn levels 4.1 and 2 with the one setting.
  The harder level does not turn the order round as the hard sizes of fruit and arm do: the one network stays
  ahead, by more than at level 1. At level 4.1 A is behind the plain sum (184, two errors; 2.2 falls per episode
  against 1.6) and B is level with it (+58, error 42). At level 2 the three head methods are level.
* B's gate only half closes (3 seeds read): weight 0.55 to 0.59 for an absent fruit on the large board, 0.72 to
  0.81 for an off target on the arm.
* The bike is better with this setting than with its old one (gamma 0.99, learning rate 0.00025, 3 seeds) for the
  heads at level 1: plain sum 4761 against 4067, A 4695 against 3000, B 4599 against 2285; the one network is the
  same (4892, 4850). At level 2 every method is better (3697 to 3953 against 3366 to 3544). At level 4.1 nothing
  changes much (one network 4576 against 4501, plain sum 4325 against 4355, A 4141 against 4300, B 4383 against
  4419). The gate's learning rate was kept at 10 times the heads' (0.005).
* Check: the Four-room code of today gives exactly the stored results of seed 1 (A and the one network, all 100
  evaluations), so seeds 4 and 5 can be read together with the earlier three. The new files have one more column.
* Limits: 5 seeds, short runs. The runs of two methods with the same seed are separate runs, not a matched pair.
  Only the rule, gamma and the learning rate are shared: the optimiser, batch size, target-update period and
  network sizes are still those of each task's code. HalfCheetah is not here (it has no A and B).

### One setting for both tasks: own play at three discount factors, short scale, 2026-12-16 (3 seeds)

The aim: one setting of the algorithm that is good on the fruit task and on the arm task (and later on others),
instead of a setting per task. The rule is fixed to own play (the bike's rule), the only rule that learned every
task so far, and the learning rate to 0.0005. Fruit: 10 locations, 5 fruits, 1000 episodes. Arm: 10 spots, 5
targets, 300,000 steps. Figure: `figures/one_setting/discount.png` (`make_discount_figure.py`). Steps, mean of the
last 10 evaluations, seeds in brackets (fruit: 300 = not finished; arm: 200 = not finished).

| Task | Arm | gamma 0.85 | gamma 0.9 | gamma 0.95 |
|---|---|---|---|---|
| Fruit | one network (DQN) | 64 (65, 68, 58) | 62 (61, 61, 65) | 69 (57, 75, 73) |
| Fruit | plain sum (HRA+1) | 93 (115, 77, 87) | 111 (107, 122, 105) | 209 (222, 191, 214) |
| Fruit | A | 81 (80, 84, 79) | 92 (102, 78, 96) | 181 (179, 184, 182) |
| Arm | one network (DQN) | 190 (193, 189, 187) | 184 (182, 194, 178) | 184 (187, 185, 181) |
| Arm | plain sum (HRA+1) | 57 (62, 58, 52) | 64 (71, 56, 66) | 112 (109, 112, 115) |
| Arm | A | 58 (59, 57, 59) | 73 (74, 75, 71) | 127 (122, 133, 125) |

How to choose: divide every cell by the best cell of its task (fruit 62, arm 57; 1.00 = the best of that task) and
take, for every arm and gamma, the worse of the two tasks. The setting whose worse task is best wins.

| Arm | gamma | Fruit | Arm | Worse task |
|---|---|---|---|---|
| one network (DQN) | 0.85 | 1.02 | 3.31 | 3.31 |
| one network (DQN) | 0.9 | 1.00 | 3.22 | 3.22 |
| one network (DQN) | 0.95 | 1.10 | 3.22 | 3.22 |
| plain sum (HRA+1) | 0.85 | 1.49 | 1.00 | 1.49 |
| plain sum (HRA+1) | 0.9 | 1.79 | 1.12 | 1.79 |
| plain sum (HRA+1) | 0.95 | 3.35 | 1.95 | 3.35 |
| A | 0.85 | 1.30 | 1.01 | 1.30 |
| A | 0.9 | 1.48 | 1.28 | 1.48 |
| A | 0.95 | 2.91 | 2.21 | 2.91 |

* **Of the three values, gamma 0.85 is the best single setting for the heads, on both tasks.** For the heads the
  steps go up with gamma on both tasks, in every arm.
* **0.85 is the lowest value tried, so the best value may be lower still.** Not run: 0.8 and below.
* **The one network hardly reacts to gamma**: good on fruit at every value (62 to 69), not learning the arm at any
  (184 to 190).
* **With one setting no arm is the best on both tasks.** At gamma 0.85 the one network is ahead on fruit (64 against
  81 for A and 93 for the plain sum) and the heads are far ahead on the arm (57 and 58 against 190). By the worse
  task A is first (1.30), then the plain sum (1.49), then the one network (3.3).
* A against the plain sum at gamma 0.85: 12 steps better on fruit (two seeds of three), the same on the arm.
* On fruit the paper's own rule at gamma 0.99 is still better for the heads (A 52, plain sum 68) than own play at
  any gamma here (A 81).
* Limits: 3 seeds, short runs, two tasks. Only gamma is shared so far: the optimiser, batch size and target-update
  period still differ between the code of the two tasks. No task has been held out to test the choice.

### HalfCheetah, every head design, long scale, 2026-12-15 (3 seeds, 1,000,000 steps, 3 greedy episodes per evaluation)

The ten designs of the short-scale section below ("Informed votes" table), run more than three times as long, on
both rewards. Figures: `figures/halfcheetah_long/designs_curves_all.png` (the learning curves in one figure, without the two full-view head designs),
`designs.png` (the table as bars), `designs_curves_rescaled.png`
and `designs_curves_standard.png` (learning curve of every design, per seed). Forward speed, mean of the last 3
evaluations. Not the short run continued: exploration is reduced over the first half of a run, so here over
500,000 steps, and hardly any design moves before about 300,000.

| Heads | A head sees | A head votes on | Price of a torque for the head | Speed, rescaled reward | Seeds | Speed, standard reward | Seeds |
|---|---|---|---|---|---|---|---|
| 6 | own joint | all 6 joints (the first design) | own | 1.20 | 1.30, 1.34, 0.98 | 0.96 | 1.13, 1.02, 0.73 |
| 6 | own joint | own joint | own | 0.00 | 0.00, 0.00, 0.00 | 1.34 | 1.41, 1.35, 1.27 |
| 6 | own joint | own joint | task's | 1.42 | 1.44, 1.44, 1.38 | 1.43 | 1.41, 1.34, 1.55 |
| 6 | own leg | own joint | task's | 1.27 | 1.10, 1.43, 1.29 | 1.26 | 1.09, 1.41, 1.28 |
| 6 | own leg | own leg, 3 voters per joint | own, shared by the 3 voters | 1.14 | 1.24, 0.89, 1.28 | 1.46 | 1.43, 1.56, 1.38 |
| 2 | own leg | all 6 joints | own leg's, mean | 0.82 | 0.10, 1.01, 1.33 | 1.70 | 1.86, 1.40, 1.84 |
| 2 | own leg | own leg | task's | 1.42 | 1.51, 1.32, 1.45 | 1.24 | 1.49, 0.75, 1.48 |
| 6 | everything | all 6 joints | own, shared by the 6 voters | 2.90 | 2.83, 2.84, 3.04 | 1.85 | 1.42, 1.41, 2.73 |
| 6 | everything | own joint | task's | 1.80 | 1.45, 1.26, 2.69 | 1.37 | 1.20, 1.64, 1.27 |
| 1 | everything | all 6 joints | task's | 2.10 | 1.48, 1.98, 2.84 | 2.86 | 2.70, 3.17, 2.71 |

One head at the torque price of the leg-vote design (`single_legprice`, rescaled reward): 2.31 (2.90, 1.81, 2.21).

* **With enough steps every design runs, except one.** The exception is a head that alone decides its joint and
  alone pays its whole cost on the rescaled reward (0.00 at every evaluation): there standing still is the better
  choice, as worked out in the short-scale section.
* **The first design runs too** (1.20 on the rescaled reward, 0.96 on the standard one). "The joint heads stand
  still" was a result of the 300,000-step run, not the end state: they start to run after about 500,000 steps and
  reach about 1.2. The votes of the other five heads do overrule a joint's owner in the end.
* **Heads with a partial view level off at 1.1 to 1.5.** Most of them reach this speed by 500,000 to 600,000 steps
  and stay there. The steadiest is six heads that each see and move their own joint at the task's price: 1.42 and
  1.43, within 1.34 to 1.55 in all six runs.
* **Designs that see everything go on to 1.8 to 2.9** and are mostly still rising. So the partial view costs about
  half of the speed; it no longer decides between standing and running.
* **Informed votes with the head reward unchanged** (six leg-view heads voting within their leg) reach 1.14 and
  1.46. This is the design that keeps forward reward and own cost on the same scale inside a head.
* **Which partial design is best depends on the reward:** on the rescaled reward the two "own vote, task's price"
  designs (1.42); on the standard reward the two leg heads that vote on everything (1.70; 0.82 on the rescaled
  reward, where one seed stays at 0.10).
* **No partial-view design reaches one network** (2.10 and 2.86).
* Six full-view heads with the head reward unchanged reach 2.90 on the rescaled reward, in every seed, where one
  head reaches 2.10 (1.48 to 2.84). They have 30,924 weights together and the one head 13,854, so this is not a
  like-for-like comparison.
* Limits: 3 seeds; 3 greedy episodes per evaluation; the full-view arms and the one head have not levelled off.

### Robot arm with on / off targets, long scale, 2026-12-15 (3 seeds, 1,000,000 steps, 30 greedy episodes per point)

The 10-spot setting of the section below, run more than three times as long, to see whether the single network
only needed more time. Bike's rule. Figures: `figures/reacher_long/steps.png`, and `curves_all.png` with every
learning curve in the same axes (also in `figures/reacher_short/`). Mean of the last 10 evaluations.

| Arm | Steps, gamma 0.9 | Seeds | Collected of 5 | Finished | Steps, gamma 0.95 |
|---|---|---|---|---|---|
| one network (DQN) | 145 | 92, 175, 167 | 3.75 | 0.54 | 144 (144, 134, 153) |
| heads, plain sum (HRA+1) | 51 | 49, 53, 52 | 4.88 | 0.96 | 91 (110, 93, 71) |
| heads, hand-coded weight | 52 | 51, 51, 54 | 4.89 | 0.96 | - |
| heads, A: confidence coefficients | 56 | 56, 54, 56 | 4.87 | 0.95 | - |
| heads, B: learned gate | 51 | 54, 50, 49 | 4.90 | 0.97 | - |

* **The gap holds at 1,000,000 steps.** The heads level off at about 51 steps and finish 96% of the episodes. The
  single network does improve with more time (184 steps at 300,000, 145 here) but is still far behind, in every
  seed; its best seed reaches 92.
* **The weight functions still add nothing to the plain sum:** hand-coded 52, B 51, A 56 (A behind in every seed).
* At gamma 0.95 both are slower and the heads are still ahead (91 against 144); neither has levelled off.
* Not comparable with the short run step for step: exploration is reduced over the first half of a run, so here
  over 500,000 steps where the short run takes 150,000.

### Robot arm with on / off targets, short scale, 2026-12-14 (3 seeds, 300,000 steps, 30 greedy episodes per point)

The fruit task with a robot arm: a control task with separate goals. The arm is that of MO-Gymnasium's
`mo-reacher-v4` (two joints, torque -1, 0 or +1 on each: 9 actions), the environment class loaded unmodified.
`reacher_targets.py` adds the fruit rules around it:

* **Spots.** Fixed points the fingertip can reach. 4 spots: the four targets of MO-Reacher, all on one circle.
  10 spots: those four and six more at other distances from the base (3 closer, 3 further).
* **Targets.** Each episode a random half of the spots hold a target (2 of 4, 5 of 10). A target is collected (+1)
  when the fingertip touches it, and is then gone. The episode ends when none is left, or after 200 steps.
* **Start.** The arm starts at rest in a random pose.
* **Score.** Steps until all targets are collected (200 = not finished); fewer is better.
* **Heads.** One per spot. A head sees the arm (6 numbers) and its own bit "my target is there".
* **One network (DQN).** Sees the arm and all bits; has as many weights as the heads together.
* MO-Reacher's own reward (closeness to all four targets at every step) is not used.

Figure: `figures/reacher_short/steps.png`. Mean of the last 10 evaluations. Random play on these tasks: 175 steps
(1.15 of 2 collected) with 4 spots, 195 steps (3.18 of 5) with 10 spots.

**10 spots, 5 targets** (steps; in brackets the three seeds; then targets collected of 5):

| Arm | Bike's rule, gamma 0.9 | Bike's rule, gamma 0.95 | Paper's rule, gamma 0.95 |
|---|---|---|---|
| one network (DQN) | 184 (182, 194, 178); 2.87 | 184 (187, 185, 181); 2.95 | 195 (197, 192, 196); 1.99 (added 2026-12-16) |
| heads, plain sum (HRA+1) | 64 (71, 56, 66); 4.76 | 112 (109, 112, 115); 4.28 | 181 (185, 188, 172); 3.13 |
| heads, hand-coded weight | 67 (73, 61, 67); 4.78 | 105 (104, 111, 101); 4.30 | 173 (178, 176, 165); 3.20 |
| heads, A: confidence coefficients | 73 (74, 75, 71); 4.72 | 127 (122, 133, 125); 4.07 | 176 (180, 179, 170); 3.27 |
| heads, B: learned gate | 62 (64, 61, 62); 4.79 | 113 (107, 87, 145); 4.29 | 174 (180, 179, 162); 3.22 |

**4 spots, 2 targets** (steps; targets collected of 2 is 1.95 or more for every arm under the bike's rule):

| Arm | Bike's rule, gamma 0.9 | Bike's rule, gamma 0.95 | Paper's rule, gamma 0.95 |
|---|---|---|---|
| one network (DQN) | 21 (20, 24, 18) | 21 (20, 22, 21) | 139 (139, 138, 140) (added 2026-12-16) |
| heads, plain sum (HRA+1) | 21 (21, 21, 22) | 28 (22, 32, 31) | 152 (161, 142, 155) |
| heads, hand-coded weight | 23 (24, 21, 25) | 24 (21, 25, 24) | 149 (150, 143, 153) |
| heads, A: confidence coefficients | 21 (22, 21, 22) | 27 (29, 28, 24) | 153 (153, 147, 159) |
| heads, B: learned gate | 21 (20, 20, 24) | 24 (24, 24, 25) | 148 (148, 145, 152) |

Check of the single network with 10 spots (bike's rule; steps, mean of 3 seeds):

| Setting | one network (DQN) | heads, plain sum |
|---|---|---|
| gamma 0.95, learning rate 0.0005 (the default) | 184 | 112 |
| gamma 0.9 | 184 | 64 |
| gamma 0.99 | 198 | 196 |
| learning rate 0.00025 | 177 | 135 |
| learning rate 0.001 | 195 | 166 |

* **With 10 spots the heads learn the task and one network does not.** At gamma 0.9 the heads finish 92% of the
  episodes in 64 steps; the single network stays at the level of random play (184 steps, 2.87 of 5 collected). The
  heads are ahead in every seed, and in four of the five learning settings tried (at gamma 0.99 neither learns).
  This is the first task after the fruit task where the heads beat one network of the same size.
* **With 4 spots there is nothing to gain:** one network learns it as well as the heads (21 steps). Only 6
  placements of the targets exist there; with 10 spots there are 252.
* **So it is not "control" that stopped the heads on HalfCheetah.** A control task with separate goals, many
  combinations of them, and heads that are often irrelevant behaves like the fruit task.
* **The weight functions do not improve on the plain sum here.** At gamma 0.9: plain sum 64, hand-coded 67, B 62,
  A 73. A is behind the plain sum in every seed at both discount factors. B's gate stays open for heads whose
  target is gone (weight 0.84), so B acts like the plain sum.
* Likely reason (my reading, not tested): a head sees its own bit, so once its target is gone its Q-values are
  nearly flat and it already adds almost nothing to the sum. A shows this: it gives those heads a weight of 0.06.
* **Own play against the paper's rule, for the one network, HRA+1 and A (2026-12-16).** Figure:
  `figures/reacher_short/own_play_vs_paper.png`. For this the one network was also run with the paper's rule (it then
  learns the value of random play from random play, as the heads do), and the paper's rule was also run at gamma
  0.9. Steps, mean of 3 seeds, own play / paper's rule:

  | Setting | Discount | one network (DQN) | HRA+1 | A |
  |---|---|---|---|---|
  | 4 spots, 2 targets | 0.95 | 21 / 139 | 28 / 152 | 27 / 153 |
  | 4 spots, 2 targets | 0.9 | 21 / 149 | 21 / 158 | 21 / 152 |
  | 10 spots, 5 targets | 0.95 | 184 / 195 | 112 / 181 | 127 / 176 |
  | 10 spots, 5 targets | 0.9 | 184 / 195 | 64 / 184 | 73 / 180 |

  Own play is better for every arm in every setting. With the paper's rule nothing gets far from random play (175
  steps with 4 spots, 195 with 10), at either discount factor. Under the paper's rule A is a few steps ahead of
  HRA+1 with 10 spots (176 against 181, and 180 against 184) and the heads are ahead of the one network there (195),
  but all of these are close to not finishing at all.
* **The paper's rule (learning from random play) fails on the arm:** every arm, the one network included, stays close
  to random play (139 to 195 steps). The fingertip of a randomly driven arm moves 0.03 per step on average, more than the touch distance
  of 0.02, so "what happens next under random play" says little about how to reach a target.
* Limits: 3 seeds, 300,000 steps; with 10 spots every head arm is still improving at the end, and the single
  network may only be slower. One task size shows the gap; sizes between 4 and 10 spots were not run.

### Four-room, collect-only control, short scale, 2026-12-14 (3 seeds, 300,000 steps, 20 greedy episodes per point)

A control for the reading of the next section ("the goal reward is why the heads lose"), not a new task: with the
goal reward gone this is the fruit task on the Four-room map. The fruit-style version (6 random items, random
start) with `--collect-only`: the goal pays nothing, and an episode also ends when all 6 items are collected. The
goal cell still ends the episode, as in the environment. Best return 6.
Figure: `figures/fourroom_short/return_co.png`. Mean of the last 10 evaluations.

| Learning | Arm | Items (of 6) | Seeds | All 6 collected | Ended at the goal cell | Steps |
|---|---|---|---|---|---|---|
| Paper's rule, gamma 0.99 | heads, plain sum (HRA+1) | 3.55 | 3.87, 3.88, 2.89 | 0.24 | 0.00 | 161 |
| Paper's rule, gamma 0.99 | heads, hand-coded weight | 3.90 | 4.19, 4.17, 3.32 | 0.33 | 0.00 | 145 |
| Paper's rule, gamma 0.99 | heads, A | 3.84 | 4.35, 4.19, 2.98 | 0.30 | 0.00 | 150 |
| Paper's rule, gamma 0.99 | heads, B | 3.92 | 4.29, 4.15, 3.32 | 0.33 | 0.00 | 145 |
| Bike's rule, gamma 0.95 | one network (DQN) | 4.69 | 4.58, 4.51, 4.99 | 0.53 | 0.00 | 114 |
| Bike's rule, gamma 0.95 | heads, plain sum | 2.33 | 2.24, 2.69, 2.08 | 0.05 | 0.00 | 192 |
| Bike's rule, gamma 0.95 | heads, hand-coded weight | 2.40 | 2.49, 1.94, 2.77 | 0.08 | 0.00 | 187 |
| Bike's rule, gamma 0.95 | heads, A | 2.11 | 2.08, 1.90, 2.35 | 0.06 | 0.00 | 191 |
| Bike's rule, gamma 0.95 | heads, B | 2.49 | 2.76, 2.65, 2.07 | 0.09 | 0.00 | 185 |
| Bike's rule, gamma 0.85 | one network (DQN) | 4.56 | 4.41, 4.70, 4.58 | 0.47 | 0.00 | 123 |
| Bike's rule, gamma 0.85 | heads, plain sum | 4.26 | 4.42, 3.82, 4.54 | 0.35 | 0.00 | 144 |
| Bike's rule, gamma 0.85 | heads, hand-coded weight | 4.43 | 4.76, 4.24, 4.29 | 0.40 | 0.00 | 136 |
| Bike's rule, gamma 0.85 | heads, A | 4.53 | 4.42, 4.23, 4.96 | 0.37 | 0.00 | 140 |
| Bike's rule, gamma 0.85 | heads, B | 4.16 | 4.35, 4.18, 3.94 | 0.24 | 0.00 | 161 |

* **The goal reward explains the rushing, not the gap to one network.** Without it no arm ends at the goal cell any
  more (0% against 75% to 96% before). But the heads still do not beat the DQN: 3.6 to 3.9 items under the paper's
  rule and 2.1 to 2.5 under the bike's rule with gamma 0.95, against 4.7 for the DQN. So the reading of the next
  section is only part of the story.
* **With gamma 0.85 the heads are level with the DQN** (4.2 to 4.5 against 4.6) and learn faster at first: they are
  ahead until about 200,000 steps (figure), then the DQN catches up.
* **No arm solves the task in 300,000 steps:** the best, the DQN, collects all 6 items in about half the episodes.
* **The weights help under the paper's rule, in every seed.** The heads of a seed are the same for all arms there.
  Hand-coded gains 0.3 to 0.4 items over the plain sum, B 0.3 to 0.4, A 0.1 to 0.5, and all 6 items are collected
  in 30% to 33% of the episodes against 24%. This is the fruit task's result again, smaller.
  Under the bike's rule there is no steady gain (B is below the plain sum at gamma 0.85).
* **What this leaves open about the fruit task.** On the fruit board the heads were compared with the DQN of the
  paper's Keras code. The single network of this code (`single=True` in `agent.py`, the arm `dqn` here) has not
  been run on the fruit board, so the two tasks are not yet compared with the same DQN.

### Four-room, fruit-style version, short scale, 2026-12-14 (3 seeds, 300,000 steps, 20 greedy episodes per point)

Four-room as it comes is the same in every episode, and one network learns its one route (next section). Here
episodes differ, as in the fruit task: a random 6 of the 12 items are there and the agent starts at a random free
cell (`--items 6 --random-start`). The map, the moves and the rewards stay the environment's own; only the state an
episode starts from changes. Best return 9 (6 items + 3 at the goal). Evaluation: 20 greedy episodes from a fixed
list of starting states, the same for every arm, seed and time.
Figure: `figures/fourroom_short/return_fs.png`. Mean of the last 10 evaluations.

| Learning | Arm | Return (best 9) | Seeds | Items (of 6) | Goal reached | Steps |
|---|---|---|---|---|---|---|
| Paper's rule, gamma 0.99 | heads, plain sum (HRA+1) | 4.11 | 4.42, 4.17, 3.75 | 1.85 | 0.75 | 62 |
| Paper's rule, gamma 0.99 | heads, hand-coded weight | 4.34 | 4.68, 4.27, 4.07 | 1.88 | 0.82 | 50 |
| Paper's rule, gamma 0.99 | heads, A | 4.25 | 4.59, 4.34, 3.80 | 1.72 | 0.84 | 45 |
| Paper's rule, gamma 0.99 | heads, B | 4.39 | 4.70, 4.29, 4.19 | 1.90 | 0.83 | 48 |
| Bike's rule, gamma 0.95 | one network (DQN) | 5.71 | 5.55, 5.88, 5.71 | 3.52 | 0.73 | 77 |
| Bike's rule, gamma 0.95 | heads, plain sum | 3.82 | 3.89, 4.04, 3.55 | 1.42 | 0.80 | 52 |
| Bike's rule, gamma 0.95 | heads, hand-coded weight | 3.98 | 4.03, 4.03, 3.88 | 1.59 | 0.79 | 55 |
| Bike's rule, gamma 0.95 | heads, A | 3.50 | 3.38, 3.62, 3.51 | 1.14 | 0.79 | 53 |
| Bike's rule, gamma 0.95 | heads, B | 3.93 | 3.92, 4.13, 3.74 | 1.34 | 0.86 | 40 |
| Bike's rule, gamma 0.85 | one network (DQN) | 4.97 | 4.87, 4.98, 5.06 | 2.36 | 0.87 | 43 |
| Bike's rule, gamma 0.85 | heads, plain sum | 4.51 | 4.48, 4.33, 4.72 | 1.66 | 0.95 | 25 |
| Bike's rule, gamma 0.85 | heads, hand-coded weight | 4.60 | 4.53, 4.52, 4.75 | 1.83 | 0.92 | 31 |
| Bike's rule, gamma 0.85 | heads, A | 4.44 | 4.52, 4.10, 4.69 | 1.59 | 0.95 | 25 |
| Bike's rule, gamma 0.85 | heads, B | 4.52 | 4.72, 4.33, 4.52 | 1.63 | 0.96 | 22 |

* **The task is now hard for one network too, but it is still ahead of the heads.** The DQN no longer solves it
  (5.7 of 9 with gamma 0.95, where it gains little after 200,000 steps); every head arm stops at 3.5 to 4.6.
* **The heads go to the goal too early.** They reach the goal in 75% to 96% of the episodes with fewer than 2 of
  the 6 items collected. Their curves gain less than 0.6 after the first 100,000 steps under all three settings,
  so more training is unlikely to be what is missing. The DQN collects 3.5 items before it goes to the goal.
* **Reading (not tested):** the goal pays 3 and ends the episode, an item pays 1. In the sum of the heads the goal
  head outvotes the item heads, and no head can say "items first, goal last", because that depends on which items
  are left and each head sees only its own item. The fruit task has no such reward: there the episode ends when
  the fruits are gone.
* **The weights give a small, steady gain under the paper's rule.** The heads of a seed are the same for all arms
  there. Hand-coded and B are above the plain sum in all three seeds (by 0.1 to 0.4), A too (by 0.05 to 0.2); all
  three end the episode in fewer steps (45 to 50 against 62). Under the bike's rule they make no clear difference, and A is
  below the plain sum at gamma 0.95.

The version without the goal reward (the section above) tests this reading: it explains the rushing but not
the whole gap. Not done: longer runs.

### Four-room, short scale, 2026-12-14 (3 seeds, 300,000 steps, one greedy episode every 3,000 steps)

A task chosen because it looks like the fruit task and was built by others: `four-room-v0` of MO-Gymnasium,
imported unmodified. A 13 x 13 map of four rooms, the agent starts bottom-left, 12 items lie at fixed cells (+1
each), the goal cell top-right ends the episode (+3, the sum of the environment's three reward components), at most
200 steps. Best return 15. The observation is the position and 12 bits "item collected". Nothing is random.
12 item heads (position + own bit) and one goal head (position); `fourroom.py` describes the arms. `dqn` is one
network that sees everything, with as many hidden units as all heads together.
Figure: `figures/fourroom_short/return.png`. Mean of the last 10 evaluations.

| Learning | Arm | Return (best 15) | Seeds | Items (of 12) | Goal reached | Steps |
|---|---|---|---|---|---|---|
| Paper's rule, gamma 0.99 | heads, plain sum (HRA+1) | 6.5 | 6.9, 4.5, 8.1 | 5.3 | 0.40 | 133 |
| Paper's rule, gamma 0.99 | heads, hand-coded weight | 7.2 | 6.9, 4.8, 9.8 | 5.4 | 0.60 | 102 |
| Paper's rule, gamma 0.99 | heads, A | 6.7 | 7.4, 5.0, 7.7 | 4.7 | 0.67 | 88 |
| Paper's rule, gamma 0.99 | heads, B | 7.8 | 7.5, 4.7, 11.3 | 6.0 | 0.60 | 105 |
| Bike's rule, gamma 0.99 | one network (DQN) | 4.8 | 4.5, 5.6, 4.4 | 4.8 | 0.00 | 200 |
| Bike's rule, gamma 0.99 | heads, plain sum | 2.4 | 4.0, 1.9, 1.4 | 2.4 | 0.00 | 200 |
| Bike's rule, gamma 0.99 | heads, hand-coded weight | 2.6 | 0.2, 5.7, 2.0 | 2.6 | 0.00 | 200 |
| Bike's rule, gamma 0.99 | heads, A | 0.9 | 1.0, 0.8, 0.8 | 0.9 | 0.00 | 200 |
| Bike's rule, gamma 0.99 | heads, B | 3.2 | 1.0, 2.4, 6.2 | 3.2 | 0.00 | 200 |
| Bike's rule, gamma 0.95 | one network (DQN) | 14.5 | 14.6, 14.3, 14.6 | 11.6 | 0.97 | 72 |
| Bike's rule, gamma 0.95 | heads, plain sum | 8.8 | 9.3, 9.0, 8.0 | 8.7 | 0.03 | 195 |
| Bike's rule, gamma 0.95 | heads, hand-coded weight | 8.5 | 10.3, 4.3, 10.8 | 8.5 | 0.00 | 200 |
| Bike's rule, gamma 0.95 | heads, A | 3.3 | 3.5, 3.1, 3.3 | 2.8 | 0.17 | 171 |
| Bike's rule, gamma 0.95 | heads, B | 8.6 | 6.9, 9.7, 9.2 | 7.0 | 0.53 | 116 |
| Bike's rule, gamma 0.85 | one network (DQN) | 8.9 | 9.0, 9.0, 8.7 | 6.0 | 0.97 | 49 |
| Bike's rule, gamma 0.85 | heads, plain sum | 8.5 | 9.5, 8.7, 7.4 | 7.4 | 0.37 | 147 |
| Bike's rule, gamma 0.85 | heads, hand-coded weight | 7.8 | 7.8, 9.6, 6.1 | 5.4 | 0.80 | 71 |
| Bike's rule, gamma 0.85 | heads, A | 7.6 | 8.4, 7.4, 7.0 | 7.0 | 0.20 | 170 |
| Bike's rule, gamma 0.85 | heads, B | 8.3 | 8.0, 8.8, 8.0 | 6.3 | 0.67 | 88 |

Paper's rule = data from random play, each head evaluates random play. Bike's rule = the agent's own play, each
head evaluates the action taken. The first two blocks use the fruit task's settings (gamma 0.99, learning rate
0.001); the two lower gammas were added after the first two failed and use learning rate 0.0005.

* **One network solves this task and the heads do not.** With gamma 0.95 the DQN collects 11.6 of the 12 items and
  reaches the goal in 72 steps (return 14.5) in every seed. No head arm comes close under any setting: the best are
  around 8 to 9, and they mostly do not reach the goal.
* **Why one network finds it easy:** every episode is the same. All 12 items are there at the start, at the same
  cells, from the same start cell, so one good route is enough and the network only has to learn that route. In the
  fruit task 5 of 10 cells get a fruit at random and the start is random, which is what makes it hard for one
  network. Four-room as it comes does not have that.
* **Paper's rule:** the heads learn slowly and are still rising at the end (figure). Random play from one fixed
  start cell rarely gets far: an item in the far rooms is collected in about 10% of the random episodes and the
  goal is reached in 4%, so the far heads see little data. On the fruit board the start cell is random.
* **The weights help a little under the paper's rule.** Under this rule the heads of a seed are the same for all
  arms, so the comparison is paired. Hand-coded and B are at or above the plain sum in each seed (hand-coded 6.9,
  4.8, 9.8 and B 7.5, 4.7, 11.3 against 6.9, 4.5, 8.1); A is above in two seeds of three. They also end the
  episode sooner (88 to 105 steps against 133). The differences are small next to the spread between seeds.
* **Bike's rule:** gamma 0.99 fails for every arm, the DQN included, as it did on the fruit task. With gamma 0.95
  and 0.85 the heads reach 8 to 9 and the weights do not improve on the plain sum; A is clearly worse at 0.95.
  With gamma 0.85 the DQN goes to the goal early (6 items, 49 steps): items far from its route are discounted away.
* The greedy episode is one deterministic walk, and most evaluations of the head arms end stuck at the 200-step
  limit rather than at the goal, so single evaluations jump; the table averages 10 of them.

Not done: runs longer than 300,000 steps (the paper's rule is still rising). The version where the items present
and the start cell change from episode to episode is the section above.

### Swapping the learning rules between the two tasks, short scale, 2026-12-13 (3 seeds)

The fruit task and the bike differ in the learning rule as well as in the game. A rule has two parts:

| Rule | Data | What each head evaluates |
|---|---|---|
| fruit (the paper) | uniformly random play | the random policy: `r_k + gamma * mean_a' Q_k(s', a')` |
| bike | the agent's own play (epsilon-greedy) | the action the agent takes: `r_k + gamma * Q_k(s', a*)` |

The question: do the weights help on fruit and not on the bike because of the rule, or because of the task?
Options `--rule` of `train.py` and `bike_heads.py`; nothing else changes.

**Fruit task, 10 options and 5 fruits.** Steps per evaluation episode, mean of the last 10 evaluations (300 is the
time limit). Seeds in brackets.

| Data | Heads evaluate | gamma, lr | plain sum | hand-coded | A | B |
|---|---|---|---|---|---|---|
| random | random policy (fruit rule) | 0.99, 0.001 | 68 (65, 80, 61) | 53 (43, 59, 55) | 52 (52, 59, 45) | 53 (43, 59, 55) |
| own play | action taken (bike rule) | 0.99, 0.001 | 292 (292, 284, 300) | 290 (297, 289, 282) | 298 (296, 299, 299) | 298 (297, 299, 297) |
| random | action taken | 0.99, 0.001 | 300 (300, 300, 300) | 299 (300, 299, 297) | 300 (300, 300, 300) | 300 (300, 300, 300) |
| own play | action taken (bike rule) | 0.85, 0.0005 | 93 (115, 77, 87) | 76 (74, 87, 68) | 81 (80, 84, 79) | 83 (95, 82, 72) |
| random | action taken | 0.85, 0.0005 | 154 (139, 178, 143) | 122 (115, 92, 157) | 98 (101, 103, 88) | 166 (140, 171, 187) |

* **With the fruit task's own settings the bike's rule does not learn the task at all**: every arm stays at the
  time limit and eats 1 to 3 fruits. The same happens with 10 / 8 and 20 / 10 (296 to 300 steps). Random data with
  the bike's target fails as well, so it is the target, not the data.
* **This is the task, not a fault of the code.** The HRA paper tuned DQN on this task to gamma 0.85 and learning
  rate 0.0005. With those two values the plain sum reaches 154 steps on random data, the level of the paper's DQN
  in the Keras runs (169, 153, 141).
* **With those values the weights still help under the bike's rule.** On random data A saves 38, 75 and 55 steps
  (all three seeds). On the agent's own play A saves 35, -7 and 8, the hand-coded gate 41, -10 and 20, B 20, -5
  and 15: a gain on average and in two seeds of three.
* B's gate has not closed in these runs (weight for an absent fruit 0.40 and 0.53), and on random data it does not
  help (166 against 154).
* The bike's rule is still behind the paper's rule on this task: its best plain sum is 93 steps against 68.

**Fruit task, own play against the paper's rule, with one network (added 2026-12-16).** Figure:
`figures/grid_short/fruit_own_play_vs_paper.png` (`make_fruit_rules_figure.py`); in it the bike's rule is called
"own play". New runs: the paper's rule at gamma 0.85 (the row "not done" before), and one network that sees the
position and all 10 bits and has the hidden units of all heads together (250), `--arm dqn` of `train.py`, under
both rules. Steps, mean of the last 10 evaluations, seeds in brackets; then fruit eaten of 5.

| gamma, lr | Arm | Own play | Paper's rule |
|---|---|---|---|
| 0.99, 0.001 | one network (DQN) | 300 (300, 300, 300); 0.03 | 191 (180, 198, 194); 3.62 |
| 0.99, 0.001 | plain sum (HRA+1) | 292 (292, 284, 300); 1.19 | 68 (65, 80, 61); 4.75 |
| 0.99, 0.001 | A | 298 (296, 299, 299); 0.97 | 52 (52, 59, 45); 4.84 |
| 0.85, 0.0005 | one network (DQN) | 64 (65, 68, 58); 4.71 | 275 (276, 275, 273); 2.26 |
| 0.85, 0.0005 | plain sum (HRA+1) | 93 (115, 77, 87); 4.45 | 240 (242, 229, 248); 3.17 |
| 0.85, 0.0005 | A | 81 (80, 84, 79); 4.46 | 233 (232, 228, 240); 3.28 |

* **Neither rule wins on the fruit task; each needs its own discount factor.** The paper's rule works at gamma
  0.99 and is slow at 0.85 (233 to 275 steps, still improving). Own play works at 0.85 and learns nothing at 0.99.
  On the arm, own play won at both discount factors tried (0.9 and 0.95).
* **Best of each rule:** paper's rule 52 (A), 68 (plain sum), 191 (one network); own play 64 (one network), 81 (A),
  93 (plain sum).
* **The heads matter under the paper's rule only.** There they are far ahead of the one network (68 against 191).
  Under own play the one network is as good as the heads or better (64 against 93 and 81).
* **A is ahead of the plain sum in the three cells where anything is learned** (by 7 to 16 steps on average: in
  every seed under the paper's rule, where the heads are the same, and in two seeds of three under own play).
* Check of the new arm: with random play and the maximum over the next actions (`--rule control_random`, gamma
  0.85) it is the paper's DQN, and reaches 139 steps (137, 150, 131); the Keras runs of the paper's code reach 154
  (169, 153, 141).
* Limits: 3 seeds, 1000 episodes, one board size, and only these two pairs of gamma and learning rate.

**Bike, absolute-lane heads.** Greedy return, mean of the last 3 evaluations. Under the fruit's rule the weights
only enter the action choice, so all head arms of a seed share exactly the same heads (checked on the saved
networks) and the comparison is paired, as on the fruit task.

| Level | Arm | Bike rule | Fruit rule | Fruit rule, seeds |
|---|---|---|---|---|
| 1 | one head (DQN) | 4850 | 4613 | 4512, 4588, 4739 |
| 1 | lane heads, plain sum | 4067 | 2447 | 2512, 158, 4671 |
| 1 | hand-coded "near lanes" weight | -1586 | -2760 | -2653, -2987, -2640 |
| 1 | A (fruit formula) | 3000 | -2561 | -1925, -3364, -2396 |
| 1 | B | 2285 | 2002 | 1493, -162, 4676 |
| 2 | one head (DQN) | 3544 | -804 | -546, -1181, -686 |
| 2 | lane heads, plain sum | 3366 | -1079 | -606, -914, -1717 |
| 2 | A (fruit formula) | 3482 | -3185 | -2520, -3771, -3265 |
| 2 | B | 3377 | -1279 | -910, -961, -1967 |
| 4.1 | one head (DQN) | 4501 | -4817 | -5037, -5001, -4412 |
| 4.1 | lane heads, plain sum | 4355 | -1730 | -692, -3274, -1225 |
| 4.1 | A (fruit formula) | 4300 | -3938 | -3381, -4153, -4280 |
| 4.1 | B | 4419 | -2647 | -1740, -3540, -2662 |

* **The fruit's rule learns level 1 only.** There a single head reaches 4613. At levels 2 and 4.1 every arm fails
  (16 to 53 hole falls per episode): choosing well against the value of random play does not handle speed or
  balance.
* **The weights do not help on the bike under the fruit's rule either.** On identical heads, A is worse than the
  plain sum in all 9 runs, the hand-coded "near lanes" weight in all 9, and B is lower in 8 of 9 (on average by 450 at
  level 1, 200 at level 2 and 900 at level 4.1). B's lane weights stay at 0.87 to 1.0; only the progress head
  drops, to 0.54 to 0.71 at levels 2 and 4.1.

**Reading.** The weights help on the fruit task under both rules (where the rule learns the task at all) and on the
bike under neither. So the benefit goes with the task, not with the learning rule. The fruit side rests on 3 seeds
and one board size, and with the agent's own play the gain shows in two seeds of three, so it needs more runs. The guess that it came from
evaluating a random policy is not supported. What the fruit task has and the bike does not: a head whose fruit is
gone has nothing left to say, and that fact is in the head's own view.

Not done: the bike-rule fruit runs at more than one board size and at paper scale.

### Weight functions A and B on the bike, short scale, 2026-12-13 (3 seeds; 150,000 steps at level 1, 300,000 above)

The absolute-lane heads (with progress, speed and balance heads, all voting) and a weight per head in the action
choice and in the action the heads evaluate. `bike_heads.py` gives the formulas. Figure:
`figures/bike_short/weights.png`. Return = mean of the last 3 evaluations.

| Level | Arm | Return | Seeds | Hole falls (seeds) |
|---|---|---|---|---|
| 1 | one head, whole observation (DQN) | 4850 | 4879, 4833, 4837 | 0.2, 0.6, 0.6 |
| 1 | lane heads, plain sum | 4067 | 2877, 4801, 4524 | 13.6, 0.9, 2.8 |
| 1 | A: confidence coefficients (fruit formula) | 3000 | 4696, -271, 4574 | 1.6, 34.1, 2.5 |
| 1 | A with each margin divided by the head's own average | 1039 | 4828, -856, -854 | 0.6, 37.8, 37.8 |
| 1 | B: learned gate | 2285 | 2737, 4680, -562 | 14.6, 1.7, 35.9 |
| 2 | one head, whole observation (DQN) | 3544 | 3506, 3610, 3515 | 0.1, 0.1, 0.0 |
| 2 | lane heads, plain sum | 3366 | 3140, 3436, 3522 | 3.2, 1.3, 0.7 |
| 2 | A: confidence coefficients (fruit formula) | 3482 | 3444, 3576, 3426 | 1.4, 0.5, 0.8 |
| 2 | A with each margin divided by the head's own average | -32 | -1095, 3756, -2756 | 31.9, 0.9, 43.6 |
| 2 | B: learned gate | 3377 | 3270, 3356, 3505 | 1.9, 1.1, 0.9 |
| 4.1 | one head, whole observation (DQN) | 4501 | 4490, 4541, 4472 | 0.5, 0.2, 0.3 |
| 4.1 | lane heads, plain sum | 4355 | 4333, 4376, 4357 | 1.6, 1.3, 1.6 |
| 4.1 | A: confidence coefficients (fruit formula) | 4300 | 4434, 4144, 4322 | 1.0, 2.9, 1.8 |
| 4.1 | A with each margin divided by the head's own average | 2167 | 4356, 4358, -2213 | 2.4, 2.5, 42.0 |
| 4.1 | B: learned gate | 4419 | 4486, 4337, 4433 | 0.7, 1.5, 1.0 |

Mean weight over the evaluation steps (last 3 evaluations, mean of the seeds). For a lane head the weight is split
by where its lane is: the bike's lane, a neighbouring lane, or further away.

| Level | Arm | Own lane | Next lane | Further lane | Progress | Speed | Balance |
|---|---|---|---|---|---|---|---|
| 1 | A (fruit formula) | 0.65 | 0.74 | 0.08 | 0.08 | | |
| 1 | A, own average | 0.57 | 0.63 | 0.06 | 0.42 | | |
| 1 | B | 0.95 | 0.90 | 0.79 | 0.93 | | |
| 2 | A (fruit formula) | 0.61 | 0.65 | 0.05 | 0.69 | 0.34 | |
| 2 | A, own average | 0.60 | 0.65 | 0.10 | 0.49 | 0.41 | |
| 2 | B | 0.95 | 0.98 | 0.95 | 0.96 | 0.82 | |
| 4.1 | A (fruit formula) | 0.61 | 0.69 | 0.07 | 0.76 | | 0.13 |
| 4.1 | A, own average | 0.59 | 0.66 | 0.10 | 0.46 | | 0.39 |
| 4.1 | B | 0.94 | 0.97 | 0.87 | 0.97 | | 0.67 |

* **Neither weight function improves on the plain sum here.** At levels 2 and 4.1, A in its fruit form and B are
  level with it: the differences (about +115 and -55 for A, +10 and +65 for B) are inside the spread of the seeds.
  None of them reaches the single head.
* **Dividing a margin by the head's own average made A worse.** That change was proposed because the heads have
  different reward sizes. It fails in 5 of 9 runs (32 to 44 falls per episode); the fruit formula fails in 1 of 9.
* **Level 1 is unstable for every head arm**, the plain sum included (at least one of three seeds is far below the
  others for the plain sum, for A and for B). This is the level where the progress head's view is constant.
* **A gives the far lanes almost no weight** (0.05 to 0.10, against about 0.6 to 0.75 for the bike's lane and its
  neighbours) at every level, with either formula. A at level 1 also closes the progress head (0.08), the head
  found to be noise there; it still has an unstable seed.
* **B barely moves.** Its weights stay between about 0.8 and 1.0 except for the balance head (0.67). A likely reason,
  not tested: with every head evaluating the action the agent takes, the plain sum already fits the total reward,
  so the gate's error is small at weight 1. On the fruit task the heads evaluate a random policy instead.
* The failed runs never learned; they did not collapse late (their best evaluation is below 700).

### Fruit grid, paper scale, 2026-12-13 (5 seeds, 5000 episodes, 100 evaluation episodes per point)

The grid of the short run below at paper scale. Figure: `figures/grid_paper/grid.png`. Steps per evaluation
episode, mean of the last 50 evaluations (the window of the paper-scale table further down).

| Options | Fruits | plain sum | hand-coded | A | B | saved by A (seeds) | saved by B (seeds) | B weight, fruit absent |
|---|---|---|---|---|---|---|---|---|
| 5 | 3 | 40 | 28 | 35 | 29 | 5, 5, 7, 3, 5 | 9, 13, 10, 6, 21 | 0.04 |
| 10 | 2 | 58 | 51 | 55 | 52 | 2, 4, 3, 2, 4 | 4, 11, 8, 4, 4 | 0.02 |
| 10 | 5 | 66 | 52 | 54 | 52 | 9, 12, 16, 9, 13 | 12, 14, 18, 13, 13 | 0.11 |
| 10 | 8 | 97 | 72 | 71 | 75 | 25, 27, 25, 29, 25 | 23, 22, 19, 27, 20 | 0.23 |
| 20 | 5 | 86 | 72 | 74 | 73 | 15, 14, 9, 11, 11 | 13, 11, 11, 16, 11 | 0.07 |
| 20 | 10 | 83 | 58 | 56 | 60 | 26, 25, 28, 25, 29 | 23, 18, 25, 22, 27 | 0.17 |

* **Check.** The 10 / 5 row reproduces the earlier paper-scale run exactly, seed by seed.
* **A and B save steps in every seed of every setting** (30 of 30 runs each). A saves 2 to 4 steps with 2 of
  10 fruits and 25 to 29 with 8 of 10.
* **The gain grows with the number of fruits per episode**, as in the short run: with 10 options A saves about 3,
  12 and 26 steps for 2, 5 and 8 fruits; with 20 options 12 and 27 for 5 and 10 fruits.
* **A matches the hand-coded gate when there are many fruits** (10 / 8, 20 / 10: within 2 steps) and is behind it
  when there are few (5 / 3: 35 against 28).
* **The short run's two weak points are gone with more training.** The 10 / 2 setting now gains in every seed, and
  B's gate has closed there (0.02; it was 0.49 after 1000 episodes).
* **B's gate drifts open late in the settings with many fruits** (weight for an absent fruit 0.23 at 10 / 8 and
  0.17 at 20 / 10), the drift already noted for the paper setting. There B ends about 4 steps behind A.

### HalfCheetah joint heads, short scale, 2026-12-13 (3 seeds, 300,000 steps, 3 greedy episodes per evaluation)

HalfCheetah-v4 with discrete torques (-1, 0, +1 per joint). Six heads, one per joint; a head sees the torso and its
own joint and votes on all six joints. Rescaled reward (the user's requirement that forward reward and a joint's own
control cost have the same scale): `r_j = forward / 0.78 - cost_j / 0.047`, the two standard deviations measured
once under a random policy and fixed. The task (mean of the six) is HalfCheetah with a control-cost weight of 0.28
where the standard is 0.1. `halfcheetah_heads.py` describes the arms.
Figure: `figures/halfcheetah_short/joint_heads.png`. Learning curves per seed, one panel per arm:
`curves_eval.png` (greedy evaluation) and `curves_train.png` (training episodes) in the same folder, from
`make_halfcheetah_curves.py`. One figure per trial with all options in the same axes: `compare_seed0.png`,
`compare_seed1.png`, `compare_seed2.png`, and `compare_mean.png` for the mean over the trials. Mean of the last 3 evaluations.

| Arm | Forward speed | Seeds | Torque use | Task return | Standard return |
|---|---|---|---|---|---|
| 6 joint heads, rescaled reward | 0.06 | 0.10, 0.04, 0.03 | 0.08 | -104 | 8 |
| 6 joint heads + weight function A, rescaled reward | 0.05 | 0.10, 0.01, 0.03 | 0.02 | 25 | 37 |
| 6 joint heads that see everything, rescaled reward (added 2026-12-14) | 1.07 | 1.27, 1.13, 0.80 | 0.24 | 854 | 922 |
| 2 leg heads, rescaled reward (added 2026-12-14) | 0.64 | 0.43, 0.75, 0.73 | 0.19 | 421 | 526 |
| one head, rescaled reward | 0.95 | 0.79, 1.17, 0.89 | 0.31 | 559 | 763 |
| 6 joint heads, standard reward | 0.25 | 0.29, 0.44, 0.02 | 0.63 | -1012 | -125 |
| 6 joint heads that see everything, standard reward (added 2026-12-14) | 0.91 | 0.94, 0.90, 0.88 | 0.51 | 67 | 597 |
| 2 leg heads, standard reward (added 2026-12-14) | 0.74 | 0.99, 0.65, 0.57 | 0.65 | -428 | 350 |
| one head, standard reward | 1.75 | 1.48, 1.97, 1.82 | 0.64 | 880 | 1368 |
| 6 joint heads, own vote, rescaled reward (added 2026-12-14) | 0.00 | 0.00, 0.00, 0.00 | 0.00 | 1 | 1 |
| 6 joint heads, own vote, joint pays the task's price, rescaled reward (added 2026-12-14) | 0.75 | 1.27, 0.54, 0.44 | 0.29 | 335 | 573 |
| 6 joint heads, own vote, standard reward (added 2026-12-14) | 0.24 | 0.42, 0.19, 0.13 | 0.15 | -1 | 156 |
| 6 joint heads, own vote, joint pays the task's price, standard reward (added 2026-12-14) | 0.84 | 0.76, 0.67, 1.09 | 0.47 | 76 | 557 |

Torque use is the share of joints with a non-zero torque. Task return is in the rescaled reward, standard return in
the environment's own reward; both are reported for every arm.

* **The joint heads do not learn to run.** On the rescaled reward they stop using torque and stand still (speed
  0.06, torque use 0.08) in all three seeds.
  **Corrected on 2026-12-15:** this holds for 300,000 steps only. With 1,000,000 steps the same heads run at 1.20
  (see "HalfCheetah, every head design, long scale"). The bullets of this section describe the short run.
* **The rescaled reward is not the reason.** One head on the same reward learns to run in every seed (speed 0.95,
  still rising at the end of the run), and the joint heads on the standard reward do not run either: they use as
  much torque as the single head (0.63) but move at 0.25.
* **The rescaled reward does what was expected to a single head:** it moves at about half the speed with about half
  the torque of the standard reward (0.95 against 1.75; 0.31 against 0.64).
* **Weight function A does not rescue the joint heads** (speed 0.05). It is used per head and joint here: the head
  most decided about a joint counts fully for that joint.
* **The narrow view is what stops the joint heads (arms `joints_full`, `joints_full_standard`, 2026-12-14).** The
  same six heads with the same six rewards, each now reading all 17 numbers, learn to run in every seed: speed 1.07
  on the rescaled reward, where the narrow heads reach 0.06 and one head 0.95. So a separate reward per joint is
  not the problem. A head that sees one joint cannot tell what earns the forward reward, which depends on all six.
* On the standard reward the full-view heads also run (0.91 against 0.25 for the narrow heads) but stay behind one
  head (1.75).
* With the full view the six heads are close to one DQN split in six: every head sees the same thing, and with all
  weights 1 their mean follows the ordinary update. They have 30,924 weights together, one head has 13,854.
* **Two leg heads, a wider partial view, learn to run (arms `legs`, `legs_standard`, 2026-12-14).** A head sees the
  torso and the three joints of its own leg (11 of the 17 numbers) and learns the forward reward minus the cost of
  its own three joints. The two heads together have as many weights as the one head (13,836 and 13,854).
  On the rescaled reward they reach 0.64 where the six joint heads reach 0.06 and one head 0.95. They start later
  than one head: every seed first passes a speed of 1.0 in the last 75,000 steps, so the mean of the last 3
  evaluations still mixes standing and running, and the run is too short to say where they end.
  On the standard reward they reach 0.74 (six joint heads 0.25, one head 1.75).
* 300,000 steps is short for this task (the earlier baselines ran 1,000,000), and runs are sensitive: the same seed
  with the average computed in another order of operations (same numbers up to rounding) gives another curve.
  Repeating 10 of the joint-head runs that way gave the same picture (narrow 0.05, full view 1.05; standard reward
  0.46 in the one narrow run repeated, full view 0.97).

**Why the joint heads stand still: what the trained heads vote (`halfcheetah_votes.py`, 2026-12-14).** Every head
gives Q-values for every joint. For each joint, its owner (the head that sees the joint and pays for its torque) is
compared with the other five heads. All arms are asked about the same 3,000 states of a running cheetah; mean over
the joints and the 3 seeds. Strength of a vote = highest minus lowest of the 3 Q-values.

| | 6 joint heads, own joint only | 6 joint heads, see everything |
|---|---|---|
| owner: strength of its vote on its own joint | 16.4 | 19.9 |
| owner: share of states it votes "no torque" | 0.99 | 0.98 |
| other five together: strength of their vote | 15.0 | 45.4 |
| other five: how often two of them prefer the same torque (chance 0.33) | 0.43 | 0.75 |
| other five together: share of states they vote for a torque | 0.81 | 0.34 |
| final choice: share of states with a torque | 0.08 | 0.29 |

* **The owner of a joint always votes against using it,** with the narrow view and with the full view (99% and 98%
  of the states). It is the only head that pays for that joint, and it pays the whole cost: 2.1 per step in its own
  reward, six times what the same torque costs in the task reward (0.36).
* **So a joint is only used when the other five heads outvote its owner.** They do want it used (it costs them
  nothing): with the narrow view they vote for a torque in 81% of the states.
* **With the narrow view they cannot see the joint they vote on,** so they do not agree on which way to push (two of
  them prefer the same torque 43% of the time, chance is 33%). Their votes partly cancel, the sum (15.0) stays below
  the owner's "no" (16.4), and the joint is not used (8% of the states).
* **With the full view they see the joint, agree (75%) and together are more than twice as strong as the owner**
  (45.4 against 19.9). They overrule it where it matters: the front thigh is driven in 92% of the states, against
  the vote of its own head.
* In short: the one head that can see a joint is the one head that does not want to use it, and the heads that want
  it used cannot see it.
* Limits: the narrow heads were trained on their own (standing) data and are asked here about running states; on
  states from random play the pattern is the same (owner "no torque" in 94% of the states).

**Heads that vote only on their own joint (arms `joints_own*`, 2026-12-14).** Head j keeps its narrow view and its
reward, but has 3 outputs, the Q-values of joint j's torques, and alone decides joint j
(`target_j = r_j + gamma * max_a Q_j^target(s')[a]`). Six independent learners; no head votes on a joint it cannot
see. Rows are in the table above; curves in `curves_eval.png`, `curves_train.png` and the `compare_*.png` figures.

| Price of a torque in the head's own reward | Rescaled reward | Standard reward |
|---|---|---|
| the head's whole own cost, as in all arms above (2.13 / 0.6 per step) | 0.00 (stands still) | 0.24 |
| what the task charges for that joint, a sixth of it (0.36 / 0.1 per step) | 0.75 | 0.84 |
| for comparison: 6 joint heads that vote on all joints | 0.06 | 0.25 |
| for comparison: 2 leg heads / 6 heads that see everything / one head | 0.64 / 1.07 / 0.95 | 0.74 / 0.91 / 1.75 |

* **With its own reward as it is, an own-vote head never uses its joint:** speed 0.00 and torque use 0.00 at every
  evaluation of every seed on the rescaled reward. Nobody is left to outvote the owner's "no".
* **The head has learned exactly its price.** On its own states it values "no torque" above the best torque by 2.0
  to 2.1 (the cost of one step is 2.13) on the rescaled reward, and by 0.4 to 0.5 (cost 0.6) in the two standing
  seeds on the standard reward. It sees the cost of a torque and no gain from it.
* **This is the reward, not a failure to learn.** When every head votes on every joint, the six heads share a
  joint's cost (2.13 / 6 = 0.36, the task's price). When a head decides alone, its whole 2.13 decides. The six heads
  then play HalfCheetah with a control cost of 1.66 where the task has 0.28 and the standard is 0.1. At the speed
  the single head reaches (about 1, worth 1.2 per step) with its torque use (0.31), that cost would be 4 per step:
  standing still is the better choice.
* **At the task's price the own-vote heads run** (control arms `joints_own_taskcost*`:
  `r_j = forward / 0.78 - cost_j / (6 * 0.047)`, and `forward - cost_j` on the standard reward). Speed 0.75
  (seeds 1.27, 0.54, 0.44) on the rescaled reward and 0.84 (0.76, 0.67, 1.09) on the standard one, where all
  three seeds are still rising at the end. That is the level of the two leg heads, with six heads that each see one joint, and far above
  the six heads that vote on everything (0.06, 0.25). On the standard reward they stay well behind one head (1.75).
* So both parts of the earlier diagnosis hold: uninformed votes on other joints hurt (removing them lets narrow
  heads run), and a head that carries a joint's whole cost alone will not move it.
* Open point: at the task's price a torque costs 0.36 where the forward reward has scale 1, so "forward reward and
  own control cost on the same scale" no longer holds inside one head. It holds for a head's whole reward only when
  the heads share the costs through a common vote.
* Only 3 seeds and 300,000 steps; the seeds differ a lot (0.44 to 1.27).

**Informed votes: a head votes only on joints it can see (2026-12-15).** A retry that removes the two faults found
above (votes on joints a head cannot see; one head carrying a joint's whole cost alone) in different ways. A joint's
torque is the argmax of the mean Q over the heads that vote on it. Figure of every design:
`figures/halfcheetah_short/designs.png` (`make_halfcheetah_designs.py`). Forward speed, mean of the last 3
evaluations, 3 seeds, 300,000 steps. "Task's price": a torque costs the head what it costs in the task reward
(0.36 on the rescaled reward, 0.1 on the standard one); "own": the head's whole own cost (2.13 / 0.6).

| Heads | A head sees | A head votes on | Price of a torque for the head | Speed, rescaled reward | Seeds | Speed, standard reward | Seeds |
|---|---|---|---|---|---|---|---|
| 6 | own joint | all 6 joints | own | 0.06 | 0.10, 0.04, 0.03 | 0.25 | 0.29, 0.44, 0.02 |
| 6 | own joint | own joint | own | 0.00 | 0.00, 0.00, 0.00 | 0.24 | 0.42, 0.19, 0.13 |
| 6 | own joint | own joint | task's | 0.75 | 1.27, 0.54, 0.44 | 0.84 | 0.76, 0.67, 1.09 |
| 6 | own leg | own joint (new) | task's | 0.40 | 0.50, 0.23, 0.47 | 0.60 | 0.59, 0.32, 0.89 |
| 6 | own leg | own leg, 3 voters per joint (new) | own, shared by the 3 voters | 0.22 | 0.36, 0.12, 0.18 | 1.23 | 1.14, 1.26, 1.30 |
| 2 | own leg | all 6 joints | own leg's, mean | 0.64 | 0.43, 0.75, 0.73 | 0.74 | 0.99, 0.65, 0.57 |
| 2 | own leg | own leg (new) | task's | 0.97 | 1.42, 0.76, 0.74 | 0.71 | 1.50, 0.16, 0.48 |
| 6 | everything | all 6 joints | own, shared by the 6 voters | 1.07 | 1.27, 1.13, 0.80 | 0.91 | 0.94, 0.90, 0.88 |
| 6 | everything | own joint (new) | task's | 0.86 | 0.84, 0.88, 0.84 | 1.09 | 1.18, 1.24, 0.86 |
| 1 | everything | all 6 joints | task's | 0.95 | 0.79, 1.17, 0.89 | 1.75 | 1.48, 1.97, 1.82 |

Arms, in the order of the new rows: `legview_own`, `legview_legvote`, `legs_own`, `full_own` (each with a
`_standard` twin).

* **Heads with a partial view now run.** With the first design every seed stood still; three partial-view designs
  now move at 0.7 or more on at least one of the two rewards.
* **Rescaled reward: two leg heads that each move only their own leg reach the single network** (0.97 against
  0.95; six full-view heads 1.07). One seed is far ahead of the other two (1.42, 0.76, 0.74), and in two seeds the
  last evaluation drops to 0.3, so this is not settled.
* **Standard reward: six leg-view heads that vote within their leg are the best head design** (1.23 in every seed:
  1.14, 1.26, 1.30), above the six full-view heads (0.91, 1.09) and far above the first design (0.25). One network
  is still ahead (1.75). They use less than half its torque (0.29 against 0.64).
* **That design keeps the head reward unchanged** (forward and own cost on the same scale): the three heads of a leg
  share a joint's cost, so a torque costs a third of the own price (0.71 on the rescaled reward, 0.2 on the standard).
* **On the rescaled reward it has not started to run within 300,000 steps** (0.22; one seed reaches 1.04 at the last
  evaluation). The price alone does not explain this: one network at the same price (`single_legprice`) runs at
  0.80 (1.06, 0.85, 0.50), torque use 0.15, but it too starts late (after 200,000 steps). A longer run is needed to say where
  the leg-vote heads end.
* **A wider view did not help heads that move only their own joint:** with the leg view 0.40 / 0.60, with the joint
  view 0.75 / 0.84. With 3 seeds and this spread between seeds the order of the two is not certain.
* **No head design beats one network.** That fits the reading of this task: one goal that needs all the joints,
  nothing a head can drop out of, and easy for one network.
* Limits: 3 seeds, 300,000 steps, large spread between seeds; several arms are still changing at the end.

### Bike with speed and balance heads, short scale, 2026-12-13 (3 seeds, 300,000 steps)

The two lane designs that worked at level 1, now with the 9 joint (steer, throttle) actions and one more head:
a speed head at level 2 (sees the speed block, gets the speeding cost) or a balance head at level 4.1 (sees lean
and speed, gets the balance cost and the balance-fall penalty). The progress head sees the speed and votes.
Every head votes with weight 1. Figure: `figures/bike_short/levels.png`. Return = mean of the last 3 evaluations.

| Level | Arm | Return | Seeds | Hole falls | Balance falls | Speeding rows |
|---|---|---|---|---|---|---|
| 2 (optimum 4154) | one head, whole observation (DQN) | 3544 | 3506, 3610, 3515 | 0.1 | 0.0 | 53 |
| 2 | one head per absolute lane | 3366 | 3140, 3436, 3522 | 1.7 | 0.0 | 61 |
| 2 | one head per ego slot, fall shared equally | 3072 | 3076, 2811, 3328 | 3.5 | 0.0 | 64 |
| 4.1 (optimum 4682) | one head, whole observation (DQN) | 4501 | 4490, 4541, 4472 | 0.3 | 1.2 | 0 |
| 4.1 | one head per absolute lane | 4355 | 4333, 4376, 4357 | 1.5 | 1.1 | 0 |
| 4.1 | one head per ego slot, fall shared equally | 4203 | 4323, 4246, 4039 | 3.5 | 0.0 | 0 |

* **Absolute lanes are ahead of the shared ego design at both levels and in every seed** (by about 300 at level 2
  and 150 at level 4.1), and their curves are much steadier (figure). Three seeds.
* **Absolute lanes stay 150 to 180 below the single head**, the same gap as at level 1. The difference is hole
  falls (1.5 to 1.7 per episode against 0.1 to 0.3); speeding and balance falls are about level with it.
* **The single head here matches the existing joint-action DQN baseline** (about 3450 at level 2 and 4520 at
  level 4.1 in `results/bike3`), so this loop is a fair reference.
* Level 1 is unchanged by the extension: the absolute-lane run of seed 0 reproduces its earlier evaluation file
  exactly. A run takes about 3 minutes.

### Fruit grid, short scale, 2026-12-13 (3 seeds, 1000 episodes, 20 evaluation episodes per point)

The same board, moves and rewards, with a different number of cells that can hold a fruit ("options", one head
each) and of fruits per episode. 10 options and 5 fruits is the paper's task. The option sets are nested (5 is a
subset of the paper's 10, 20 a superset); every head keeps 25 hidden units. Action-only arms only.
Figure: `figures/grid_short/grid.png`. Steps per evaluation episode, mean of the last 10 evaluations.

| Options | Fruits | plain sum | hand-coded | A | B | saved by A (seeds) | saved by B (seeds) | B weight, fruit absent |
|---|---|---|---|---|---|---|---|---|
| 5 | 3 | 37 | 30 | 31 | 29 | 7, 7, 6 | 10, 8, 6 | 0.02 |
| 10 | 2 | 93 | 85 | 90 | 88 | -3, -2, 13 | 2, -7, 22 | 0.49 |
| 10 | 5 | 68 | 53 | 52 | 53 | 13, 21, 15 | 22, 20, 5 | 0.00 |
| 10 | 8 | 105 | 69 | 74 | 70 | 25, 47, 21 | 36, 48, 21 | 0.03 |
| 20 | 5 | 133 | 122 | 121 | 125 | 7, 17, 12 | 7, 16, 3 | 0.18 |
| 20 | 10 | 106 | 72 | 69 | 72 | 31, 40, 41 | 32, 27, 41 | 0.01 |

* **Check.** The 10 / 5 row reproduces the earlier short run exactly, seed by seed.
* **The weights help in 5 of the 6 settings in every seed.** The exception is 10 options with 2 fruits, where the
  sign changes between seeds.
* **The gain grows with the number of fruits per episode**, not with the number of heads whose fruit is absent:
  with 10 options it is about 8, 16 and 36 steps for 2, 5 and 8 fruits (hand-coded gate), and with 20 options 11
  and 34 for 5 and 10 fruits. The expectation before the run was the opposite (more absent heads, more gain).
  Why was not tested.
* **A holds at every size with no change.** It stays within 5 steps of the hand-coded gate everywhere.
* **B's gate is slow when fruits are rare.** After 1000 episodes its weight for an absent fruit is still 0.49 with
  2 of 10 fruits and 0.18 with 5 of 20; elsewhere it is at most 0.03.
* **Few fruits is a hard setting for the heads themselves**: 85 steps for 2 fruits and 122 for 5 of 20, even with
  the hand-coded gate. A head then sees its own fruit in only 20 to 25% of the episodes.

### Bike lane heads, short scale, 2026-12-13 (3 seeds, 150,000 steps)

Task: bike v3.0 level 1 (route only), 5 lanes, 8 solutions; a fall-free episode scores 4900. `bike_heads.py`
describes the arms. This is the first use of the control learning rule: epsilon-greedy data, and every head
evaluates the action the agent takes, `target_k = r_k + gamma * Q_k(s', a*)`, `a* = argmax_a sum_k w_k Q_k(s', a)`.
Evaluation is the protocol of the bike baselines (10 fixed boards, no exploration).
Figure: `figures/bike_short/lane_heads.png`. Return = mean of the last 3 evaluations.

| Arm | Heads | Return, every head votes | Seeds | Return, progress head not voting | Seeds | Falls per episode |
|---|---|---|---|---|---|---|
| one head, whole observation (DQN) | 1 | 4850 | 4879, 4833, 4837 | same | | 0.2 to 0.6 |
| one head per absolute lane | 5 + progress | 4067 | 2877, 4801, 4524 | 4648 | 4454, 4790, 4701 | 1.0 to 3.2 |
| absolute lanes, only the bike's lane and its neighbours vote | 5 + progress | -1586 | -2496, -1159, -1104 | 448 | 3251, -1023, -884 | 11 to 39 |
| one head per ego slot, fall goes to the slot moved into | 7 + progress | 1809 | 2308, 1402, 1719 | 1907 | 1752, 1636, 2331 | 17 to 22 |
| one head per ego slot, fall shared equally | 7 + progress | 4647 | 4596, 4716, 4629 | 4653 | 4605, 4727, 4627 | 1.3 to 2.2 |

Falls are for the column "progress head not voting" (for the single head: its only setting).

* **Two designs work and are level:** absolute-lane heads (4648) and ego-slot heads with a shared fall penalty
  (4653). With 3 seeds they cannot be told apart.
* **Both stay below the single head** (4850) in every seed, by 1 to 3 falls per episode, and both learn several
  times slower: the single head reaches 4900 at 20,000 steps, the head designs first pass 4500 (mean over seeds) at 80,000 to 90,000.
  The head curves are still noisy at the end of the run.
* **Giving the fall to the slot the bike moved into does not work** (about 20 falls per episode). Only the three
  inner slots ever get a reward; the four outer heads output exactly 0, so nothing looks further than the next row.
* **The hand-coded "near lanes only" weight hurts badly.** It was meant as this task's counterpart of the fruit
  bit. It is not: the lanes two or more away carry information the agent needs. Why exactly was not tested.
* **The progress head is noise at level 1.** Its view is constant (the speed), its values are large (about +50
  against -10 to -60 for a lane head) and its three outputs differ by 0.2 to 0.4 for no reason. Leaving it out of
  the action choice lifts the absolute-lane design from 4067 to 4648 (seed 0: 2877 to 4454) and changes nothing
  for the shared ego design.
* **Input scale mattered more than the design.** A first run gave the hole distances divided by the 25-unit
  visibility, so "hole in the next row" and "hole one row later" differed by 0.08. The absolute-lane heads then
  ignored the distance and fell 57 times per episode, the level of a random policy (`results/bike_short_dist25`).
  Distances are now counted in rows. The single head was at 4867 with either scale.

Not done here: weight functions A and B on the bike, levels 2 and 4.1 (speed and balance heads), more lanes.

### Paper scale, 2026-12-10 (5 seeds, 5000 episodes, 100 evaluation episodes per point; 12.5 minutes per run)

Figure: `figures/paper/comparison.png`. Steps per evaluation episode (fewer is better; 300 is the time limit).
"Last 500" is the mean over the last 50 evaluations.

| Arm | Episodes 110-500 | Last 500 | Seeds 1 to 5, last 500 |
|---|---|---|---|
| DQN+1 (existing Keras run) | | 180 | |
| DQN (existing Keras run) | | 125 | |
| HRA (existing Keras run) | | 89 | |
| HRA+1 (existing Keras run) | | 68 | |
| HRA+1, plain sum (this code) | 172 | 66 | 61, 71, 77, 60, 64 |
| hand-coded fruit bit, action + learning | 84 | 70 | 63, 76, 74, 66, 70 |
| B, action + learning | 142 | 64 | 67, 65, 65, 62, 62 |
| A, action only | 152 | 55 | 51, 59, 61, 50, 51 |
| B, action only | 145 | 52 | 48, 57, 59, 47, 51 |
| hand-coded fruit bit, action only | 133 | 52 | 48, 56, 57, 47, 51 |
| tabular HRA+2 (existing run, 200 episodes) | | 27 | |

The existing Keras rows are the last 10 evaluations as printed by `make_figures.py`.

* **Port check.** 66 here against 68 for the Keras HRA+1 runs; the two curves lie on each other.
* **Weights in the action choice help in every seed.** The action-only arms use the seed's heads unchanged and
  the same evaluation episodes, so the differences are paired. Against the plain sum, over the last 500 episodes:
  A saves 9, 12, 16, 9, 13 steps; B saves 12, 14, 18, 13, 13; the hand-coded bit saves 12, 15, 20, 13, 13.
* **A and B reach the hand-coded gate.** A (no parameters) is 3 steps behind it, B is level with it.
* **Why a weight helps although a head could output zero by itself.** In the plain sum the action margin of a
  head whose fruit is absent is about 0.001, against 0.04 for a head whose fruit is present. Five such heads are
  added at every decision. This is a measured size, not a tested cause.
* **Weights in the heads' learning do not help at the end.** The hand-coded version is the fastest learner
  (84 steps over episodes 110 to 500, and 47 over episodes 1000 to 1500, the best of any arm at that point) but
  then gets worse and ends at 70, above the plain sum. B used this way ends at 64, level with the plain sum.
  The late worsening was not investigated.
* **The gate of B drifts late in training.** Its mean weight for an absent fruit falls to 0.01 by episode 1000 and
  rises again to about 0.10 by episode 5000 (weight for a present fruit stays at 1.00). The steps are not affected
  so far. The gate's learning rate is constant.
* Every deep arm is still far above the tabular agents (27).

The gate learning rate (0.01) was chosen on seeds 1 to 3 of the short run. Seeds 4 and 5 played no part in that
choice and show the same gains.


### Short scale, 2026-12-10 (3 seeds, 1000 episodes, 20 evaluation episodes per point)

Figure: `figures/short/comparison.png`. Steps per evaluation episode, mean of the last 10 evaluations
(fewer is better; 300 is the time limit).

| Arm | Steps | Seeds 1, 2, 3 |
|---|---|---|
| DQN+1 (existing Keras run) | 219 | 216, 224, 217 |
| A, action + learning | 216 | 210, 217, 221 |
| DQN (existing Keras run) | 154 | 169, 153, 141 |
| HRA (existing Keras run) | 134 | 124, 80, 198 |
| HRA+1 (existing Keras run) | 76 | 66, 72, 89 |
| HRA+1, plain sum (this code) | 68 | 65, 80, 61 |
| B, action + learning | 60 | 58, 60, 62 |
| hand-coded fruit bit, action only | 53 | 43, 59, 55 |
| B, action only | 53 | 43, 59, 55 |
| A, action only | 52 | 52, 59, 45 |
| hand-coded fruit bit, action + learning | 51 | 52, 60, 39 |
| tabular HRA+2 (existing run, 200 episodes) | 27 | |

* **Port check.** HRA+1 in this code gives 68 (61 to 80) against 76 (66 to 89) for the Keras runs. The ranges
  overlap; with 3 seeds this is agreement, not a measured difference.
* **Action-only arms are a paired comparison.** They share the seed's heads exactly (checked on the saved
  weights) and the same evaluation episodes, so only the action choice differs. Against the plain sum, A saves
  13, 21 and 16 steps on the three seeds.
* **A, confidence coefficients.** Mean weight 0.63 when the head's fruit is on the board and 0.12 when it is not.
  It reaches the level of the hand-coded fruit bit with no parameters and no domain knowledge.
* **B, learned gate.** The gate becomes the fruit bit: mean weight 1.00 with the fruit present, 0.00 without.
  From about episode 600 to 800 on (depending on the seed) its decisions are identical to the hand-coded gate.
  It was trained on the total reward only.
* **Weights in the heads' learning.** With the hand-coded bit this learns faster early: averaged over episodes
  110 to 500 it takes 85 steps against 176 for the plain sum, and it stays below 100 steps from episode 390
  (plain sum: 880). It ends at the same level as the action-only version. B used this way averages 143 over the
  same episodes and ends at 60. A used this way stops the heads from learning (216). A likely reason, not tested:
  its weights are relative to the most confident head, so they shrink the targets of heads whose fruit is present
  but far.
* Every deep arm is still far above the tabular agents (27).

Choice made after seeing the first short run: the gate of B first used learning rate 0.001. After 1000 episodes
its weight for an absent fruit was still 0.95 and it scored 66. With 0.01 the gate converges, and 0.01 is now the
default. The 0.001 runs are in `results/short_gatelr0.001`; a start at weight 0.5 (`--gate-bias 0`, learning rate
0.001) is in `results/short_bias0` and gave 62 (action only) and 69 (action + learning). This choice was made on
the same three seeds that are reported above.

A used in the heads' learning was not run at paper scale.
