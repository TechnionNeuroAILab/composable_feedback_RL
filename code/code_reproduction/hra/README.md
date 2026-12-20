# HRA reproduction: fruit collection (Figure 3)

Reproduces **Figure 3** of van Seijen, Fatemi, Romoff, Laroche, Barnes & Tsang,
*"Hybrid Reward Architecture for Reinforcement Learning"* (NIPS 2017,
arXiv:1706.04208; PDF in `context/HRA_paper.pdf`): steps per episode on the
fruit-collection task for DQN, DQN+1, HRA, HRA+1 (deep agents) and HRA+2,
HRA+3 (tabular agents).

The paper's second experiment, Ms. Pac-Man, is **not** covered: the authors
never released that code, and it was left out of scope for now.

## Where the code comes from

`dqn/`, `tabular/`, `environment/`, `utils.py`, `run.sh`, `__init__.py` and
`LICENSE.txt` are the authors' release, <https://github.com/Maluuba/hra>
(archived; cloned to `context/other_repos/hra`), copied **unmodified** on
2026-12-08. `README_original.md` is their README. The code is under the
Microsoft Research License in `LICENSE.txt` (non-commercial use; modified files
must say so and carry the date of the change).

Added here, not part of the release: `run_reproduction.sh`, `make_figures.py`,
this README.

How the paper's names map to the code:

| Paper | Code |
|---|---|
| DQN, DQN+1, HRA, HRA+1 | `dqn/train.py --mode dqn / dqn+1 / hra / hra+1` |
| HRA+2 | `tabular/train.py -o use_gvf False` |
| HRA+3 | `tabular/train.py -o use_gvf True` |

## Running

The release needs Keras 1.2 with Theano, which only installs on an old Python:

```
conda create -n hra_repro -c conda-forge python=3.6 numpy=1.16 scipy pandas matplotlib h5py pyyaml click six theano=1.0.5 pip
conda activate hra_repro
pip install keras==1.2.2 pygame
pip install --force-reinstall --no-deps pillow   # the conda pillow fails to load libtiff
```

```
SCALE=smoke ./run_reproduction.sh    # seconds
SCALE=short ./run_reproduction.sh    # 3 seeds, 1000 episodes (deep), 200 episodes (tabular); about 2 minutes
SCALE=paper ./run_reproduction.sh    # 5 seeds, 5000 episodes, 100 evaluation episodes, as in the paper; about 50 minutes
python make_figures.py --scale short # any env with numpy + matplotlib; writes figures/short/
```

Every seed is a separate single-threaded process (`random_seed` 1, 2, ...).

## What differs from the paper at each scale

| | smoke | short | paper |
|---|---|---|---|
| Seeds | 1 | 3 | 5 |
| Deep agents: training episodes | 20 | 1000 | 5000 |
| Deep agents: evaluation episodes per point | 5 | 20 | 100 |
| Tabular agents: training episodes | 5 | 200 | 200 |

Hyperparameters (discount, step size per method) are the ones hard-coded in the
release (`utils.py: set_params`, the two `config.yaml`).

## Results

Mean steps per evaluation episode (fewer is better; 300 is the time limit).
Paper values are read off its Figure 3 by eye.

Paper-scale run, 2026-12-08 (5 seeds, 5000 episodes, 100 evaluation episodes
per point; about 50 minutes with 30 processes on a busy server),
`figures/paper/fig3_fruit_collection.png`:

| Method | Here, last 500 episodes | Paper, around episode 5000 |
|---|---|---|
| DQN | 119 | about 110 |
| DQN+1 | 184 | about 180 |
| HRA | 89 (four seeds 66-71, one seed 166) | about 70 |
| HRA+1 | 65 | about 65 |

| Method | Here, last 50 of 200 episodes | Paper, at episode 200 |
|---|---|---|
| HRA+2 (tabular) | 27, below 40 steps from episode 28 | about 25, converged by about episode 40 |
| HRA+3 (tabular, GVFs) | 27, below 40 steps from episode 10 | about 25, converged by about episode 15 |

The figure reproduces: HRA beats DQN with the same network, removing
irrelevant features helps HRA (HRA+1) and hurts DQN (DQN+1), and the tabular
versions with more domain knowledge learn in tens of episodes. One of the five
HRA seeds stayed near 166 steps, which is why its mean is above the paper's.

Short run (3 seeds, 1000 episodes, 20 evaluation episodes per point; about 2
minutes), `figures/short/fig3_fruit_collection.png`: DQN 154, DQN+1 219,
HRA 134, HRA+1 76 at episode 1000; HRA+2 and HRA+3 26 at episode 200.
