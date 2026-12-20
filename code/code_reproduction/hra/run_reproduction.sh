#!/usr/bin/env bash
# Reproduce Figure 3 (fruit collection) of van Seijen et al., "Hybrid Reward
# Architecture for Reinforcement Learning" (NIPS 2017) with the authors' code.
#
# The training code in dqn/, tabular/, environment/ and utils.py is the official
# release (github.com/Maluuba/hra), unmodified. This script only chooses how
# long to train, how many seeds, and where results go; every seed is its own
# process with its own random_seed.
#
#   SCALE=smoke ./run_reproduction.sh   # seconds: checks that everything runs
#   SCALE=short ./run_reproduction.sh   # 3 seeds, 1000 episodes for the deep agents
#   SCALE=paper ./run_reproduction.sh   # 5 seeds, 5000 episodes, as in the paper
#
# Needs the conda env `hra_repro` (see README.md).
set -euo pipefail
cd "$(dirname "$0")"

SCALE=${SCALE:-short}
case "$SCALE" in
  smoke) SEEDS="1";         DEEP_EPS=20;   EVAL_EPS=5;   TAB_EPOCHS=5 ;;
  short) SEEDS="1 2 3";     DEEP_EPS=1000; EVAL_EPS=20;  TAB_EPOCHS=200 ;;
  paper) SEEDS="1 2 3 4 5"; DEEP_EPS=5000; EVAL_EPS=100; TAB_EPOCHS=200 ;;
  *) echo "unknown SCALE=$SCALE"; exit 1 ;;
esac

set +u  # conda's activate scripts read unset variables
source ~/miniconda3/etc/profile.d/conda.sh
conda activate hra_repro
set -u
export KERAS_BACKEND=theano THEANO_FLAGS="device=cpu,floatX=float32"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 SDL_VIDEODRIVER=dummy PYTHONPATH="$PWD"

OUT="results/$SCALE"
mkdir -p "$OUT" "logs/$SCALE"

for seed in $SEEDS; do
  for mode in dqn dqn+1 hra hra+1; do
    python dqn/train.py --mode "$mode" -o random_seed "$seed" -o nb_experiments 1 \
      -o total_eps "$DEEP_EPS" -o eps_per_test "$EVAL_EPS" \
      -o folder_location "/$OUT/seed${seed}_" > "logs/$SCALE/${mode}_seed${seed}.log" 2>&1 &
  done
  python tabular/train.py -o use_gvf False -o folder_name "seed${seed}_tabular_no-gvf_" \
    -o random_seed "$seed" -o nb_experiments 1 -o nb_epochs "$TAB_EPOCHS" \
    -o folder_location "/$OUT/" > "logs/$SCALE/tabular_no-gvf_seed${seed}.log" 2>&1 &
  python tabular/train.py -o use_gvf True -o folder_name "seed${seed}_tabular_gvf_" \
    -o random_seed "$seed" -o nb_experiments 1 -o nb_epochs "$TAB_EPOCHS" \
    -o folder_location "/$OUT/" > "logs/$SCALE/tabular_gvf_seed${seed}.log" 2>&1 &
done
wait
echo "done: $(ls "$OUT" | wc -l) run folders in $OUT"
