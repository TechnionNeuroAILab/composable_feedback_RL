#!/usr/bin/env bash
# Partial-observation heads on the arm with on / off targets (reacher_targets.py). One process per
# (spots, rule, arm, seed). Env: cleanrl_dqn_repro (MuJoCo); the MO-Reacher class is read from the env mo_tasks.
#   SCALE=smoke ./run_reacher.sh    1 seed,  6,000 steps
#   SCALE=short ./run_reacher.sh    3 seeds, 300,000 steps, 30 greedy episodes every 5,000 steps
#   SCALE=long  ./run_reacher.sh    3 seeds, 1,000,000 steps, 30 greedy episodes every 10,000 steps
# SPOTS ("4 10"), RULES ("random control"), ARMS and EXTRA (more options for reacher_targets.py) restrict or change
# the runs; TAG adds a suffix to the result folder.
# Results: results/reacher_<scale><tag>/spots<n>/<rule>/<arm>_seed<k>.
set -uo pipefail
cd "$(dirname "$0")"
SCALE=${SCALE:-smoke}
SPOTS=${SPOTS:-"4 10"}
RULES=${RULES:-"random control"}
ARMS=${ARMS:-"sum oracle A B dqn"}
EXTRA=${EXTRA:-}
TAG=${TAG:-}
PY=${PY:-$HOME/miniconda3/envs/cleanrl_dqn_repro/bin/python}
case "$SCALE" in
  smoke) SEEDS="1";     STEPS="--total-steps 6000 --eval-every 3000 --eval-episodes 5" ;;
  short) SEEDS="1 2 3"; STEPS="--total-steps 300000" ;;
  long)  SEEDS="1 2 3"; STEPS="--total-steps 1000000 --eval-every 10000" ;;
  *) echo "unknown SCALE=$SCALE"; exit 1 ;;
esac
SEEDS=${ONLY_SEEDS:-$SEEDS}   # ONLY_SEEDS="4 5" runs other seeds than the scale's own
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" PY SCALE STEPS EXTRA TAG
run() { spots=$1; rule=$2; arm=$3; seed=$4; d=results/reacher_$SCALE$TAG/spots$spots/$rule; l=logs/reacher_$SCALE$TAG
  [ -f "$d/${arm}_seed${seed}/model.pt" ] && return
  mkdir -p "$d" "$l"
  nice -n 5 "$PY" -W ignore reacher_targets.py --arm "$arm" --rule "$rule" --spots "$spots" --seed "$seed" \
    --out "$d" $STEPS $EXTRA > "$l/spots${spots}_${rule}_${arm}_seed${seed}.log" 2>&1; }
export -f run
for spots in $SPOTS; do for rule in $RULES; do for arm in $ARMS; do for seed in $SEEDS; do
  echo "$spots $rule $arm $seed"
done; done; done; done | xargs -P "${PAR:-36}" -L 1 bash -c 'run "$@"' _
echo "ALL DONE scale=$SCALE$TAG"
