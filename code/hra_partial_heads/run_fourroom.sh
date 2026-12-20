#!/usr/bin/env bash
# Partial-observation heads on Four-room (fourroom.py). One process per (rule, arm, seed). Env: mo_tasks.
#   SCALE=smoke ./run_fourroom.sh    1 seed,  6,000 steps
#   SCALE=short ./run_fourroom.sh    3 seeds, 300,000 steps, one greedy episode every 3,000 steps
# RULES ("random control"), ARMS and EXTRA (more options for fourroom.py, e.g. EXTRA="--gamma 0.95") restrict or
# change the runs; TAG adds a suffix to the result folder. The arm dqn runs under the rule control only.
# Fruit-style version: TAG=_fs EXTRA="--items 6 --random-start". Collect-only control: add --collect-only (TAG=_co).
# Results: results/fourroom_<scale><tag>/<rule>/<arm>_seed<k>.
set -uo pipefail
cd "$(dirname "$0")"
SCALE=${SCALE:-smoke}
RULES=${RULES:-"random control"}
ARMS=${ARMS:-"sum oracle A B dqn"}
EXTRA=${EXTRA:-}
TAG=${TAG:-}
PY=${PY:-$HOME/miniconda3/envs/mo_tasks/bin/python}
case "$SCALE" in
  smoke) SEEDS="1";     STEPS="--total-steps 6000 --eval-every 3000" ;;
  short) SEEDS="1 2 3"; STEPS="--total-steps 300000" ;;
  *) echo "unknown SCALE=$SCALE"; exit 1 ;;
esac
SEEDS=${ONLY_SEEDS:-$SEEDS}   # ONLY_SEEDS="4 5" runs other seeds than the scale's own
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" PY SCALE STEPS EXTRA TAG
run() { rule=$1; arm=$2; seed=$3; d=results/fourroom_$SCALE$TAG/$rule; l=logs/fourroom_$SCALE$TAG
  [ -f "$d/${arm}_seed${seed}/model.pt" ] && return
  mkdir -p "$d" "$l"
  nice -n 5 "$PY" -W ignore fourroom.py --arm "$arm" --rule "$rule" --seed "$seed" --out "$d" $STEPS $EXTRA \
    > "$l/${rule}_${arm}_seed${seed}.log" 2>&1; }
export -f run
for rule in $RULES; do for arm in $ARMS; do for seed in $SEEDS; do
  [ "$arm" = dqn ] && [ "$rule" != control ] && continue
  echo "$rule $arm $seed"
done; done; done | xargs -P "${PAR:-36}" -L 1 bash -c 'run "$@"' _
echo "ALL DONE scale=$SCALE$TAG"
