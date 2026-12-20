#!/usr/bin/env bash
# Partial-observation heads on Minecart and MO-LunarLander, one head per reward (reward_heads.py). One process per
# (task, arm, seed). Env: cleanrl_dqn_repro (Box2D); the MO-Gymnasium classes are read from the env mo_tasks.
#   SCALE=smoke ./run_reward_heads.sh    1 seed,  6,000 steps
#   SCALE=short ./run_reward_heads.sh    5 seeds, 300,000 steps, 10 greedy episodes every 5,000 steps
# The defaults of reward_heads.py are the one setting of the other tasks (own play, discount 0.85, learning rate
# 0.0005, Adam, batch 32). TASKS ("minecart lunarlander"), ARMS, ONLY_SEEDS and EXTRA (more options for
# reward_heads.py, e.g. EXTRA="--gamma 0.99") restrict or change the runs; TAG adds a suffix to the result folder.
# Results: results/<task>_<scale><tag>/<arm>_seed<k>.
set -uo pipefail
cd "$(dirname "$0")"
SCALE=${SCALE:-smoke}
TASKS=${TASKS:-"minecart lunarlander"}
ARMS=${ARMS:-"dqn sum A B"}
EXTRA=${EXTRA:-}
TAG=${TAG:-}
PY=${PY:-$HOME/miniconda3/envs/cleanrl_dqn_repro/bin/python}
case "$SCALE" in
  smoke) SEEDS="1";         STEPS="--total-steps 6000 --eval-every 3000 --eval-episodes 3" ;;
  short) SEEDS="1 2 3 4 5"; STEPS="--total-steps 300000" ;;
  *) echo "unknown SCALE=$SCALE"; exit 1 ;;
esac
SEEDS=${ONLY_SEEDS:-$SEEDS}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" PY SCALE STEPS EXTRA TAG
run() { task=$1; arm=$2; seed=$3; d=results/${task}_$SCALE$TAG; l=logs/${task}_$SCALE$TAG
  [ -f "$d/${arm}_seed${seed}/model.pt" ] && return
  mkdir -p "$d" "$l"
  nice -n 5 "$PY" -W ignore reward_heads.py --task "$task" --arm "$arm" --seed "$seed" --out "$d" $STEPS $EXTRA \
    > "$l/${arm}_seed${seed}.log" 2>&1; }
export -f run
for task in $TASKS; do for arm in $ARMS; do for seed in $SEEDS; do
  echo "$task $arm $seed"
done; done; done | xargs -P "${PAR:-40}" -L 1 bash -c 'run "$@"' _
echo "ALL DONE scale=$SCALE$TAG"
