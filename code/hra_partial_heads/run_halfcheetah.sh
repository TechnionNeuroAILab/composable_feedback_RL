#!/usr/bin/env bash
# Joint heads on HalfCheetah-v4 (discrete torques, rescaled reward). One process per (arm, seed).
#   SCALE=smoke ./run_halfcheetah.sh    1 seed,  12,000 steps
#   SCALE=short ./run_halfcheetah.sh    3 seeds, 300,000 steps, 3 greedy episodes every 25,000 steps
#   SCALE=long  ./run_halfcheetah.sh    3 seeds, 1,000,000 steps, 3 greedy episodes every 25,000 steps
# ARMS restricts the arms. Results: results/halfcheetah_<scale>/<arm>_seed<k>.
# MORE="--gamma 0.85 --lr 0.0005" passes more options to halfcheetah_heads.py; SUFFIX=_g0.85 is then added to the
# result folder. ONLY_SEEDS="0 1 2 3 4" runs other seeds than the scale's own.
set -uo pipefail
cd "$(dirname "$0")"
SCALE=${SCALE:-smoke}
ARMS=${ARMS:-"joints single single_standard"}
PY=${PY:-$HOME/miniconda3/envs/cleanrl_dqn_repro/bin/python}
case "$SCALE" in
  smoke) SEEDS="0";     EXTRA="--total-steps 12000 --learning-starts 1000 --eval-every 6000 --eval-episodes 1" ;;
  short) SEEDS="0 1 2"; EXTRA="--total-steps 300000" ;;
  long)  SEEDS="0 1 2"; EXTRA="--total-steps 1000000" ;;
  *) echo "unknown SCALE=$SCALE"; exit 1 ;;
esac
SEEDS=${ONLY_SEEDS:-$SEEDS}; EXTRA="$EXTRA ${MORE:-}"; SCALE="$SCALE${SUFFIX:-}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" PY SCALE EXTRA
run() { arm=$1; seed=$2; d=results/halfcheetah_$SCALE
  [ -f "$d/${arm}_seed${seed}/model.pt" ] && return
  mkdir -p "$d" "logs/halfcheetah_$SCALE"
  nice -n 5 "$PY" halfcheetah_heads.py --arm "$arm" --seed "$seed" --out "$d" $EXTRA > "logs/halfcheetah_$SCALE/${arm}_seed${seed}.log" 2>&1; }
export -f run
for arm in $ARMS; do for seed in $SEEDS; do echo "$arm $seed"; done; done | xargs -P "${PAR:-12}" -L 1 bash -c 'run "$@"' _
echo "ALL DONE scale=$SCALE"
