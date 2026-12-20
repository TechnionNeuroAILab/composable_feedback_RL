#!/usr/bin/env bash
# Head designs on bike v3.0 (5 lanes, 8 solutions). One process per (arm, seed).
#   SCALE=smoke ./run_bike.sh    1 seed,  12,000 steps
#   SCALE=short ./run_bike.sh    3 seeds, greedy evaluation every 10,000 steps; 150,000 steps at level 1, 300,000 above
# LEVEL=1 (route, default), 2 (+ speed head), 4.1 (+ balance head); results of other levels go to bike_<scale>_L<level>.
# ARMS="abs single" restricts the arms. Results: results/bike_<scale>/<arm>_seed<k>.
# RULE=random uses the fruit task's learning rule (bike_heads.py --rule); results then get the suffix _random.
# MORE="--gamma 0.85 --lr 0.0005" passes more options to bike_heads.py; SUFFIX=_g0.85 is then added to the result folder.
# VOTE=off leaves the progress head out of the action choice; results then go to results/bike_<scale>_novote.
set -uo pipefail
cd "$(dirname "$0")"
SCALE=${SCALE:-smoke}
ARMS=${ARMS:-"single abs abs_near ego_split ego_share"}
PY=${PY:-$HOME/miniconda3/envs/cleanrl_dqn_repro/bin/python}
case "$SCALE" in
  smoke) SEEDS="0";     EXTRA="--total-steps 12000 --learning-starts 1000 --eval-every 4000 --eval-episodes 2" ;;
  short) SEEDS="0 1 2"; EXTRA="--total-steps 150000"; [ "${LEVEL:-1}" != 1 ] && EXTRA="--total-steps 300000" ;;
  *) echo "unknown SCALE=$SCALE"; exit 1 ;;
esac
SEEDS=${ONLY_SEEDS:-$SEEDS}   # ONLY_SEEDS="4 5" runs other seeds than the scale's own
LEVEL=${LEVEL:-1}; VOTE=${VOTE:-on}; TAG=""; [ "$LEVEL" != 1 ] && TAG="_L$LEVEL"; [ "$VOTE" = off ] && TAG="${TAG}_novote"
RULE=${RULE:-control}; [ "$RULE" = random ] && TAG="${TAG}_random"
EXTRA="$EXTRA --progress-vote $VOTE --level $LEVEL --rule $RULE ${MORE:-}"; TAG="$TAG${SUFFIX:-}"
export TAG
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" PY SCALE EXTRA
run() { arm=$1; seed=$2; d=results/bike_$SCALE$TAG
  [ -f "$d/${arm}_seed${seed}/model.pt" ] && return
  mkdir -p "$d" "logs/bike_$SCALE$TAG"
  nice -n 5 "$PY" bike_heads.py --arm "$arm" --seed "$seed" --out "$d" $EXTRA > "logs/bike_$SCALE$TAG/${arm}_seed${seed}.log" 2>&1; }
export -f run
for arm in $ARMS; do for seed in $SEEDS; do echo "$arm $seed"; done; done | xargs -P "${PAR:-15}" -L 1 bash -c 'run "$@"' _
echo "ALL DONE scale=$SCALE"
