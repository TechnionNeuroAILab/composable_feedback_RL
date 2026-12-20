#!/usr/bin/env bash
# The same board with more or fewer fruit locations (options = heads) and fruits per episode.
#   SCALE=smoke ./run_grid.sh    1 seed,  20 episodes
#   SCALE=short ./run_grid.sh    3 seeds, 1000 episodes, 20 evaluation episodes
#   SCALE=paper ./run_grid.sh    5 seeds, 5000 episodes, 100 evaluation episodes
# RULE=control uses the learning rule of the bike code (train.py --rule); RULE=control_random uses its target with
# random-policy data. Results then go to grid_<scale>_<rule>.
# EXTRA="--gamma 0.85 --lr 0.0005" passes more options to train.py; SUFFIX=_g0.85 is then added to the result folder.
# ARMS may also name dqn, the single network (train.py).
# CONFIGS="options:fruits ..." and ARMS restrict the grid. Every head keeps 25 hidden units (the paper's 250 / 10),
# so a head is the same network at every size. Results: results/grid_<scale>/opt<K>_fruit<n>/<arm>_seed<s>.
set -uo pipefail
cd "$(dirname "$0")"
SCALE=${SCALE:-smoke}
ARMS=${ARMS:-"sum oracle A B"}
CONFIGS=${CONFIGS:-"5:3 10:2 10:5 10:8 20:5 20:10"}
PY=${PY:-$HOME/miniconda3/envs/paper_repro/bin/python}
case "$SCALE" in
  smoke) SEEDS="1";         EPS=20;   TEST=5 ;;
  short) SEEDS="1 2 3";     EPS=1000; TEST=20 ;;
  paper) SEEDS="1 2 3 4 5"; EPS=5000; TEST=100 ;;
  *) echo "unknown SCALE=$SCALE"; exit 1 ;;
esac
SEEDS=${ONLY_SEEDS:-$SEEDS}   # ONLY_SEEDS="4 5" runs other seeds than the scale's own
RULE=${RULE:-random}; TAG=""; [ "$RULE" != random ] && TAG="_$RULE"
TAG="$TAG${SUFFIX:-}"; EXTRA=${EXTRA:-}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 SDL_VIDEODRIVER=dummy PY EPS TEST SCALE RULE TAG EXTRA
run() { k=${1%%:*}; n=${1##*:}; arm=$2; seed=$3; d=results/grid_$SCALE$TAG/opt${k}_fruit${n}
  [ -f "$d/${arm}_seed${seed}/model.pt" ] && return
  mkdir -p "$d" "logs/grid_$SCALE$TAG"
  nice -n 5 "$PY" train.py --arm "$arm" --seed "$seed" --out "$d" --total-eps "$EPS" --eps-per-test "$TEST" \
    --n-options "$k" --n-fruits "$n" --hidden-per-head 25 --rule "$RULE" $EXTRA > "logs/grid_$SCALE$TAG/opt${k}_fruit${n}_${arm}_seed${seed}.log" 2>&1; }
export -f run
for c in $CONFIGS; do for arm in $ARMS; do for seed in $SEEDS; do echo "$c $arm $seed"; done; done; done \
  | xargs -P "${PAR:-36}" -L 1 bash -c 'run "$@"' _
echo "ALL DONE scale=$SCALE"
