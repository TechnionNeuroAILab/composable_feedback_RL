#!/usr/bin/env bash
# Launch the arms of one scale, one process per (arm, seed), in the background.
#   SCALE=smoke ./run.sh    1 seed,  20 episodes,   5 evaluation episodes (about 1 minute)
#   SCALE=short ./run.sh    3 seeds, 1000 episodes, 20 evaluation episodes
#   SCALE=paper ./run.sh    5 seeds, 5000 episodes, 100 evaluation episodes
# The scales match code/code_reproduction/hra/run_reproduction.sh, so the Keras runs there are the baselines.
# ARMS="sum B" ./run.sh restricts the arms.
set -euo pipefail
cd "$(dirname "$0")"
SCALE=${SCALE:-smoke}
ARMS=${ARMS:-"sum oracle oracle_learn A A_learn B B_learn"}
PY=${PY:-$HOME/miniconda3/envs/paper_repro/bin/python}
case "$SCALE" in
  smoke) SEEDS="1";         EPS=20;   TEST=5 ;;
  short) SEEDS="1 2 3";     EPS=1000; TEST=20 ;;
  paper) SEEDS="1 2 3 4 5"; EPS=5000; TEST=100 ;;
  *) echo "unknown SCALE=$SCALE"; exit 1 ;;
esac
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 SDL_VIDEODRIVER=dummy
mkdir -p "results/$SCALE" "logs/$SCALE"
for seed in $SEEDS; do
  for arm in $ARMS; do
    nohup setsid nice -n 5 "$PY" train.py --arm "$arm" --seed "$seed" --out "results/$SCALE" \
      --total-eps "$EPS" --eps-per-test "$TEST" > "logs/$SCALE/${arm}_seed${seed}.log" 2>&1 &
  done
done
echo "launched: scale=$SCALE arms=[$ARMS] seeds=[$SEEDS]"
