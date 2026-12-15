#!/usr/bin/env bash
# Run the full grid on this machine's GPUs with parallel workers, then merge, judge and make
# the figures. Workers = GPUS x PARALLEL (from .gpu_env); worker j talks to GPU j mod GPUS.
#
#   bash scripts/gpu_run.sh                 # the agent model chosen by gpu_setup.sh
#   bash scripts/gpu_run.sh qwen3:8b        # another agent model (after the first finishes)
#
# Two GPU machines (halves the time): give each the same TOTAL and its own FIRST shard,
#   machine A:  TOTAL=8 FIRST=0 bash scripts/gpu_run.sh      (shards 0-3, if it has 4 workers)
#   machine B:  TOTAL=8 FIRST=4 bash scripts/gpu_run.sh      (shards 4-7)
# then copy B's runs/gpu_full/*_shard* folders to A and run scripts/gpu_finish.sh on A.
#
# Safe to run again after a disconnect or a job time limit: every worker resumes from
# its own folder and skips finished task-trials. Keep the same PARALLEL when you resume.
# Workers go task-trial by task-trial, trial 0 for every task first, so stopping early
# still leaves an even sample (report how many trials finished).
set -euo pipefail
export NO_PROXY="localhost,127.0.0.1${NO_PROXY:+,$NO_PROXY}" no_proxy="localhost,127.0.0.1${no_proxy:+,$no_proxy}"
cd "$(dirname "$0")/.."
# shellcheck disable=SC1091
source .gpu_env
# shellcheck disable=SC1091
[ "${VENV:-.venv-gpu}" = none ] || source "${VENV:-.venv-gpu}/bin/activate"
bash scripts/gpu_ollama.sh start

MODEL=${1:-$AGENT}
N=$((${GPUS:-1} * PARALLEL))   # workers on this machine
TOTAL=${TOTAL:-$N}           # workers on all machines together
FIRST=${FIRST:-0}            # first shard number on this machine
RUN=${RUN:-runs/gpu_full}
CONFIG=${CONFIG:-configs/gpu_full.yaml}
PREFIX=${MODEL_PREFIX-ollama:}
SLUG=${MODEL//[:.]/_}
mkdir -p "$RUN" logs
echo "agent $PREFIX$MODEL, shards $FIRST-$((FIRST + N - 1)) of $TOTAL, output $RUN/${SLUG}_shard*"

pids=()
for i in $(seq "$FIRST" $((FIRST + N - 1))); do
  g=$(( (i - FIRST) % ${GPUS:-1} ))
  OLLAMA_BASE_URL=http://127.0.0.1:$((${PORT_BASE:-11434} + g)) \
  python scripts/run_experiment.py --config "$CONFIG" --models "$PREFIX$MODEL" \
    --shard "$i/$TOTAL" --out "$RUN/${SLUG}_shard$i" > "logs/${SLUG}_shard$i.log" 2>&1 &
  pids+=($!)
done
echo "workers started (logs/${SLUG}_shard*.log). Check progress any time with:"
echo "  python scripts/progress.py $RUN --models $PREFIX$MODEL"
fail=0
for p in "${pids[@]}"; do wait "$p" || fail=1; done
[ "$fail" = 0 ] || echo "WARNING: a worker exited with an error; see logs/${SLUG}_shard*.log (run this script again to resume)"

if [ "$TOTAL" = "$N" ]; then
  [ "${SKIP_FINISH:-0}" = 1 ] || bash scripts/gpu_finish.sh
else
  echo "Shards $FIRST-$((FIRST + N - 1)) are done. When all shards are done (on a cluster with a shared"
  echo "disk they are already in $RUN; from other machines, copy them there), run scripts/gpu_finish.sh"
fi
