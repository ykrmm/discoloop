#!/bin/bash
# Run several configs x seeds in parallel on ONE machine (one GPU, or CPU). The models are
# small, so many runs share a GPU. Works on a workstation and inside a SLURM job
# (see scripts/slurm.sh).
#
# Run from the repo root, after `uv sync`:
#   bash scripts/run_all.sh                                  # every config, seeds 0 1
#   bash scripts/run_all.sh configs/symbolic/*.yaml          # only these configs
#   SEEDS="0 1 2" PARALLEL=4 bash scripts/run_all.sh         # more seeds, fewer runs at once
#   EPOCHS=5 bash scripts/run_all.sh configs/symbolic/loop.yaml   # quick smoke test
#
# Results: runs/<name>/s<seed>/ (metrics.jsonl, final.pt); one log per run in logs/.
# With EPOCHS set, results go to runs/smoke/ so they never overwrite full runs.
# Runs that already have a final.pt are skipped, so rerunning the same command resumes
# an interrupted sweep (an unfinished run restarts from scratch).

set -uo pipefail                      # no -e: one failing run must not stop the others
cd "$(dirname "$0")/.."
mkdir -p logs

SEEDS=${SEEDS:-"0 1"}
PARALLEL=${PARALLEL:-8}               # runs at once (lower it if the GPU runs out of memory)
EPOCHS=${EPOCHS:-}                    # optional override of every config's epochs
OUT=runs
[ -n "$EPOCHS" ] && OUT=runs/smoke
if [ $# -gt 0 ]; then
  CONFIGS=("$@")
else                                  # fastest first
  CONFIGS=(configs/symbolic/*.yaml configs/threehop/*.yaml
           configs/nl_direct/*.yaml configs/nl_reverse/*.yaml)
fi

run_one() {
  local cfg=$1 seed=$2 name
  name=$(basename "$(dirname "$cfg")")_$(basename "$cfg" .yaml)
  if [ -z "$EPOCHS" ] && [ -f "$OUT/$name/s$seed/final.pt" ]; then
    echo "=== skip $name s$seed (done)"
    return 0
  fi
  echo "=== start $name s$seed  $(date '+%F %T')"
  if uv run --no-sync python train.py "$cfg" --seed "$seed" --out "$OUT" ${EPOCHS:+--epochs "$EPOCHS"} \
       > "logs/${name}_s${seed}.log" 2>&1; then
    echo "=== end   $name s$seed  $(date '+%F %T')"
  else
    echo "!!! $name s$seed failed, see logs/${name}_s${seed}.log"
    return 1
  fi
}

command -v nvidia-smi > /dev/null && nvidia-smi --query-gpu=name,memory.total --format=csv
pids=()
for cfg in "${CONFIGS[@]}"; do
  for seed in $SEEDS; do
    while [ "$(jobs -rp | wc -l)" -ge "$PARALLEL" ]; do sleep 5; done
    run_one "$cfg" "$seed" &
    pids+=($!)
  done
done
fail=0
for p in "${pids[@]}"; do wait "$p" || fail=1; done
uv run --no-sync python summarize.py "$OUT"
[ "$fail" = 0 ] || echo "some runs failed: see logs/*.log"
exit "$fail"
