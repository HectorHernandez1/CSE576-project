#!/usr/bin/env bash
# Keep a GRPO run alive: when its unit (started by scripts/launch.sh) exits without finishing, resume it from the
# last checkpoint, up to --max-restarts times. Finished = the run's merged/ directory exists.
#
#   scripts/launch.sh watch_3b_first scripts/grpo/watch_run.sh 3b_first [--max-restarts 4] [train args...]
set -euo pipefail
cd "$(dirname "$0")/../.."
run=${1:?usage: watch_run.sh <run_name> [--max-restarts N] [extra 02_train.py args]}; shift
max=4
if [[ ${1:-} == --max-restarts ]]; then max=$2; shift 2; fi
unit="mmrqr-grpo_$run.scope"
restarts=0
while true; do
  while systemctl --user is-active --quiet "$unit"; do sleep 60; done
  if [[ -d runs/grpo/$run/merged ]]; then
    echo "$(date +%H:%M) $run finished (merged/ exists) after $restarts restarts"; exit 0
  fi
  if (( restarts >= max )); then
    echo "$(date +%H:%M) $run died and the restart budget ($max) is used up; last log: logs/grpo_$run.log" >&2; exit 1
  fi
  if [[ -e logs/grpo_$run.log ]]; then
    restarts=$((restarts + 1))
    last=$(ls -d runs/grpo/$run/checkpoints/checkpoint-* 2>/dev/null | sort -t- -k2 -n | tail -1 || true)
    echo "$(date +%H:%M) $run is down (restart $restarts/$max); last checkpoint: ${last:-none}"
    tail -3 "logs/grpo_$run.log" 2>/dev/null | cut -c1-200 || true
    mv -f "logs/grpo_$run.log" "logs/grpo_$run.crash$restarts.log" 2>/dev/null || true
    sleep 30   # let the GPU free up
  else
    echo "$(date +%H:%M) $run has not run yet: starting it (--resume starts fresh when there is no checkpoint)"
  fi
  scripts/launch.sh "grpo_$run" uv run python scripts/grpo/02_train.py --run-name "$run" --resume "$@"
  sleep 120
done
