#!/usr/bin/env bash
# Launch a long job detached, in its own cgroup with a RAM cap, logging to logs/<name>.log.
#
#   scripts/launch.sh <name> [--mem 48G] <command...>
#   scripts/launch.sh grpo_3b_first uv run python scripts/grpo/02_train.py
#
# Why not plain `nohup ... &`: a job started from a terminal lives in the terminal's systemd scope. When the
# kernel OOM-kills the job, systemd marks that whole scope failed and stops it, which also kills the terminal,
# the Claude Code session in it, and every other job started there (Oct 11 2026: the GRPO trial, the training-set
# build and the session all died together). Here the job gets its own scope, capped below the machine's RAM so a
# runaway job is killed alone, early, before the desktop starts swapping.
#
#   systemctl --user list-units 'mmrqr-*'     running jobs        systemctl --user stop mmrqr-<name>   kill one
set -euo pipefail
cd "$(dirname "$0")/.."
name=${1:?usage: scripts/launch.sh <name> [--mem 48G] <command...>}; shift
mem=48G
if [[ ${1:-} == --mem ]]; then mem=$2; shift 2; fi
[[ $# -gt 0 ]] || { echo "no command given" >&2; exit 1; }
mkdir -p logs
unit="mmrqr-$name"
if systemctl --user is-active --quiet "$unit.scope"; then
  echo "$unit is already running (systemctl --user stop $unit to kill it)" >&2; exit 1
fi
systemctl --user reset-failed "$unit.scope" 2>/dev/null || true
export VLLM_USE_FLASHINFER_SAMPLER=0
nohup systemd-run --user --scope --quiet --unit="$unit" -p MemoryMax="$mem" -p MemorySwapMax=4G \
  -- "$@" > "logs/$name.log" 2>&1 < /dev/null &
sleep 2
if systemctl --user is-active --quiet "$unit.scope"; then
  echo "$unit started (RAM cap $mem) -> logs/$name.log"
else
  echo "$unit did not start; see logs/$name.log" >&2; tail -5 "logs/$name.log" >&2; exit 1
fi
