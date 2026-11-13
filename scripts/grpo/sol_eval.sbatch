#!/usr/bin/env bash
# MRMR evaluation of a trained policy on ASU Sol (the desktop's scripts/grpo/03_eval_policy.sh, unchanged, on an
# A100), then the run report. From the repo root on Sol, after the training job wrote runs/grpo/<run>/merged:
#   sbatch scripts/grpo/sol_eval.sbatch <run_name> [subsets...]
# Needs the MRMR data and indexes on Sol (scripts/grpo/sol_fetch.sh, then sbatch scripts/grpo/sol_index.sbatch).
# Writes results/grpo/<run>/ (report.md, curves.png, examples.jsonl, rewrites/, eval metrics); commit the
# metrics.json files and the report, see docs/team.md. Counts against the 960 GPU-minutes running per user (16 h x 1 card).
#
#SBATCH --job-name=mmrqr-eval
#SBATCH --partition=public           # htc would be the natural home for a 3 h job, but it does not take the class QOS
#SBATCH --qos=class
#SBATCH -G a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00              # rewrite ~1,400 queries with the 3B, score 8B (replace + append) and 4B (replace); ~30 min
#SBATCH --output=logs/sol_%x_%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}"
run=${1:?usage: sbatch scripts/grpo/sol_eval.sbatch <run_name> [subsets...]}

. scripts/grpo/sol_env.sh                            # env + links to the shared data copy (configs/sol.env)

nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
scripts/grpo/03_eval_policy.sh "$@"
uv run python scripts/grpo/04_report_run.py "$run" --config configs/grpo_sol.yaml --examples 4
echo "done: results/grpo/$run/ (commit metrics.json, report.md, curves.png, examples.jsonl)"
