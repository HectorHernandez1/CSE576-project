#!/usr/bin/env bash
# MRMR evaluation of a trained policy on ASU Sol (the desktop's scripts/grpo/03_eval_policy.sh, unchanged, on an
# A100), then the run report. From the repo root on Sol, after the training job wrote runs/grpo/<run>/merged:
#   sbatch scripts/grpo/sol_eval.sbatch <run_name> [subsets...]
# Needs the eval pack (scripts/grpo/sol_pack_eval.sh from the desktop: MRMR queries, indexes, embedder weights).
# Writes results/grpo/<run>/ (report.md, curves.png, examples.jsonl, rewrites/, eval metrics); commit the
# metrics.json files and the report, see docs/team.md. Course account: add --qos=class --account=class_<course>.
#
#SBATCH --job-name=mmrqr-eval
#SBATCH --partition=htc              # short GPU jobs, 4 h cap, never preempted, shorter queue than `public`
#SBATCH --qos=public
#SBATCH -G a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00              # rewrite ~1,400 queries with the 3B, then score with the 8B and the 4B embedder
#SBATCH --output=logs/sol_%x_%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}"
run=${1:?usage: sbatch scripts/grpo/sol_eval.sbatch <run_name> [subsets...]}
mkdir -p logs

export PATH="$HOME/.local/bin:$PATH"
export UV_CACHE_DIR="${UV_CACHE_DIR:-/scratch/$USER/.uv-cache}"
export UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR:-/scratch/$USER/.uv-python}"
export HF_HOME="${HF_HOME:-/scratch/$USER/hf}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export VLLM_USE_FLASHINFER_SAMPLER=0
export TOKENIZERS_PARALLELISM=false

nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
scripts/grpo/03_eval_policy.sh "$@"
uv run python scripts/grpo/04_report_run.py "$run" --config configs/grpo_sol.yaml --examples 4
echo "done: results/grpo/$run/ (commit metrics.json, report.md, curves.png, examples.jsonl)"
