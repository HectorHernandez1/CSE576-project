#!/usr/bin/env bash
# GRPO on ASU Sol. From the repo root on Sol:
#   sbatch scripts/grpo/sol_train.sbatch                       # configs/grpo_sol.yaml, run_name 3b_full
#   sbatch scripts/grpo/sol_train.sbatch --run-name 3b_full_b --set grpo.seed=1
# Resumes from the run's last checkpoint when one exists, so a requeue or a second sbatch continues the run.
# Before the first submit: scripts/grpo/sol_pack.sh from the desktop (data, captions, weights), then on Sol
# `uv sync --extra train` on a login node and `uv run pytest`.
#
#SBATCH --job-name=mmrqr-grpo
#SBATCH --partition=general
#SBATCH --qos=public
#SBATCH --gres=gpu:a100:1            # or gpu:h100:1; one 80 GB card
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00              # the 5090 LoRA run took ~3.5 h for 300 steps; full FT on an A100 is slower
#SBATCH --output=logs/sol_%x_%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}"
mkdir -p logs runs/grpo

# Sol: compute nodes have no outbound internet; everything comes from the packed caches.
export HF_HOME="${HF_HOME:-/scratch/$USER/hf}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export VLLM_USE_FLASHINFER_SAMPLER=0
export TOKENIZERS_PARALLELISM=false
# If the node's CUDA module is needed for the vLLM/torch wheels, load it here (check `module avail cuda`):
# module load cuda-12.6.1-gcc-12.1.0

cfg=configs/grpo_sol.yaml
run=$(uv run python -c "import sys,yaml; print(yaml.safe_load(open('$cfg'))['run_name'])")
for ((i = 1; i <= $#; i++)); do [[ ${!i} == --run-name ]] && j=$((i + 1)) && run=${!j}; done
resume=()
if ls "runs/grpo/$run/checkpoints/checkpoint-"* >/dev/null 2>&1; then resume=(--resume); fi

nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
echo "run=$run resume=${resume[*]:-no} args=$*"
uv run python scripts/grpo/02_train.py --config "$cfg" "${resume[@]}" "$@"
