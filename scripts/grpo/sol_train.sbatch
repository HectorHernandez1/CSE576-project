#!/usr/bin/env bash
# GRPO on ASU Sol. From the repo root on Sol:
#   sbatch scripts/grpo/sol_train.sbatch                       # configs/grpo_sol.yaml, run_name 3b_full
#   sbatch scripts/grpo/sol_train.sbatch --run-name 3b_full_s1 --set grpo.seed=1      # a variant of the base config
#   sbatch scripts/grpo/sol_train.sbatch --config configs/my_run.yaml                  # or a full config of its own
# Resumes from the run's last checkpoint when one exists, so a requeue or a second sbatch continues the run.
# Course account: sbatch --qos=class --account=class_<course> scripts/grpo/sol_train.sbatch ...
# Claim the run in docs/grpo_runs.md ("Queue") before submitting; docs/team.md has the team workflow.
# Before the first submit: scripts/grpo/sol_pack.sh from the desktop (data, captions, weights), then on Sol
# `uv sync --extra train` on a login node and `uv run pytest`.
#
#SBATCH --job-name=mmrqr-grpo
#SBATCH --partition=public           # RC-owned nodes; `general` is the privately owned nodes and rejects the public QOS
#SBATCH --qos=public                 # course account instead: --qos=class --account=class_<course> (24 h cap, 16 GPU-hours running per user)
#SBATCH -G a100:1                    # one 80 GB A100 (`a100` is the 80 GB card since May 2026; `a100.40gb` is the 40 GB one)
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00              # the 5090 LoRA run took ~3.5 h for 300 steps; full FT on an A100 is slower
#SBATCH --output=logs/sol_%x_%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}"
mkdir -p logs runs/grpo

# Sol: nothing is downloaded in the job; everything comes from the packed caches on scratch.
export PATH="$HOME/.local/bin:$PATH"                  # the standalone uv binary (docs/sol.md)
export UV_CACHE_DIR="${UV_CACHE_DIR:-/scratch/$USER/.uv-cache}"
export UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR:-/scratch/$USER/.uv-python}"
export HF_HOME="${HF_HOME:-/scratch/$USER/hf}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export VLLM_USE_FLASHINFER_SAMPLER=0
export TOKENIZERS_PARALLELISM=false
# No cuda module: the torch/vLLM wheels in uv.lock carry their CUDA 13 libraries and Sol's driver (615.71.09,
# CUDA 13.4 since the Oct 15, 2026 maintenance) runs them. If a wheel still complains, `module avail cuda`.

cfg=configs/grpo_sol.yaml
for ((i = 1; i <= $#; i++)); do [[ ${!i} == --config ]] && j=$((i + 1)) && cfg=${!j}; done
run=$(uv run python -c "import sys,yaml; print(yaml.safe_load(open('$cfg'))['run_name'])")
for ((i = 1; i <= $#; i++)); do [[ ${!i} == --run-name ]] && j=$((i + 1)) && run=${!j}; done
resume=()
if ls "runs/grpo/$run/checkpoints/checkpoint-"* >/dev/null 2>&1; then resume=(--resume); fi

nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
echo "run=$run resume=${resume[*]:-no} args=$*"
uv run python scripts/grpo/02_train.py --config "$cfg" "${resume[@]}" "$@"
