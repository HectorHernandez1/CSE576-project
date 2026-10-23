#!/usr/bin/env bash
# GRPO on ASU Sol. From the repo root on Sol:
#   sbatch scripts/grpo/sol_train.sbatch                       # configs/grpo_sol.yaml, run_name 3b_full
#   sbatch scripts/grpo/sol_train.sbatch --run-name 3b_full_s1 --set grpo.seed=1      # a variant of the base config
#   sbatch scripts/grpo/sol_train.sbatch --config configs/my_run.yaml                  # or a full config of its own
# Resumes from the run's last checkpoint when one exists, so a requeue or a second sbatch continues the run.
# Claim the run in docs/grpo_runs.md ("Queue") before submitting; docs/team.md has the team workflow.
# Before the first submit: docs/sol.md "First session" (uv sync, sol_fetch.sh for the weights, sol_pack.sh for the data).
#
#SBATCH --job-name=mmrqr-grpo
#SBATCH --partition=public           # the only partition that takes the class QOS (htc and lightwork do not)
#SBATCH --qos=class                  # our accounts are course accounts: 24 h per job, 2 running jobs, 960 GPU-minutes running per user
#                                    # the default account is the CSE 576 class account; if yours differs: sbatch --account=class_... 
#SBATCH -G a100:1                    # one 80 GB A100 (`a100` is the 80 GB card since May 2026; `a100.40gb` is the 40 GB one)
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00              # the 5090 LoRA run took ~3.5 h for 300 steps; full FT on an A100 is slower
#SBATCH --output=logs/sol_%x_%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}"

. scripts/grpo/sol_env.sh                            # env + links to the shared data copy (configs/sol.env)
# No cuda module: the wheels in uv.lock carry their CUDA 13 libraries and Sol's driver (CUDA 13.4) runs them.

cfg=configs/grpo_sol.yaml
for ((i = 1; i <= $#; i++)); do [[ ${!i} == --config ]] && j=$((i + 1)) && cfg=${!j}; done
run=$(uv run python -c "import sys,yaml; print(yaml.safe_load(open('$cfg'))['run_name'])")
for ((i = 1; i <= $#; i++)); do [[ ${!i} == --run-name ]] && j=$((i + 1)) && run=${!j}; done
resume=()
if ls "runs/grpo/$run/checkpoints/checkpoint-"* >/dev/null 2>&1; then resume=(--resume); fi

nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
echo "run=$run resume=${resume[*]:-no} args=$*"
uv run python scripts/grpo/02_train.py --config "$cfg" "${resume[@]}" "$@"
