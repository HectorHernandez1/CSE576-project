#!/usr/bin/env bash
# Evaluate a completed TRL VGPO run on Sol. Training paths/results stay under runs/vgpo/trl and results/vgpo/trl.
#   sbatch scripts/vgpo_trl/sol_eval.sbatch vgpo_trl_sol_full
#SBATCH --job-name=mmrqr-vgpo-eval
#SBATCH --partition=public
#SBATCH --qos=class
#SBATCH -G a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=logs/sol_vgpo_eval_%x_%j.log

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}"
run=${1:?usage: sbatch scripts/vgpo_trl/sol_eval.sbatch <run_name> [subsets...]}
. scripts/grpo/sol_env.sh

nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
bash scripts/vgpo_trl/03_eval_policy.sh "$@"
echo "VGPO evaluation complete: results/vgpo/trl/$run/"
