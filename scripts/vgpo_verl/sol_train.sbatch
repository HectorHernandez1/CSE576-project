#!/usr/bin/env bash
# End-to-end MM-RQR training with the paper authors' VERL-based VGPO actor.
# Setup once with sol_setup.sbatch, then:
#   sbatch scripts/vgpo_verl/sol_train.sbatch --smoke
#   sbatch scripts/vgpo_verl/sol_train.sbatch
#SBATCH --job-name=mmrqr-verl-vgpo
#SBATCH --partition=public
#SBATCH --qos=class
#SBATCH --nodes=1
#SBATCH -G a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=logs/sol_vgpo_verl_%x_%j.log
set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}"
. scripts/grpo/sol_env.sh

VERL_ROOT="${MMRQR_VERL_ROOT:-/scratch/$USER/src/VGPO}"
VERL_ENV="${MMRQR_VERL_ENV:-/scratch/$USER/.venv-vgpo-verl}"
PYTHON="$VERL_ENV/bin/python"
[[ -x "$PYTHON" ]] || { echo "VERL env missing; submit scripts/vgpo_verl/sol_setup.sbatch first" >&2; exit 2; }

smoke=0
run=vgpo_verl_sol_full
verl_overrides=()
while (($#)); do
  case "$1" in
    --smoke) smoke=1; shift ;;
    --run-name) run=${2:?--run-name requires a value}; shift 2 ;;
    --run-name=*) run=${1#--run-name=}; shift ;;
    --set)
      shift
      while (($#)) && [[ $1 != --* ]]; do verl_overrides+=("$1"); shift; done
      ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done
if [[ $smoke == 1 && $run == vgpo_verl_sol_full ]]; then run=vgpo_verl_sol_full_smoke; fi

export PYTHONPATH="$PWD:$VERL_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export MMRQR_VERL_REWARD_TARGETS="$PWD/runs/vgpo/verl/$run/reward_targets.npz"
export MMRQR_VERL_POLICY_MODEL=Qwen/Qwen2.5-VL-3B-Instruct
export MMRQR_VERL_REWARD_MODEL=Qwen/Qwen3-Embedding-0.6B
export MMRQR_VERL_REWARD_INSTRUCTION="Retrieve relevant documents that help answer the question."
export MMRQR_VERL_REWARD_SCORE=rewrite
export MMRQR_VERL_REWARD_DEVICE=cpu
export MMRQR_VERL_LENGTH_PENALTY=0.05
export MMRQR_VERL_LENGTH_FREE_TOKENS=128
export MMRQR_VERL_MAX_RESPONSE_LENGTH=500
export RAY_TMPDIR="/scratch/$USER/.ray/$SLURM_JOB_ID"
mkdir -p "$RAY_TMPDIR" logs

prep_args=(--run-name "$run")
if [[ $smoke == 1 ]]; then prep_args+=(--smoke); fi
uv run python scripts/vgpo_verl/prepare_data.py "${prep_args[@]}"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

train_file="$PWD/data/vgpo_verl/$run/train.parquet"
val_file="$PWD/data/vgpo_verl/$run/dev.parquet"
checkpoint_dir="$PWD/runs/vgpo/verl/$run/checkpoints"
args=(config=configs/vgpo_verl_sol.yaml "data.train_files=$train_file" "data.val_files=$val_file"
      "trainer.experiment_name=$run" "trainer.save_checkpoint_path=$checkpoint_dir")
if [[ $smoke == 1 ]]; then
  args+=(data.rollout_batch_size=2 data.val_batch_size=2 data.max_response_length=64
         worker.rollout.n=2 worker.actor.global_batch_size=2
         worker.actor.micro_batch_size_per_device_for_update=1
         worker.actor.micro_batch_size_per_device_for_experience=1
         trainer.max_steps=2 trainer.val_freq=-1 trainer.save_freq=1
         trainer.val_before_train=false)
fi
args+=("${verl_overrides[@]}")

export HF_HOME="$MMRQR_SHARED_HF"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false VLLM_USE_FLASHINFER_SAMPLER=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$PWD"
"$PYTHON" -m verl.trainer.main "${args[@]}"
