#!/usr/bin/env bash
# One-time isolated setup for the paper's modified VERL/EasyR1 implementation.
# This does not alter the project's shared TRL environment.
#   sbatch scripts/vgpo_verl/sol_setup.sbatch
# Network/package builds run on a compute node, not a login node.
#SBATCH --job-name=mmrqr-verl-setup
#SBATCH --partition=public
#SBATCH --qos=class
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=logs/sol_vgpo_verl_setup_%j.log
set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}"
. scripts/grpo/sol_env.sh
module load cuda-13.0.1-gcc-12.1.0
module load gcc/12.5.0
export CC="$(command -v gcc)"
export CXX="$(command -v g++)"
export CUDAHOSTCXX="$CXX"
export NVCC_PREPEND_FLAGS="${NVCC_PREPEND_FLAGS:+$NVCC_PREPEND_FLAGS }-ccbin=$CC"
export MAX_JOBS=2
export NVCC_THREADS=2
echo "CC=$CC CXX=$CXX MAX_JOBS=$MAX_JOBS"
"$CC" --version
"$CXX" --version
cuda_nvcc=$(command -v nvcc) || { echo "CUDA module did not provide nvcc" >&2; exit 1; }
export CUDA_HOME="${CUDA_HOME:-$(dirname "$(dirname "$(readlink -f "$cuda_nvcc")")")}"
export PATH="$CUDA_HOME/bin:$PATH"
echo "CUDA_HOME=$CUDA_HOME"
nvcc --version

VERL_ROOT="${MMRQR_VERL_ROOT:-/scratch/$USER/src/VGPO}"
VERL_ENV="${MMRQR_VERL_ENV:-/scratch/$USER/.venv-vgpo-verl}"
mkdir -p "$(dirname "$VERL_ROOT")"
if [[ ! -d "$VERL_ROOT/.git" ]]; then
  git clone --depth 1 https://github.com/wzb-bupt/VGPO.git "$VERL_ROOT"
fi
git -C "$VERL_ROOT" rev-parse HEAD | tee "$VERL_ROOT/UPSTREAM_COMMIT.txt"

if [[ -x "$VERL_ENV/bin/python" ]]; then
  echo "Reusing existing VERL environment at $VERL_ENV"
  "$VERL_ENV/bin/python" -c 'import sys; assert sys.version_info[:2] == (3, 10), sys.version'
elif [[ -e "$VERL_ENV" ]]; then
  echo "Existing VERL environment is incomplete: $VERL_ENV (missing bin/python)" >&2
  exit 1
else
  uv venv --python 3.10 "$VERL_ENV"
fi
# flash-attn's setup.py imports torch while asking for build requirements, but does not declare torch
# as a build dependency. Put torch in the target environment first, then build flash-attn without
# isolation so its setup can see that installation.
uv pip install --python "$VERL_ENV/bin/python" torch
uv pip install --python "$VERL_ENV/bin/python" --no-build-isolation-package flash-attn \
  -r "$VERL_ROOT/requirements.txt" sentence-transformers
uv pip install --python "$VERL_ENV/bin/python" -e "$VERL_ROOT"
echo "Installed paper VGPO/VERL in $VERL_ENV"
