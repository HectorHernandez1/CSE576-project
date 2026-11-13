# Sourced by the Sol job scripts (sol_train.sbatch, sol_index.sbatch, sol_eval.sbatch) and by sol_fetch.sh, from the
# repo root. Sets the environment every job needs and points this clone at the shared data copy named in
# configs/sol.env: data/{stackexchange,evqa,mrmr}, artifacts/{captions,embeddings,index,reward_targets} become symlinks into it
# when they do not exist here yet, and HF_HOME is the shared hf/. In the clone that *is* the shared copy nothing is
# linked. Runs, results and logs stay in the submitting clone.
set -a; . configs/sol.env; set +a
if [[ $MMRQR_SHARED == *"<asurite>"* ]]; then
  echo "configs/sol.env still has the <asurite> placeholder: fill in the shared copy's paths" >&2; exit 2
fi
export PATH="$HOME/.local/bin:$PATH"                  # the standalone uv binary
export UV_CACHE_DIR="${UV_CACHE_DIR:-/scratch/$USER/.uv-cache}"
export UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR:-/scratch/$USER/.uv-python}"
export HF_HOME="$MMRQR_SHARED_HF"
# One shared Python environment, used as is: jobs never sync it (two jobs syncing at once, or a sync on a compute
# node, is how the first eval job died on a half-visible transformers package), and it is built with copied files,
# not hardlinks, because BeeGFS showed different directory listings for hardlinked files on different nodes.
# Rebuild it on a login node with: UV_PROJECT_ENVIRONMENT=$MMRQR_SHARED_VENV UV_LINK_MODE=copy uv sync --extra train
export UV_PROJECT_ENVIRONMENT="${MMRQR_SHARED_VENV:?set in configs/sol.env}"
export UV_LINK_MODE=copy
export UV_NO_SYNC=1
# The shared env has `mmrqr` installed (editable) from the shared copy's clone. PYTHONPATH puts *this* clone first on
# sys.path, so a branch clone runs its own code against the shared env (the retrieval-reward smoke imported main's
# reward from the shared copy without this, Oct 25, 2026).
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export VLLM_USE_FLASHINFER_SAMPLER=0
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True   # less fragmentation on a card we fill to the brim
# torch.compile / vLLM caches on scratch, shared by every node: the default /tmp is per node, so a job on a new node
# finds the cache index (in home) pointing at kernels that are not there and recompiles with a page of warnings.
export TORCHINDUCTOR_CACHE_DIR="/scratch/$USER/.torchinductor"
export TRITON_CACHE_DIR="/scratch/$USER/.triton"
export VLLM_CACHE_ROOT="/scratch/$USER/.vllm"
mkdir -p logs runs/grpo data artifacts
if [[ $(realpath .) != $(realpath "$MMRQR_SHARED") ]]; then
  for d in data/stackexchange data/evqa data/mrmr artifacts/captions artifacts/embeddings artifacts/index artifacts/reward_targets; do
    [[ -L $d && ! -e $d ]] && rm -f "$d"   # a link left over from an older shared-copy location
    if [[ ! -e $d && -d $MMRQR_SHARED/$d ]]; then ln -s "$MMRQR_SHARED/$d" "$d"; echo "linked $d -> $MMRQR_SHARED/$d"; fi
  done
fi
