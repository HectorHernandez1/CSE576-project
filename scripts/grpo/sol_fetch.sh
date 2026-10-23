#!/usr/bin/env bash
# Download on Sol what comes from the internet, into the shared copy under one person's scratch: the model weights
# (policy, reward embedder, the 8B and 4B retrievers, the captioner) and the MRMR benchmark. Run once, from the repo
# clone that is the shared copy (configs/sol.env). Try it from a CPU-only class job first
# (`salloc -p public -q class -c 4 -t 0-6`): if the downloads fail there, compute nodes have no internet; run it on
# the login node instead. About 34 GB of weights and 32 GB of MRMR (31 GB of it the knowledge images).
#   scripts/grpo/sol_fetch.sh                 # everything
#   scripts/grpo/sol_fetch.sh --no-mrmr       # weights only
# The training set is not downloaded here: scripts/grpo/sol_pack.sh streams it from the desktop via the laptop.
# After the MRMR download: sbatch scripts/grpo/sol_index.sbatch (captions, 8B and 4B indexes, the no-rewrite row).
set -euo pipefail
cd "$(dirname "$0")/../.."
. scripts/grpo/sol_env.sh                      # HF_HOME = the shared hf/ from configs/sol.env
unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE
mrmr=1; [[ ${1:-} == --no-mrmr ]] && mrmr=0

echo "== model weights -> $HF_HOME/hub"
uv run python - <<'PY'
from huggingface_hub import snapshot_download
for m in ["Qwen/Qwen2.5-VL-3B-Instruct",      # the policy (configs/grpo_sol.yaml policy.model)
          "Qwen/Qwen3-Embedding-0.6B",        # the reward embedder
          "Qwen/Qwen3-Embedding-8B",          # MRMR retriever, main row
          "Qwen/Qwen3-Embedding-4B",          # MRMR retriever, secondary row
          "Qwen/Qwen2-VL-2B-Instruct"]:       # the captioner (configs/index.yaml captioning.model)
    print(m, "->", snapshot_download(m), flush=True)
PY

if (( mrmr )); then
  echo "== MRMR -> data/mrmr (four small subsets, then knowledge)"
  uv run python scripts/index/01_download_mrmr.py
  uv run python scripts/index/01_download_mrmr.py --subset knowledge --approve-large
fi
echo "done. Next: sbatch scripts/grpo/sol_index.sbatch (after the MRMR download)"
