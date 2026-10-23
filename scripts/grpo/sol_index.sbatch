#!/usr/bin/env bash
# Build the MRMR evaluation artifacts on Sol, once, in the shared copy: caption every corpus and query image, embed
# the captioned corpus with the 8B and the 4B retriever, build the FAISS and BM25 indexes, then score the original
# query (question + captions) under the 8B retriever. That last table is the acceptance test: it must land within
# noise of the desktop's no-rewrite row (knowledge 63.4, design 71.3 under the 8B) before any policy is scored here.
#   export HF_HOME=/scratch/$USER/hf
#   sbatch scripts/grpo/sol_index.sbatch
# After scripts/grpo/sol_fetch.sh. Resumable: every step skips what exists. Course account: --qos=class --account=...
#
#SBATCH --job-name=mmrqr-index
#SBATCH --partition=public
#SBATCH --qos=public
#SBATCH -G a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00              # desktop: 8B pass over all subsets 31 min; captioning knowledge is the long part
#SBATCH --output=logs/sol_%x_%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}"
mkdir -p logs
export PATH="$HOME/.local/bin:$PATH"
export UV_CACHE_DIR="${UV_CACHE_DIR:-/scratch/$USER/.uv-cache}"
export UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR:-/scratch/$USER/.uv-python}"
export HF_HOME="${HF_HOME:-/scratch/$USER/hf}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export VLLM_USE_FLASHINFER_SAMPLER=0
export TOKENIZERS_PARALLELISM=false
subsets="negation design traffic theorem knowledge"

nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
echo "== captions"
uv run python scripts/index/02_caption_images.py --subset $subsets
for emb in Qwen/Qwen3-Embedding-8B Qwen/Qwen3-Embedding-4B; do
  bs=8; [[ "$emb" == *8B ]] && bs=4
  echo "== embed + index with $emb"
  uv run python scripts/index/03_embed_corpus.py --subset $subsets --embedder "$emb" --batch-size $bs
  uv run python scripts/index/04_build_index.py --subset $subsets --embedder "$emb"
done
echo "== no-rewrite baseline under the 8B (compare with the README's original-query row)"
uv run python scripts/eval/eval_stage2.py --subset $subsets --embedder Qwen/Qwen3-Embedding-8B --retriever dense --batch-size 4
uv run python scripts/eval/write_status.py
echo "done: artifacts/{captions,embeddings,index}; results/Qwen2-VL-2B-Instruct/<subset>/dense-Qwen3-Embedding-8B/metrics.json"
