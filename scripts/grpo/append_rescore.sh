#!/usr/bin/env bash
# Re-score existing MRMR rewrites of trained policies in append mode (original query + captions, then the rewrite)
# with the 8B retriever and BM25, no rewriting: results/grpo/<run>/rewrites/merged/eval-append/. Used Nov 7, 2026
# for the runs scored before 03_eval_policy.sh wrote eval-append/ itself (docs/evqa_tuning.md step 1).
#   scripts/launch.sh append_rescore scripts/grpo/append_rescore.sh <run> [run...]
# SUBSETS="knowledge theorem" in the environment limits the subsets (default: all five; the scorer's own default
# leaves knowledge out, which is how the first pass on Nov 7 missed it). Rescoring an existing subset is cheap.
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"   # uv, when launched from a non-interactive shell (ssh)
cd "$(dirname "$0")/../.."
for run in "$@"; do
  d="results/grpo/$run/rewrites/merged"
  [ -d "$d" ] || { echo "skip $run: no rewrites at $d"; continue; }
  echo "== $run ($(date +%H:%M))"
  uv run python scripts/eval/eval_stage2.py --rewrites "$d" --rewrite-mode append --embedder Qwen/Qwen3-Embedding-8B --batch-size 4 \
      --subset ${SUBSETS:-knowledge theorem negation design traffic}
done
echo "done ($(date +%H:%M))"
