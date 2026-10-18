#!/usr/bin/env bash
# GRPO step 3: evaluate a trained policy on MRMR exactly like the prompted baseline.
#   scripts/grpo/03_eval_policy.sh <run_name> [subsets...]
# Rewrites every MRMR query with runs/grpo/<run_name>/merged (vLLM), then scores the rewrites with the 8B index
# (main row) and the 4B index (secondary), the rewrite replacing the query (the paper's setting). Results:
#   results/grpo/<run_name>/rewrites/merged/<subset>.jsonl            the rewrites
#   results/grpo/<run_name>/rewrites/merged/eval-replace/<subset>/... metrics.json + run.trec per retriever
# Compare against results/rewrites/Qwen2.5-VL-3B-Instruct/eval-replace/ (the untrained 3B) and the README tables.
set -euo pipefail
cd "$(dirname "$0")/../.."
run="${1:?usage: $0 <run_name> [subsets...]}"; shift || true
subsets="${*:-knowledge theorem negation design traffic}"
merged="runs/grpo/$run/merged"
[ -d "$merged" ] || { echo "no merged policy at $merged (did 02_train.py finish?)"; exit 1; }
out="results/grpo/$run/rewrites"
mkdir -p "results/grpo/$run" logs

echo "== rewriting $subsets with $merged"
uv run python scripts/rewrite/01_prompted_vlm.py --model "$merged" --out-dir "$out" --subset $subsets

for emb in Qwen/Qwen3-Embedding-8B Qwen/Qwen3-Embedding-4B; do
  bs=8; [[ "$emb" == *8B ]] && bs=4
  echo "== scoring with $emb"
  uv run python scripts/eval/eval_stage2.py --rewrites "$out/merged" --rewrite-mode replace \
      --embedder "$emb" --batch-size $bs --subset $subsets
done
echo "done: results under results/grpo/$run/"
