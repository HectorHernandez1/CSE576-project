#!/usr/bin/env bash
# GRPO step 3: evaluate a trained policy on MRMR exactly like the prompted baseline.
#   scripts/grpo/03_eval_policy.sh <run_name> [subsets...]
# Rewrites every MRMR query with runs/grpo/<run_name>/merged (vLLM), then scores the rewrites with the 8B index
# (main row) in both modes, the rewrite replacing the query (the paper's setting) and appended to it (original
# question + captions, then the rewrite), and with the 4B index (secondary) in replace mode. BM25 is scored
# alongside each dense pass. Results:
#   results/grpo/<run_name>/rewrites/merged/<subset>.jsonl            the rewrites
#   results/grpo/<run_name>/rewrites/merged/eval-replace/<subset>/... metrics.json + run.trec per retriever
#   results/grpo/<run_name>/rewrites/merged/eval-append/<subset>/...  the same, 8B and BM25 only
# Compare against results/rewrites/Qwen2.5-VL-3B-Instruct/eval-{replace,append}/ (the untrained 3B; its append
# knowledge score, 68.5 under the 8B, is the bar any trained run has to beat: docs/evqa_tuning.md) and the tables.
set -euo pipefail
cd "$(dirname "$0")/../.."
run="${1:?usage: $0 <run_name> [subsets...]}"; shift || true
subsets="${*:-knowledge theorem negation design traffic}"
merged="runs/grpo/$run/merged"
[ -d "$merged" ] || { echo "no merged policy at $merged (did 02_train.py finish?)"; exit 1; }
out="results/grpo/$run/rewrites"
mkdir -p "results/grpo/$run" logs

# A run trained on a named prompt variant (prompt.variant in its resolved config) is scored with the same prompt.
variant=$(uv run python -c 'import json,sys; c=json.load(open(sys.argv[1]))["grpo"]; print(c.get("prompt",{}).get("variant") or "")' \
          "runs/grpo/$run/config.resolved.json" 2>/dev/null || true)
prompt_args=()
[[ -n "$variant" ]] && { prompt_args=(--prompt-variant "$variant"); echo "== prompt variant: $variant (from the run's resolved config)"; }
# A run whose reward embedded only the <answer> part (reward.completion_part, the think_answer prompt) is scored on that part.
part=$(uv run python -c 'import json,sys; c=json.load(open(sys.argv[1]))["grpo"]; print(c.get("reward",{}).get("completion_part") or "whole")' \
       "runs/grpo/$run/config.resolved.json" 2>/dev/null || echo whole)
part_args=(--rewrite-part "$part")
[[ "$part" != whole ]] && echo "== rewrite part: $part (from the run's resolved config)"

echo "== rewriting $subsets with $merged"
uv run python scripts/rewrite/01_prompted_vlm.py --model "$merged" --out-dir "$out" --subset $subsets ${prompt_args[@]+"${prompt_args[@]}"}

for emb in Qwen/Qwen3-Embedding-8B Qwen/Qwen3-Embedding-4B; do
  bs=8; modes="replace"
  [[ "$emb" == *8B ]] && { bs=4; modes="replace append"; }   # one embedder load, both modes, 8B only
  echo "== scoring with $emb ($modes)"
  uv run python scripts/eval/eval_stage2.py --rewrites "$out/merged" --rewrite-mode $modes "${part_args[@]}" \
      --embedder "$emb" --batch-size $bs --subset $subsets
done
echo "done: results under results/grpo/$run/"
