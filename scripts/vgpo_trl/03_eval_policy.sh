#!/usr/bin/env bash
# Evaluate a TRL VGPO policy with the same rewrite-replace MRMR pipeline as GRPO.
set -euo pipefail
cd "$(dirname "$0")/../.."
run="${1:?usage: $0 <run_name> [subsets...]}"; shift || true
subsets="${*:-knowledge theorem negation design traffic}"
merged="runs/vgpo/trl/$run/merged"
[ -d "$merged" ] || { echo "no merged policy at $merged (did scripts/vgpo_trl/02_train.py finish?)"; exit 1; }
out="results/vgpo/trl/$run/rewrites"
mkdir -p "results/vgpo/trl/$run" logs

echo "== rewriting $subsets with $merged"
uv run python scripts/rewrite/01_prompted_vlm.py --model "$merged" --out-dir "$out" --subset $subsets

for emb in Qwen/Qwen3-Embedding-8B Qwen/Qwen3-Embedding-4B; do
  bs=8; [[ "$emb" == *8B ]] && bs=4
  echo "== scoring with $emb"
  uv run python scripts/eval/eval_stage2.py --rewrites "$out/merged" --rewrite-mode replace \
      --embedder "$emb" --batch-size "$bs" --subset $subsets
done
echo "done: results under results/vgpo/trl/$run/"
