#!/usr/bin/env bash
# Prompt ablation for the prompted-VLM rewriting baseline (Oct 2, 2026). Control = v0 (results/rewrites/, read only).
#   1. v0 re-score: existing rewrites x {BM25 + Qwen3-Embedding-0.6B, 8B}, replace + append -> results/rewrites_ablation/v0/
#   2. v1_keep_specifics, v2_no_guessing: rewrite with 2B / 3B / 7B, then eval x {BM25 + 0.6B, 4B, 8B}, both modes
#   3. PROMPTS.md / RESULTS.md / examples.md
# Resumable per query (RewriteStore) and per step (steps already in logs/steps.json are skipped). One commit per variant.
#
#   nohup scripts/rewrite/run_prompt_ablation.sh > logs/driver_ablation.log 2>&1 &

set -u
cd "$(dirname "$0")/../.."
mkdir -p logs
export PYTHONUNBUFFERED=1

STATUS="uv run python scripts/eval/write_status.py"
E06=Qwen/Qwen3-Embedding-0.6B
E4B=Qwen/Qwen3-Embedding-4B
E8B=Qwen/Qwen3-Embedding-8B
SUBSETS="knowledge theorem negation design traffic"
MODELS=${MODELS:-"Qwen/Qwen2-VL-2B-Instruct Qwen/Qwen2.5-VL-3B-Instruct Qwen/Qwen2.5-VL-7B-Instruct"}
VARIANTS=${VARIANTS:-"v1_keep_specifics v2_no_guessing"}
OUT=results/rewrites_ablation

log() { echo "$(date '+%F %T') $*"; }

commit() {
  git add -A
  if ! git diff --cached --quiet; then git commit -q -m "$1" && log "committed: $1"; fi
}

# vLLM asks for a fixed fraction of the whole GPU and refuses to start if that much is not free. The desktop and
# whisper-server hold a varying 5-8 GB, so size the fraction from what is free now (3 GB headroom for the vision
# encoder's peak, which vLLM under-profiles; at most 0.75,
# the value the v0 run used). This only changes KV-cache headroom, never the greedy outputs.
gpu_frac() {
  nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits | \
    awk -F', ' '{f=($2-$1-3072)/$2; if (f>0.75) f=0.75; printf "%.2f", f}'
}

is_done() { grep -qF "\"$1 (" logs/steps.json 2>/dev/null; }

step() {  # step <name> <logfile> <command...>
  local name="$1" logfile="logs/$2"; shift 2
  if is_done "$name"; then log "SKIP  $name (already done)"; return 0; fi
  log "START $name -> $logfile"
  $STATUS --set-running "$name" > /dev/null
  if "$@" >> "$logfile" 2>&1; then
    $STATUS --mark-done "$name" > /dev/null
    log "DONE  $name"
  else
    $STATUS --mark-failed "$name" > /dev/null
    commit "status: $name FAILED"
    log "FAIL  $name (see $logfile)"; exit 1
  fi
}

# eval_all <rewrites dir> <eval-out dir> <slug> <tag> [skip4b]
eval_all() {
  local rw="$1" out="$2" slug="$3" tag="$4" skip4b="${5:-}"
  step "ablation $tag: $slug: eval BM25 + 0.6B (replace, append)" eval_ablation_${tag}_${slug}_0.6B.log \
    uv run python scripts/eval/eval_stage2.py --subset $SUBSETS --rewrites $rw --eval-out $out \
      --rewrite-mode replace append --embedder $E06 --batch-size 32
  if [ -z "$skip4b" ]; then
    step "ablation $tag: $slug: eval 4B (replace, append)" eval_ablation_${tag}_${slug}_4B.log \
      uv run python scripts/eval/eval_stage2.py --subset $SUBSETS --rewrites $rw --eval-out $out \
        --rewrite-mode replace append --embedder $E4B --batch-size 8 --retriever dense
  fi
  step "ablation $tag: $slug: eval 8B (replace, append)" eval_ablation_${tag}_${slug}_8B.log \
    uv run python scripts/eval/eval_stage2.py --subset $SUBSETS --rewrites $rw --eval-out $out \
      --rewrite-mode replace append --embedder $E8B --batch-size 4 --retriever dense
}

# 1. control: re-score the existing v0 rewrites with the two retrievers they lack (4B + BM25 stay in results/rewrites/;
#    BM25 is re-run here too as a free consistency check).
for m in $MODELS; do
  slug=${m##*/}
  eval_all results/rewrites/$slug $OUT/v0/$slug $slug v0 skip4b
done
commit "ablation: v0 control re-scored with Qwen3-Embedding-0.6B and 8B (replace and append)"

# 2. prompt variants
for v in $VARIANTS; do
  for m in $MODELS; do
    slug=${m##*/}
    step "ablation $v: $slug: prompted rewrites, 5 subsets" rewrite_ablation_${v}_${slug}.log \
      uv run python scripts/rewrite/01_prompted_vlm.py --model $m --subset $SUBSETS --prompt $v \
        --out-dir $OUT/$v --gpu-memory-utilization "$(gpu_frac)"
    eval_all $OUT/$v/$slug $OUT/$v/$slug $slug $v
  done
  uv run python scripts/rewrite/03_ablation_results.py >> logs/ablation_results.log 2>&1 || log "WARN results script failed (see logs/ablation_results.log)"
  commit "ablation: prompt $v done (2B/3B/7B rewrites + BM25/0.6B/4B/8B eval, replace and append)"
done

# 3. tables and examples
step "ablation: RESULTS.md + PROMPTS.md" ablation_results.log uv run python scripts/rewrite/03_ablation_results.py
step "ablation: examples.md (7B, v0/v1/v2, 8B scores)" ablation_examples.log uv run python scripts/rewrite/04_ablation_examples.py
commit "ablation: RESULTS.md, PROMPTS.md, examples.md"
log "ALL DONE"
