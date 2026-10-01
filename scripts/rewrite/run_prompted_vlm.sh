#!/usr/bin/env bash
# Prompted-VLM query rewriting baseline (row 2), all five MRMR subsets, three rewriters in order:
#   rewrite (vLLM) -> eval with Qwen3-Embedding-4B + BM25, rewrite replacing and appended to the query.
# One commit per finished model (code + README/STATUS tables; results/ is gitignored).
#
#   nohup scripts/rewrite/run_prompted_vlm.sh > logs/driver_rewrite.log 2>&1 &

set -u
cd "$(dirname "$0")/../.."
mkdir -p logs
export PYTHONUNBUFFERED=1

STATUS="uv run python scripts/eval/write_status.py"
E4B=Qwen/Qwen3-Embedding-4B
SUBSETS="knowledge theorem negation design traffic"
MODELS=${MODELS:-"Qwen/Qwen2-VL-2B-Instruct Qwen/Qwen2.5-VL-3B-Instruct Qwen/Qwen2.5-VL-7B-Instruct"}

log() { echo "$(date '+%F %T') $*"; }

commit() {
  git add -A
  if ! git diff --cached --quiet; then git commit -q -m "$1" && log "committed: $1"; fi
}

step() {  # step <name> <logfile> <command...>
  local name="$1" logfile="logs/$2"; shift 2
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

for m in $MODELS; do
  slug=${m##*/}
  step "rewrite: $slug: prompted rewrites, 5 subsets" rewrite_${slug}.log \
    uv run python scripts/rewrite/01_prompted_vlm.py --model $m --subset $SUBSETS
  step "rewrite: $slug: eval 4B dense + BM25 (replace, append)" eval_rewrite_${slug}.log \
    uv run python scripts/eval/eval_stage2.py --subset $SUBSETS --rewrites results/rewrites/$slug \
      --rewrite-mode replace append --embedder $E4B --batch-size 8 --show 2
  commit "rewrite: prompted $slug done (rewrites + 4B/BM25 eval, replace and append)"
done

log "ALL DONE"
