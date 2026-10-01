#!/usr/bin/env bash
# One-off Qwen3-Embedding-8B pass over all five MRMR subsets (approved by Hector, Sep 30 2026):
#   embed 8B -> FAISS (no BM25, already built) -> dense eval -> official cross-check, per subset.
# Captions already exist; the embedder stays frozen. Small subsets first so results land early.
#
#   nohup scripts/index/run_8b_all.sh > logs/driver_8b.log 2>&1 &

set -u
cd "$(dirname "$0")/../.."
mkdir -p logs
export PYTHONUNBUFFERED=1

STATUS="uv run python scripts/eval/write_status.py"
CAP=Qwen2-VL-2B-Instruct
E8B=Qwen/Qwen3-Embedding-8B
TAG=dense-Qwen3-Embedding-8B
BS=4   # 16 GB of weights on the 32 GB 5090 next to whisper-server; keep activations small

log() { echo "$(date '+%F %T') $*"; }

commit() {
  git add -A
  if ! git diff --cached --quiet; then git commit -q -m "$1" && log "committed: $1"; fi
}

step() {  # step <name> <logfile> <command...>
  local name="$1" logfile="logs/$2"; shift 2
  log "START $name -> $logfile"
  $STATUS --set-running "$name" > /dev/null
  commit "status: running $name"
  if "$@" >> "$logfile" 2>&1; then
    $STATUS --mark-done "$name" > /dev/null
    commit "8B: $name done"
    log "DONE  $name"
  else
    $STATUS --mark-failed "$name" > /dev/null
    commit "status: $name FAILED"
    log "FAIL  $name (see $logfile)"; exit 1
  fi
}

crosscheck() {  # crosscheck <subset>
  local s="$1"
  .venv-mteb/bin/python scripts/eval/crosscheck_mteb.py \
    --run "results/$CAP/$s/$TAG/run.trec" \
    --qrels "data/mrmr/$s/qrels.tsv" \
    --metrics "results/$CAP/$s/$TAG/metrics.json"
}

for s in negation design traffic theorem knowledge; do
  step "$s: embed with Qwen3-Embedding-8B" embed_${s}_8B.log \
    uv run python scripts/index/03_embed_corpus.py --subset $s --embedder $E8B --batch-size $BS
  step "$s: FAISS index (8B)" index_${s}_8B.log \
    uv run python scripts/index/04_build_index.py --subset $s --embedder $E8B --no-bm25
  step "$s: eval 8B dense" eval_${s}_8B.log \
    uv run python scripts/eval/eval_stage2.py --subset $s --embedder $E8B --retriever dense --batch-size $BS --show 3
  step "$s: official cross-check (8B dense)" crosscheck_${s}_8B.log crosscheck $s
done

log "ALL DONE"
