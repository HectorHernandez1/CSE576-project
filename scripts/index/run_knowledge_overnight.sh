#!/usr/bin/env bash
# Autonomous driver for the MRMR `knowledge` subset (approved by Hector, Sep 29 2026):
#   download (~31 GB, shard-checkpointed) -> caption new images (vLLM) -> embed 0.6B -> FAISS + BM25
#   -> eval + official cross-check -> embed 4B -> FAISS -> eval + cross-check.
# Every step is resumable, logs to logs/<step>.log, updates STATUS.md and commits when it finishes.
#
#   nohup scripts/index/run_knowledge_overnight.sh > logs/driver.log 2>&1 &

set -u
cd "$(dirname "$0")/../.."
mkdir -p logs
export PYTHONUNBUFFERED=1

STATUS="uv run python scripts/eval/write_status.py"
CAP=Qwen2-VL-2B-Instruct
E06=Qwen/Qwen3-Embedding-0.6B
E4B=Qwen/Qwen3-Embedding-4B

log() { echo "$(date '+%F %T') $*"; }

commit() {  # commit <message>; only if something changed (data/artifacts/results/logs are git-ignored)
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
    commit "knowledge: $name done"
    log "DONE  $name"
  else
    $STATUS --mark-failed "$name" > /dev/null
    commit "status: $name FAILED"
    log "FAIL  $name (see $logfile)"; exit 1
  fi
}

crosscheck() {  # crosscheck <tag>   (compares our metrics with the official MRMR/MTEB evaluator)
  local tag="$1" py=.venv-mteb/bin/python
  until $py -c "import mteb" 2>/dev/null; do log "waiting for .venv-mteb"; sleep 60; done
  $py scripts/eval/crosscheck_mteb.py \
    --run "results/$CAP/knowledge/$tag/run.trec" \
    --qrels data/mrmr/knowledge/qrels.tsv \
    --metrics "results/$CAP/knowledge/$tag/metrics.json"
}

# do not overlap with a still-running 4B pass on the small subsets
while pgrep -f "Qwen3-Embedding-4B --batch-size 8" > /dev/null; do log "waiting for the 4B run"; sleep 60; done

step "knowledge: download (26,223 docs, ~31 GB, shard-checkpointed)" download_knowledge.log \
  uv run python scripts/index/01_download_mrmr.py --subset knowledge --approve-large

step "knowledge: caption doc + query images (Qwen2-VL-2B via vLLM)" caption_knowledge.log \
  uv run python scripts/index/02_caption_images.py --subset knowledge

step "knowledge: embed with Qwen3-Embedding-0.6B" embed_knowledge_0.6B.log \
  uv run python scripts/index/03_embed_corpus.py --subset knowledge --embedder $E06

step "knowledge: FAISS + BM25 index (0.6B)" index_knowledge_0.6B.log \
  uv run python scripts/index/04_build_index.py --subset knowledge --embedder $E06

step "knowledge: eval 0.6B dense + BM25" eval_knowledge_0.6B.log \
  uv run python scripts/eval/eval_stage2.py --subset knowledge --embedder $E06 --retriever both --show 3

step "knowledge: official cross-check (0.6B dense)" crosscheck_knowledge.log crosscheck dense-Qwen3-Embedding-0.6B
step "knowledge: official cross-check (BM25)" crosscheck_knowledge.log crosscheck bm25

step "knowledge: embed with Qwen3-Embedding-4B" embed_knowledge_4B.log \
  uv run python scripts/index/03_embed_corpus.py --subset knowledge --embedder $E4B --batch-size 8

step "knowledge: FAISS index (4B)" index_knowledge_4B.log \
  uv run python scripts/index/04_build_index.py --subset knowledge --embedder $E4B --no-bm25

step "knowledge: eval 4B dense" eval_knowledge_4B.log \
  uv run python scripts/eval/eval_stage2.py --subset knowledge --embedder $E4B --retriever dense --batch-size 8 --show 3

step "knowledge: official cross-check (4B dense)" crosscheck_knowledge.log crosscheck dense-Qwen3-Embedding-4B

log "ALL DONE"
