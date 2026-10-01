# MM-RQR: Multimodal Reinforced Query Reasoning for Reasoning-Intensive Retrieval

CSE 576 (Fall 2026), Project 11, Team 2. Mentor: Sandipan De.

Two-stage pipeline: **stage 1** a small vision-language model rewrites an image+text query into a reasoned
search query (trained with GRPO, our contribution); **stage 2** an off-the-shelf retriever searches a
captioned document index. Evaluated on [MRMR](https://huggingface.co/MRMRbenchmark).

This repo currently contains **box 1 of the plan: the one-time search-index setup**
(MRMR corpus -> caption images -> embed documents -> vector + BM25 index), plus the stage-2-only
evaluation used to validate it ("2 only" row of the experiment table).

## Layout

```
mmrqr/common/    data loading, text assembly, embedding, evaluation   (shared by everything)
mmrqr/index/     captioning, indexing, retrieval                     (box 1)
mmrqr/train/     GRPO training                                       (box 2, reserved)
mmrqr/rewrite/   stage-1 rewriters                                   (box 3, reserved)
scripts/index/   01_download_mrmr, 02_caption_images, 03_embed_corpus, 04_build_index
scripts/eval/    eval_stage2, crosscheck_mteb
configs/         index.yaml is the single source of truth for models, prompts, paths
```

Import rule: `index`, `train` and `rewrite` may import from `common`; `train` and `rewrite` never import
from each other (`tests/test_layering.py` enforces this).

## Setup

Requires an NVIDIA GPU (developed on an RTX 5090, 32 GB) and [uv](https://docs.astral.sh/uv/).

```bash
uv sync                 # index + eval dependencies (vLLM, transformers, faiss, bm25s, ...)
uv sync --extra train   # add trl / peft / deepspeed later for GRPO
uv run pytest
```

Versions that worked on the 5090 (Blackwell, sm_120): vllm 0.30.0, torch 2.13.0+cu130, transformers 5.17.0,
sentence-transformers 6.1.0. Two things to know:

- vLLM's FlashInfer *sampler* is JIT-compiled and needs an nvcc at least as new as torch's CUDA; with the
  system nvcc 12.8 it fails with "FlashInfer requires GPUs with sm75 or higher". The captioner sets
  `VLLM_USE_FLASHINFER_SAMPLER=0` (vLLM's torch sampler), which is all we need. Attention uses FlashAttention.
- `captioning.gpu_memory_utilization` is 0.6 in the config so vLLM starts even when another process holds a
  few GB of the GPU.

## Building the index

Each step is resumable and takes `--subset` (default: theorem, negation, design, traffic) and `--limit N`
for smoke runs. The `knowledge` subset is ~31 GB of images and requires `--approve-large`.

```bash
uv run python scripts/index/01_download_mrmr.py            # remote parquet -> data/mrmr/<subset>/
uv run python scripts/index/02_caption_images.py           # Qwen2-VL-2B via vLLM -> artifacts/captions/
uv run python scripts/index/03_embed_corpus.py             # Qwen3-Embedding-0.6B -> artifacts/embeddings/
uv run python scripts/index/04_build_index.py              # FAISS flat IP + BM25 -> artifacts/index/
uv run python scripts/eval/eval_stage2.py --show 2         # nDCG@10 / Recall@100 per subset and category
```

For a second embedder, pass `--embedder Qwen/Qwen3-Embedding-4B` to steps 3, 4 and the eval
(`--batch-size 8`; use `--batch-size 4` for 8B). `scripts/index/run_8b_all.sh` runs the one-off 8B pass over all
five subsets (embed, FAISS, dense eval, official cross-check); captions and BM25 are reused.

Models follow MRMR's best reported setup (captions from Qwen2-VL-2B-Instruct with the prompt
"Describe the image"; a text embedder over captioned documents), with small embedders (0.6B, then 4B)
per the professor's guidance. The 8B embedder was run once (Sep 30, 2026) only to reproduce the paper's
reference row; it is not the default and is not used as the GRPO reward embedder. Query-side instructions are the paper's Table 6; documents get none.

### What the data step does

The HF parquet shards carry a `vision` column (a page screenshot per document, about a quarter of the bytes)
that only screenshot-based retrievers need. Step 1 opens each shard over HTTP and reads only the other
columns through range requests, so those bytes are never transferred. Images are written once by content
hash (`images/<sha1>.<ext>`, downscaled to 1024 px), and `<image N>` / `<image>` placeholders in the text
are resolved by `mmrqr/common/text_assembly.py` into `[Image N: <caption>]` when text is assembled.

Observed on the four small subsets (Sep 29, 2026): download 248 MB total in ~3 min; 1,887 unique images
captioned in ~1 min after a ~1 min vLLM startup; theorem (14,257 docs) embedded in 87 s with the 0.6B model.
Knowledge (26,223 docs) embedded in 228 s (0.6B, batch 32), 816 s (4B, batch 8) and 1,245 s (8B, batch 4, ~17 GB
GPU); the full 8B pass over all five subsets took 31 min on the RTX 5090.

| subset   | docs   | queries | qrels | unique images |
|----------|-------:|--------:|------:|--------------:|
| theorem  | 14,257 |     512 | 1,236 |           575 |
| negation |    800 |     200 |   200 |           200 |
| design   |    700 |      88 |    88 |           115 |
| traffic  |    796 |      80 |   144 |           997 |

## Results: stage 2 only (original query + captions)

<!-- results:start -->
nDCG@10 / Recall@100 (x100), captions from Qwen2-VL-2B-Instruct, top-100 candidates. Paper reference: Qwen3-Embedding-8B row of MRMR Table 3 (nDCG@10; knowledge and theorem are means of their four categories; negation uses a different metric there).

| retriever | knowledge | theorem | negation | design | traffic |
|---|---:|---:|---:|---:|---:|
| BM25 (captions) | 35.4 / 70.8 | 20.7 / 49.5 | 8.8 / 48.5 | 18.7 / 80.7 | 15.3 / 61.6 |
| Qwen3-Embedding-0.6B | 54.7 / 85.8 | 39.5 / 74.4 | 7.7 / 55.0 | 57.7 / 100.0 | 44.0 / 84.4 |
| Qwen3-Embedding-4B | 64.8 / 91.3 | 43.5 / 77.5 | 7.4 / 50.0 | 61.9 / 100.0 | 46.6 / 93.6 |
| Qwen3-Embedding-8B | 63.4 / 91.8 | 48.2 / 83.7 | 11.1 / 53.5 | 71.3 / 100.0 | 56.9 / 93.6 |
| paper: Qwen3-Embedding-8B | ~68.0 | ~47.3 | ~12.0 | ~67.8 | ~54.2 |
<!-- results:end -->

#### Why our knowledge number is below the paper's 8B row

Verified Sep 30, 2026 (`scripts/eval/official_emulation_knowledge.py`, log `logs/official_emulation_8B.log`).
The paper's T2T baseline (`mteb/tasks/Retrieval/eng/KnowledgeRetrieval.py` in the official fork) loads the older
`MMB-25/knowledge` copy, whose `corpus` config holds only the 993 gold-pool documents and whose `pin_p` config
holds the 25,230 distractors (our `MRMRbenchmark/knowledge` corpus is exactly their union). Captions are substituted
only into the `corpus` config; `pin_p` rows are appended with raw text and their `<image N>` placeholders left
uncaptioned. Half of the knowledge distractors contain images, so the official run embeds gold documents with
richer text than the distractors. Theorem is unaffected (4% of gold and 0% of distractor documents have images),
which is why it reproduces while knowledge does not.

Our pipeline captions every document. Re-embedding knowledge with 8B the official way (captions only on the 993
gold-pool ids, our template otherwise) reproduces the paper: macro mean over the 16 categories 69.3 vs the paper's
70.4 (Table 7), group means Art 71.2 / Humanities 79.7 / Medicine 53.2 / Science 73.2. Also copying the official text format
(`<caption>` substitution, query wrapped in `<...>`) gives 69.2, so the template does not matter. Truncation is not the cause:
only 1.2% of assembled knowledge documents exceed 2048 tokens and no gold document does. The symmetric
(all-captioned) numbers in the table above are the ones we use; they are harder and the fair setup for MM-RQR.

Per-category tables and per-query scores are in `results/<captioner>/<subset>/<retriever>/metrics.json`,
run files in `run.trec`. `STATUS.md` (kept current by `scripts/eval/write_status.py`) lists what has
finished and what is running.

### Cross-check with the official evaluator

`scripts/eval/crosscheck_mteb.py` feeds our run file and qrels through the official MRMR fork of MTEB
(`github.com/rebeccaz4/MRMR`, `RetrievalEvaluator.evaluate`) and compares. On all four subsets nDCG@10 and
Recall@100 agree to 5 decimals (the fork rounds to 5). To repeat it, install the fork in a separate venv
(it needs `transformers<5`, `sentence-transformers<5`, `pillow`, `torchvision`) and run:

```bash
<fork-venv>/bin/python scripts/eval/crosscheck_mteb.py \
  --run results/Qwen2-VL-2B-Instruct/theorem/dense-Qwen3-Embedding-0.6B/run.trec \
  --qrels data/mrmr/theorem/qrels.tsv \
  --metrics results/Qwen2-VL-2B-Instruct/theorem/dense-Qwen3-Embedding-0.6B/metrics.json
```

## Next

- `knowledge` subset (26,223 docs, ~31 GB of images): needs an explicit OK, then
  `01_download_mrmr.py --subset knowledge --approve-large` and the same four steps.
- Box 2 (GRPO training of the stage-1 rewriter) reuses `mmrqr/common/embedding.py` and the saved
  `doc_emb.npy` for the reward; box 3 baselines plug a rewritten query string into `eval_stage2.py`.
