# MM-RQR: Multimodal Reinforced Query Reasoning for Reasoning-Intensive Retrieval

CSE 576 (Fall 2026), Project 11, Team 2. Mentor: Sandipan De.

Two-stage pipeline: **stage 1** a small vision-language model rewrites an image+text query into a reasoned
search query (trained with GRPO, our contribution); **stage 2** an off-the-shelf retriever searches a
captioned document index. Evaluated on [MRMR](https://huggingface.co/MRMRbenchmark).

Writing the M1 proposal? Start with [`proposal/README.md`](proposal/README.md): it maps each template section
to the facts, numbers and papers it needs.

This repo currently contains **box 1 of the plan: the one-time search-index setup**
(MRMR corpus -> caption images -> embed documents -> vector + BM25 index), the stage-2-only
evaluation used to validate it ("2 only", row 1 of the experiment table), and the **prompted-VLM query
rewriting baseline** (row 2: a zero-shot VLM rewrites the query before the same retrieval).

## Layout

```
mmrqr/common/    data loading, text assembly, embedding, evaluation   (shared by everything)
mmrqr/index/     captioning, indexing, retrieval                     (box 1)
mmrqr/train/     training set builder (stackexchange.py); grpo/ (data, reward, TRL wiring)  (box 2)
mmrqr/rewrite/   stage-1 rewriters: prompted-VLM baseline (box 3); MM-RQR policy later
scripts/index/   01_download_mrmr, 02_caption_images, 03_embed_corpus, 04_build_index
scripts/rewrite/ 01_prompted_vlm (row 2 baseline), run_prompted_vlm.sh (driver), 02_examples, 03_negation_refusals
scripts/train/   01_build_stackexchange (training set: questions with images + accepted answer)
scripts/grpo/    01_caption_train_images, 02_train (configs/grpo.yaml -> runs/grpo/<run>/), 03_eval_policy.sh, 04_report_run
configs/         index.yaml (pipeline, prompts, paths); grpo.yaml (one training run)
scripts/eval/    eval_stage2 (original or rewritten queries), crosscheck_mteb, write_status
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

## Results: prompted-VLM query rewriting (row 2)

The paper's test-time-scaling baseline (MRMR Section 5.2 / Appendix F.3): a VLM is prompted with the query
images + text to write a reasoning trace, which becomes the search query. MRMR gives no verbatim prompt; it says
it follows BRIGHT (Su et al., 2025), whose prompt is "(1) Identify the essential problem in the post. (2) Think
step by step to reason about what should be included in the relevant documents. (3) Draft an answer." We use
those three steps preceded by the subset's multimodal task instruction (MRMR Table 6), see `rewrite:` in
`configs/index.yaml`. Images are placed at their `<image N>` positions in the chat prompt; decoding is greedy
with at most 1,024 new tokens (the paper did not cap length; its 2B rewrites averaged ~700 GPT-2 tokens).

```bash
uv run python scripts/rewrite/01_prompted_vlm.py --model Qwen/Qwen2-VL-2B-Instruct --subset knowledge theorem negation design traffic
uv run python scripts/eval/eval_stage2.py --rewrites results/rewrites/Qwen2-VL-2B-Instruct \
    --rewrite-mode replace append --embedder Qwen/Qwen3-Embedding-4B --batch-size 8
scripts/launch.sh driver_rewrite scripts/rewrite/run_prompted_vlm.sh          # all three rewriters, both modes
```

Rewrites are `results/rewrites/<model>/<subset>.jsonl` (`{"query_id", "text", "finish_reason", "n_tokens"}`),
resumable per query. **Replace vs. append:** the paper replaces the original query with the trace; we also run
the rewrite appended to the original assembled query (text + query-image captions). Both are reported because
they are only an extra eval pass over the same rewrites; `replace` is the paper-comparable row. Rewriters are
Qwen2-VL-2B-Instruct (the paper's weak VLM, as a sanity check), Qwen2.5-VL-3B-Instruct and
Qwen2.5-VL-7B-Instruct (the MM-RQR policy candidates); the 72B rewriter is skipped. Retrieval uses the
Qwen3-Embedding-4B index and BM25 from the table above.

<!-- rewrite-results:start -->
nDCG@10 / Recall@100 (x100). Same index as above (captions from Qwen2-VL-2B-Instruct); the stage-1 rewrite either *replaces* the original query (the paper's setting) or is *appended* to it (original text + query-image captions, then the rewrite). Rewriter prompt: BRIGHT's three steps (identify the problem, reason about the relevant documents, draft an answer), greedy, max 1,024 new tokens.

| Qwen3-Embedding-4B, query = | knowledge | theorem | negation | design | traffic |
|---|---:|---:|---:|---:|---:|
| original query (no rewrite) | 64.8 / 91.3 | 43.5 / 77.5 | 7.4 / 50.0 | 61.9 / 100.0 | 46.6 / 93.6 |
| Qwen2-VL-2B (replace) | 60.2 / 88.3 | 42.0 / 76.8 | 5.7 / 49.5 | 31.7 / 88.6 | 41.6 / 89.3 |
| Qwen2-VL-2B (append) | 63.9 / 91.1 | 42.7 / 77.4 | 7.8 / 49.0 | 32.6 / 98.9 | 44.0 / 90.5 |
| Qwen2.5-VL-3B (replace) | 64.1 / 88.6 | 44.7 / 80.3 | 3.1 / 32.0 | 21.9 / 93.2 | 46.5 / 86.7 |
| Qwen2.5-VL-3B (append) | 67.2 / 90.9 | 45.3 / 80.7 | 7.7 / 51.0 | 18.6 / 100.0 | 51.2 / 88.5 |
| Qwen2.5-VL-7B (replace) | 69.2 / 92.5 | 46.0 / 80.9 | 6.3 / 52.5 | 58.8 / 100.0 | 52.0 / 92.4 |
| Qwen2.5-VL-7B (append) | 70.0 / 92.8 | 46.0 / 81.0 | 7.6 / 53.5 | 47.4 / 100.0 | 52.9 / 94.8 |
| GRPO 3b_first (replace) | 63.9 / 88.0 | 45.9 / 80.1 | 2.8 / 29.5 | 27.0 / 92.0 | 47.2 / 85.4 |
| GRPO 3b_first (append) | 67.3 / 90.5 | 46.0 / 80.9 | 7.9 / 51.0 | 24.1 / 97.7 | 48.9 / 87.3 |
| GRPO 3b_len (replace) | 67.4 / 92.0 | 43.6 / 80.0 | 7.2 / 49.0 | 52.8 / 96.6 | 47.0 / 84.3 |
| GRPO 3b_len (append) | 67.6 / 92.8 | 44.9 / 79.8 | 8.6 / 52.5 | 59.7 / 100.0 | 46.7 / 91.0 |
| GRPO 3b_len600 (replace) | 64.2 / 88.8 | 43.9 / 79.4 | 7.2 / 49.0 | 39.9 / 85.2 | 44.9 / 86.9 |
| GRPO 3b_len600 (append) | 66.7 / 91.8 | 45.0 / 79.6 | 8.7 / 53.0 | 49.2 / 100.0 | 49.8 / 90.6 |
| GRPO 3b_lr2e-5 (replace) | 65.6 / 90.4 | 44.4 / 80.8 | 5.1 / 40.5 | 29.5 / 88.6 | 44.3 / 85.8 |
| GRPO 3b_lr2e-5 (append) | 67.7 / 92.2 | 45.2 / 80.6 | 7.5 / 50.5 | 30.5 / 98.9 | 46.9 / 89.8 |

| BM25 (captions), query = | knowledge | theorem | negation | design | traffic |
|---|---:|---:|---:|---:|---:|
| original query (no rewrite) | 35.4 / 70.8 | 20.7 / 49.5 | 8.8 / 48.5 | 18.7 / 80.7 | 15.3 / 61.6 |
| Qwen2-VL-2B (replace) | 50.2 / 79.0 | 27.7 / 58.5 | 6.5 / 42.5 | 25.7 / 79.5 | 33.6 / 73.3 |
| Qwen2-VL-2B (append) | 51.0 / 82.2 | 27.8 / 59.4 | 8.6 / 51.5 | 27.0 / 86.4 | 34.2 / 76.4 |
| Qwen2.5-VL-3B (replace) | 52.6 / 79.7 | 30.2 / 63.3 | 2.7 / 24.0 | 14.6 / 56.8 | 37.4 / 79.2 |
| Qwen2.5-VL-3B (append) | 54.2 / 83.6 | 30.2 / 63.9 | 8.0 / 49.5 | 19.7 / 83.0 | 36.6 / 78.3 |
| Qwen2.5-VL-7B (replace) | 61.4 / 87.8 | 31.3 / 65.0 | 6.9 / 44.0 | 41.0 / 92.0 | 33.2 / 78.9 |
| Qwen2.5-VL-7B (append) | 60.8 / 88.2 | 31.2 / 66.5 | 8.9 / 52.0 | 38.2 / 93.2 | 34.8 / 81.2 |
| GRPO 3b_first (replace) | 51.2 / 79.3 | 30.0 / 64.5 | 2.5 / 23.5 | 18.5 / 64.8 | 35.3 / 75.0 |
| GRPO 3b_first (append) | 53.7 / 83.1 | 30.2 / 65.6 | 8.5 / 49.0 | 21.0 / 81.8 | 34.4 / 78.5 |
| GRPO 3b_len (replace) | 54.8 / 82.6 | 29.6 / 62.8 | 8.8 / 43.5 | 24.8 / 85.2 | 37.1 / 76.8 |
| GRPO 3b_len (append) | 50.1 / 81.8 | 27.9 / 60.8 | 9.9 / 51.5 | 24.3 / 85.2 | 28.7 / 75.6 |
| GRPO 3b_len600 (replace) | 47.0 / 74.9 | 27.9 / 58.8 | 8.7 / 44.0 | 26.5 / 61.4 | 34.6 / 75.6 |
| GRPO 3b_len600 (append) | 46.7 / 79.1 | 26.2 / 58.6 | 9.8 / 52.0 | 25.1 / 78.4 | 25.1 / 76.7 |
| GRPO 3b_lr2e-5 (replace) | 56.2 / 82.5 | 29.7 / 61.4 | 6.8 / 37.5 | 24.0 / 62.5 | 36.6 / 75.1 |
| GRPO 3b_lr2e-5 (append) | 54.9 / 85.2 | 29.7 / 63.1 | 9.3 / 50.5 | 26.0 / 77.3 | 33.3 / 76.1 |

| Qwen3-Embedding-8B, query = | knowledge | theorem | negation | design | traffic |
|---|---:|---:|---:|---:|---:|
| original query (no rewrite) | 63.4 / 91.8 | 48.2 / 83.7 | 11.1 / 53.5 | 71.3 / 100.0 | 56.9 / 93.6 |
| Qwen2.5-VL-3B (replace) | 64.4 / 90.5 | 49.8 / 84.4 | 5.3 / 37.0 | 15.2 / 90.9 | 50.1 / 86.0 |
| Qwen2.5-VL-3B (append) | 68.5 / 92.8 | 48.2 / 84.6 | 11.1 / 57.0 | 13.3 / 93.2 | 53.8 / 88.5 |
| GRPO 3b_first (replace) | 63.4 / 90.6 | 49.5 / 85.2 | 5.2 / 35.5 | 19.7 / 93.2 | 50.6 / 84.2 |
| GRPO 3b_first (append) | 66.8 / 91.9 | 48.5 / 85.2 | 11.1 / 57.5 | 19.0 / 94.3 | 51.4 / 87.3 |
| GRPO 3b_len (replace) | 67.1 / 93.2 | 49.4 / 84.7 | 9.8 / 50.5 | 57.3 / 96.6 | 53.3 / 88.1 |
| GRPO 3b_len (append) | 68.0 / 94.0 | 49.9 / 84.5 | 10.5 / 54.5 | 52.2 / 96.6 | 53.6 / 89.8 |
| GRPO 3b_len600 (replace) | 63.7 / 91.2 | 48.8 / 83.9 | 10.5 / 53.0 | 37.3 / 90.9 | 49.2 / 85.2 |
| GRPO 3b_len600 (append) | 66.9 / 93.1 | 49.7 / 84.9 | 11.0 / 54.5 | 41.1 / 100.0 | 51.4 / 90.4 |
| GRPO 3b_lr2e-5 (replace) | 66.6 / 91.8 | 49.6 / 86.2 | 8.2 / 46.0 | 28.6 / 87.5 | 50.6 / 86.5 |
| GRPO 3b_lr2e-5 (append) | 69.3 / 93.7 | 49.0 / 85.1 | 11.3 / 55.0 | 28.4 / 94.3 | 52.4 / 87.5 |

Paper reference (MRMR Appendix F.3, Tables 9-10): nDCG@10 of two multimodal retrievers over raw images (no captions), original query vs. rewrite *replacing* it; knowledge/theorem only, means of the four category groups printed there.

| paper: retriever / query | knowledge | theorem |
|---|---:|---:|
| GME-Qwen2-VL / original | 46.7 | 35.0 |
| GME-Qwen2-VL / Qwen2-VL-2B | 57.0 | 35.0 |
| GME-Qwen2-VL / Qwen2.5-VL-72B | 72.0 | 39.5 |
| Ops-MM-Embedding / original | 67.4 | 37.4 |
| Ops-MM-Embedding / Qwen2-VL-2B | 62.0 | 35.0 |
| Ops-MM-Embedding / Qwen2.5-VL-72B | 68.5 | 40.1 |
<!-- rewrite-results:end -->

**What the table says (Oct 1, 2026).** With the strong retriever (Qwen3-Embedding-4B) the 2B rewrite hurts on
every subset in replace mode, reproducing the paper's Table 10 finding that a weak VLM's expansion degrades a strong
retriever; with BM25 it helps a lot (knowledge 35.4 to 50.2), the BRIGHT pattern. Gains grow with rewriter size: the
7B beats the original query on knowledge (69.2 vs 64.8), theorem (46.0 vs 43.5) and traffic (52.0 vs 46.6) even in
replace mode, and append adds a little more (knowledge 70.0). Two subsets resist: design, where the queries carry
exact dimensions that every rewrite drops (replace collapses it; append keeps most of it), and negation, where the
task needs a contradicting caption and a reasoning trace is the wrong object (the 3B often refuses outright).
**Mode decision:** `replace` is the paper-comparable row and is what we report as "prompted VLM rewriting";
`append` is kept in the table because it is never much worse and is the safer default when the original query
holds specifics (design). Rewrites that answer the question instead of expanding it are common and help only
when the answer is right; see `results/rewrites/examples.md` (two queries per subset, one helped, one hurt, with the
2B / 3B / 7B rewrites side by side and reviewed flags) and `scripts/rewrite/02_examples.py`. Timings on the 5090:
2B rewrites all 1,435 queries in ~3.5 min, 3B ~5 min, 7B ~10 min (after a 16 GB download); each eval pass ~1.5 min.

**Why negation drops (Oct 4, 2026).** Negation queries are image-only, so the no-rewrite query is the image
caption, and the documents are object lists ("This image includes person, umbrella, handbag but no bus."; the
gold one names an object that is present). The rewrite does not add noise on top of the caption, it removes the
image content: the 3B rewrite is shorter than the caption and in 174 of 200 queries it says there is nothing
contradictory to find, so the gold document's object names appear in 7% of 3B rewrites against 26% of captions.
The 2B and 7B refuse less but write reasoning traces that look nothing like the documents, so no rewriter beats
the caption in replace mode, and append only matches it. From `scripts/rewrite/03_negation_refusals.py`
(refusals by keyword heuristic; `--tag dense-Qwen3-Embedding-8B` for another retriever):

| negation, Qwen3-Embedding-4B, query = | refusals | mean words | gold object names in query | nDCG@10 replace | nDCG@10 append | gold in top 10 (replace) |
|---|---:|---:|---:|---:|---:|---:|
| original query (caption) | 0 / 200 | 100 | 26% | 7.4 | | 29 |
| Qwen2-VL-2B | 48 / 200 | 137 | 17% | 5.7 | 7.8 | 26 |
| Qwen2.5-VL-3B | 174 / 200 | 86 | 7% | 3.1 | 7.7 | 15 |
| Qwen2.5-VL-7B | 14 / 200 | 244 | 17% | 6.3 | 7.6 | 29 |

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

## Training set: StackExchange questions with images (box 2, step 1)

MRMR has no training split, so the GRPO rewriter trains on StackExchange questions that include images, paired with
the asker's accepted answer as the positive document. The source is `HuggingFaceH4/stack-exchange-preferences`, the
dump TongSearch-QR / RQR trained on (they kept text-only posts and at most 1,500 questions per category; we keep the
posts with images and the same cap per site). Settings are under `training_data:` in `configs/index.yaml`.

```bash
uv run python scripts/train/01_build_stackexchange.py --list-sites
uv run python scripts/train/01_build_stackexchange.py --site 3dprinting.stackexchange.com --limit 300   # smoke run
scripts/launch.sh build_stackexchange uv run python scripts/train/01_build_stackexchange.py        # all sites + merge
uv run python scripts/train/01_build_stackexchange.py --merge-only --max-per-site 500                  # re-cut train/dev
```

A question is kept when it has an accepted answer with `pm_score >= 1` (accepted and not downvoted), 1 to 4 images
that all download, 50 to 4,000 characters of text, and an answer of 50 to 6,000 characters. Text comes from the post
HTML with each `<img>` replaced by an `<image N>` placeholder, so records have the MRMR layout
(`text` + `images[{n, path, sha1, ...}]`) and `text_assembly`, the captioner and `build_content` work on them
unchanged. The dump has no question titles. Images are fetched from `i.sstatic.net` (where `i.stack.imgur.com`
moved) and stored by content hash under `data/stackexchange/images/`, downscaled to 1,024 px. The host sits behind
Cloudflare and answers a burst of parallel downloads with a 429 challenge page for a minute or two (the first full
run, at 16 workers, lost 30 to 90% of each site's questions that way), so downloads are paced
(`training_data.download_rate`, 8 requests/s over 4 workers), a 429 pauses every worker and retries with doubling
backoff, and a site that still had throttled questions is not marked done, so a rerun retries just those.
Each site is scanned in full first (text only, 1,000 to 2,000 rows/s), then images are fetched for a seeded random
sample of its candidates until 1,500 are kept, so a big site costs only the images it contributes: the first run
fetched every image of a site before the merge applied the cap and spent 85 min on electronics (14k questions kept,
1,500 used), which would have made the full build a multi-day job.

- **Sites:** every non-meta site except Stack Overflow (6.5M questions, mostly code and error screenshots).
  Estimate from the first parquet shard of each of the 177 sites (Oct 10, 2026): about 53k image+accepted pairs
  before the text filters, more on the multi-shard sites (math, physics, tex, electronics), 45k under the
  1,500-per-site cap. Highest yields: blender, mathematica, graphicdesign, ux, puzzling, diy.
- **Leakage:** MM-BRIGHT is built from 29 StackExchange sites; its 1,541 query post ids (from
  `mm-bright/MM-BRIGHT` `examples/<domain>.parquet`) are excluded by (site, post id). `psychology` maps to
  `cogsci.stackexchange.com` and `medicalsciences` to `health.stackexchange.com`, the sites' names in the dump;
  `bioacoustics` opened after the dump. MRMR's queries come from MMMU-Pro, not StackExchange.
- **Split:** 5% dev by a hash of the record id (stable across reruns and caps); `train.jsonl` / `dev.jsonl`.
- Smoke run (3dprinting, 300 rows): 35 candidates, 1 dead image, 34 kept with 56 images, 4 s.
- **Full build (finished Oct 11, 2026, 15:08; ~20 h of wall clock over two days, most of it waiting on the
  image host):** 171 sites, **70,548 train / 3,726 dev** questions, 103,472 unique images (104,060 image slots:
  71% of questions have one image, 21% two, 6% three, 2% four), 13 GB under `data/stackexchange/images/`,
  13 questions dropped for an image over 50:1. 23 sites hit the 1,500 cap (apple, askubuntu, blender, dba, diy,
  electronics, gaming, gis, magento, math, music, photo, physics, puzzling, salesforce, scifi, serverfault,
  sharepoint, stats, superuser, tex, unix, ux); the long tail is thin (8 sites under 10 questions). More than the
  45k estimate because the multi-shard sites were only sampled from their first shard in the estimate.
  `logs/build_stackexchange.part1.log` + `logs/build_stackexchange.log` are the run.

## GRPO training of the rewriter (box 2, step 2)

Everything for a training run sits in its own places: the code in `mmrqr/train/grpo/` (`data.py` examples,
`reward.py` the reward, `run.py` the TRL wiring), the step scripts in `scripts/grpo/`, every setting in
`configs/grpo.yaml`, and all outputs under `runs/grpo/<run_name>/` (gitignored). Install the extra first:
`uv sync --extra train` (trl 1.14, peft, datasets).

**What the run does.** For each training question the policy (Qwen2.5-VL-3B-Instruct with LoRA adapters on its
language layers, vision tower frozen) sees the question text and the images themselves under the v0 prompt and
samples 16 rewrites with vLLM. Each rewrite gets the proposal's reward: cosine of the rewrite to the accepted
answer minus cosine of the original query (text + image captions, our no-rewrite query) to the answer, both under
a frozen Qwen3-Embedding-0.6B. So a rewrite scores above zero only when it is closer to the answer than the
caption was. GRPO normalizes the 16 rewards within the group, takes a clipped policy-gradient step toward the
better rewrites, and a KL term (0.008, as in RQR) keeps the policy near the untrained model. Learning rate 2e-5
(RQR's 1e-6 is a full-fine-tuning rate and moved the LoRA adapter nowhere, see the first run), 500 completion
tokens, 2 questions x 16 rewrites per optimizer step, 300 steps. From the third run on, `reward.length_penalty`
subtracts up to 0.05 (about one within-batch reward std) from a rollout that fills the token budget, linearly from
`reward.length_free_tokens` (128), and capped rollouts keep their gradient (`mask_truncated_completions: false`), so
the penalty is what pushes the policy off the cap. At the end the adapter is merged into the base weights so the
policy loads in vLLM like any other model.

```bash
uv run python scripts/grpo/01_caption_train_images.py          # captions for the training images (shared cache)
uv run python scripts/grpo/02_train.py --smoke                  # 3 tiny steps end to end, ~5 min: proves the loop
scripts/launch.sh watch_3b_len600 scripts/grpo/watch_run.sh 3b_len600   # the real run, under the watchdog (auto-resume)
# A new run re-embeds the 70k reward targets (~40 min) unless it finds runs/grpo/<run>/targets.npz; the file is the
# same for every run with the same data and reward embedder, so copy it from the previous run first:
#   mkdir -p runs/grpo/<new> && cp runs/grpo/<prev>/targets.npz runs/grpo/<new>/
scripts/grpo/03_eval_policy.sh 3b_first                          # rewrite MRMR with the policy, score with 8B and 4B
uv run python scripts/grpo/04_report_run.py 3b_first --examples 4   # results/grpo/3b_first/report.md + curves.png
uv run python scripts/grpo/02_train.py --run-name 3b_append --set reward.score=append   # a variant run
```

**Report.** `04_report_run.py` writes `results/grpo/<run>/report.md` (committed, like `results/rewrites/examples.md`)
from the run's own logs: the headline numbers, curves of reward (train and dev), base vs rewrite cosine, KL,
completion length and clipped ratio, the per-step table, and the best and worst logged rollout of the first and last
step. With `--examples N` it also rewrites N dev questions with the untrained model and the merged policy (greedy, in
subprocesses, since vLLM does not free the GPU in-process) and scores both with the training reward, so the same
question is shown before and after. It only needs the latest checkpoint, so it also works on a run in progress.
The smoke run's report is at `results/grpo/3b_first_smoke/report.md`.

Two settings TRL 1.14 needs that are easy to miss: `model_init_kwargs: {dtype: bfloat16}` (a model given by name is
otherwise loaded in float32, which does not fit next to the vLLM engine on 32 GB), and the engine must process images
with the same `max_pixels` as the trainer's processor or the two disagree on the number of vision tokens; `GRPOConfig`
has no field for that, so `run.py` wraps the engine constructor (`patch_vllm_engine`).

Smoke run (Oct 10, 2026; 3 steps x 4 rollouts x 64 tokens on 64 provisional examples): generation, reward, backward,
checkpoint and merge all ran, 15 s of training after ~50 s of model loading; rewards were negative (-0.03 to -0.3) as
expected for rewrites cut at 64 tokens, `reward/empty_frac` 0, `kl` ~0.

**First training run: what to watch** in the log (TRL prints a metrics line every step; the history is also in
`runs/grpo/<run>/checkpoints/checkpoint-<step>/trainer_state.json`):

- `reward` (mean over the group) should drift up from around 0 and `reward_std` should stay well above 0. If
  every rewrite in a group gets the same reward there is no gradient.
- `rewards/embedding_gain/mean` is the raw cosine gain, typically a few hundredths. `reward/base_cos` is the
  caption's score the policy has to beat; `reward/empty_frac` should be 0.
- `completions/mean_length` should not race to the 500-token cap (`completions/clipped_ratio` near 1 means the
  cap is binding and those rollouts get no gradient) and should not collapse toward 0.
- `kl` should stay small (well below 1). A fast-growing KL with a jumping reward means the policy found a
  shortcut; look at the printed sample completions.
- The dev eval every 50 steps reports the same reward on 256 held-out questions; that number, not the MRMR
  scores, picks the checkpoint.

A 3B step (2 questions, 32 rollouts) takes on the order of a minute on the 5090, so the first run is a few hours.
If it runs out of memory: lower `vllm_gpu_memory_utilization` to 0.3, set `per_device_train_batch_size: 2` with
`gradient_accumulation_steps: 16` and `steps_per_generation: 16`, or `data.max_images: 2`. `use_vllm: false` falls
back to Hugging Face generation, several times slower but without the duplicate copy of the weights.

**Evaluation** is the prompted-baseline pipeline with the policy as the rewriter: `03_eval_policy.sh` writes
rewrites to `results/grpo/<run>/rewrites/merged/<subset>.jsonl` and metrics under `eval-replace/` and
`eval-append/` there, for the 8B index (main row) and 4B (secondary). Compare to the untrained 3B rows in the
tables above; a gain smaller than the noise floor (1 point on knowledge/theorem/negation, 4 on design/traffic)
is not a result.

### First run: `3b_first` (Oct 11-12, 2026)

300 steps, 3 h 09 min of training on the 5090 (plus two crashes fixed on the way: a CUDA OOM at batch 4, now
2 x 16 accumulation with vLLM at 0.3 of the card, and a 9.7k-token prompt over the 8,192 vLLM context, now
12,288). Run report with curves and before/after dev rewrites: `results/grpo/3b_first/report.md`.

**The policy did not move.** Dev embedding gain at steps 50 to 300: -0.062, -0.065, -0.061, -0.066, -0.061,
-0.062 (rewrite cos 0.54 vs the caption baseline's 0.605); KL stayed near 0.001 for the whole run. On MRMR the
merged policy lands within the noise floor of the untrained 3B on every subset (table above: 63.9 vs 64.1 on
knowledge with 4B, replace). Read: learning rate 1e-6 is RQR's full-fine-tuning rate; a rank-16 LoRA needs
something like 1e-5 to 1e-4 to change the policy in 300 steps. What the run did establish: the loop (vLLM
colocate, reward cache, checkpoint resume, merge, eval) works end to end with the committed config.

## Running on ASU Sol (one 80 GB card)

Sol gets the finished training set and the model weights from the desktop and trains the full model, RQR's own
setup, where the 5090 can only fit a LoRA. Nothing is downloaded on Sol (compute nodes have no outbound internet).

```bash
# on the desktop: ~19 GB total, once
scripts/grpo/sol_pack.sh <asurite>@sol.asu.edu /scratch/<asurite>/CSE576-project /scratch/<asurite>/hf
# on a Sol login node, in the cloned repo
export HF_HOME=/scratch/<asurite>/hf HF_HUB_OFFLINE=1
uv sync --extra train && uv run pytest
sbatch scripts/grpo/sol_train.sbatch                                   # configs/grpo_sol.yaml, run 3b_full
sbatch scripts/grpo/sol_train.sbatch --run-name 3b_full_s1 --set grpo.seed=1   # a variant; same flags as 02_train.py
```

What goes over (measured Oct 12, 2026): the 103,472 images that `train.jsonl`/`dev.jsonl` reference (9.7 GB; the
images folder on the desktop holds 13 GB because early uncapped builds left unused files), the two jsonl files
(175 MB), `artifacts/captions/` (94 MB), and the Hugging Face snapshots of Qwen2.5-VL-3B-Instruct (7.1 GB) and
Qwen3-Embedding-0.6B (1.2 GB) into `HF_HOME/hub`. MRMR evaluation stays on the desktop (its `artifacts/` are 2.6 GB
plus 31 GB of knowledge images); copy `runs/grpo/<run>/merged` back (7 GB) and run `03_eval_policy.sh`.

`configs/grpo_sol.yaml` differs from `grpo.yaml` in three places, each marked "Sol:" in the file: `policy.lora: null`
(full fine-tuning), fp32 master weights (`model_init_kwargs: {dtype: float32}`; at learning rate 1e-6 a bf16 weight
cannot represent the update, so a pure-bf16 full fine-tune silently does not train), and vLLM at 0.2 of the card.
Budget on 80 GB: 48 GB of weights, gradients and Adam states, a few GB of activations at batch 2 with gradient
checkpointing, 16 GB for vLLM. A checkpoint is ~36 GB, `save_total_limit: 3`. The sbatch script resumes from the
run's last checkpoint by itself when one exists, so a requeue or a second submit continues the run. Two things to
check on the first job: the node's driver against the torch wheel (`uv.lock` pins the cu130 build that the 5090
needs; if `nvidia-smi` on Sol reports CUDA below 13.0, pin torch to the cu128 index instead) and whether a `cuda`
module must be loaded (commented line in the sbatch script). The run report and eval scripts work unchanged on
`runs/grpo/<run>/` once it is copied back.

### Second run: `3b_lr2e-5` (Oct 12, 2026), the learning rate was the blocker

Identical to `3b_first` except `grpo.learning_rate: 2.0e-5` (same seed). 300 steps, 3 h 48 min, no restarts.
Report: `results/grpo/3b_lr2e-5/report.md`.

**The policy learns.** Dev embedding gain -0.051, -0.053, -0.050, -0.049, -0.050, **-0.045** at steps 50 to 300
(first run: flat -0.062 to -0.066); final rewrite cos 0.561 vs the caption baseline 0.608. Around step 50 the
rollouts raced to the 500-token cap (84% clipped, so most got no gradient); by step 300 they were back to 226 tokens
with 3% clipped, so the length pressure resolved itself, but it is the first thing to shape in the reward. KL peaked
at 0.03.

**On MRMR it beats the untrained 3B on knowledge in replace mode under every retriever, by 1.5 to 3.6 points; in
append mode the gain is within noise** (table above). With the 8B index: replace 66.6 vs 64.4 untrained (no-rewrite
63.4, first run 63.4); append **69.3** vs 68.5 untrained and 66.8 first run, so append reaches the best knowledge
number so far but only 0.8 above the untrained policy. With 4B: replace 65.6 vs 64.1, append 67.7 vs 67.2. BM25
replace 56.2 vs 52.6. Design recovers from 19.7 to 28.6 (8B, replace) but rewriting still loses 40 points there
against the original query, and negation, theorem and traffic are within noise. The rewrites still score *below* the captioned query on the dev
reward (gain is negative), so the policy is learning to write a better query than it did untrained, not yet a better
query than no rewrite at all; design is where that shows.

### Third run: `3b_len` (Oct 13, 2026), length shaping fixes design

`configs/grpo.yaml` as committed: the second run plus `reward.length_penalty: 0.05` (subtracted linearly from 128
tokens to the 500-token cap) and `mask_truncated_completions: false`. Same seed and learning rate. 300 steps,
3 h 28 min, no restarts. Report: `results/grpo/3b_len/report.md`.

**The policy learns to write short queries and the reward keeps improving.** Dev gain with the penalty removed:
-0.054, -0.049, -0.035, -0.025, -0.019, **-0.022** at steps 50 to 300 (second run: -0.051 to -0.045), while dev
rollouts went from 341 tokens and 36% clipped to 74 to 100 tokens and none clipped. The step-50 spike of the second
run did not happen (47% clipped at worst, against 84%). The rewrites at the end are one-paragraph restatements of the
question's problem, the BRIGHT "draft an answer" step dropped; the policy kept shortening below the 128-token free
zone on its own, so the penalty paid at the end was 0.001. The cost is KL: with truncated rollouts unmasked it rose
to 0.13 by step 200 and stayed there (second run 0.02), with single-step peaks to 0.4.

**On MRMR it is the first rewriter that does not collapse design, and it beats the second run on every subset in
replace mode under the 8B index.** Replace, 8B: knowledge 67.1 (second run 66.6, untrained 64.4, no rewrite 63.4),
design **57.3** (28.6 / 15.2 / 71.3), traffic 53.3 (50.6 / 50.1 / 56.9), negation 9.8 (8.2 / 5.3 / 11.1), theorem
49.4 (49.6 / 49.8 / 48.2). With 4B, replace: knowledge 67.4 vs 64.1 untrained, design 52.8 vs 21.9; append design
59.7 is within 2 points of the no-rewrite 61.9 and above the untrained 7B's 58.8. BM25 replace knowledge 54.8
(56.2 / 52.6 / 35.4). The MRMR rewrites average 96 tokens on knowledge and 107 on design, all finished (no cap
hits). Read: the untrained 3B's 500-token drafted answers drowned the design query's own terms, and the short
restatement keeps them; the trained 3B now sits 2 points under the untrained 7B on knowledge with 4B (67.4 vs 69.2)
and 6 under it on design (52.8 vs 58.8). Design still loses 14 points to the original query under 8B, so the reward
has further to go there.

### Fourth run: `3b_len600` (Oct 13 to 14, 2026), the best dev reward and the worst MRMR since the first run

`configs/grpo.yaml` as committed: the third run with `max_steps: 600` and `beta: 0.02` (KL weight up from 0.008).
Same seed, data order, reward and learning rate, so the dev points up to step 300 compare one to one with the third
run. 7 h 20 min, no restarts. Report: `results/grpo/3b_len600/report.md`.

**A higher KL weight delays the length collapse by 150 steps, then the same thing happens.** Dev gain with the
penalty removed, steps 50 to 600: -0.058, -0.051, -0.047, -0.045, -0.042, -0.042, -0.032, -0.015, -0.012, -0.012,
**-0.008, -0.010**. At step 300 the run sat at -0.042 with 202-token rollouts and KL 0.026, where the third run had
-0.022, 101 tokens and KL 0.20; between steps 300 and 400 the rollouts halved to about 100 tokens, KL rose to 0.19
and the gain jumped two and a half points. So beta 0.02 does not cap the drift, it postpones it, and the second half
of the run then went a point past the third run's best dev number. The gain is still negative: the rewrite alone
still embeds a little farther from the accepted answer than the captioned question does.

**On MRMR it loses to the third run on nearly every cell, and on knowledge it is back at the no-rewrite number.**
Replace, 8B: knowledge 63.7 (third run 67.1, untrained 64.4, no rewrite 63.4), design 37.3 (57.3), traffic 49.2
(53.3), theorem 48.8 (49.4), negation 10.5 (9.8). Append, 8B: knowledge 66.9 (68.0), design 41.1 (52.2). With 4B,
replace: knowledge 64.2 (67.4), design 39.9 (52.8). BM25 replace knowledge **47.0** (54.8, untrained 52.6). The
rewrites are shorter again (67 words on knowledge against 77, 75 on design against 91) and three of 555 knowledge
rewrites loop to the 500-token cap repeating "the essential problem in the query is to identify the essential
problem" (none did in the third run). Side by side on the same query, the third run's rewrite restates the problem
and keeps a two-sentence answer draft that carries content terms ("downy mildew is a fungal disease", "likely a
desert climate"); the fourth run's rewrite restates the problem twice ("the user is asking about ... the user wants
to know ...") and adds nothing. BM25 shows what that costs: 8 points of lexical overlap with the gold documents gone.

**Read: past a point the dev reward and MRMR disagree, and the disagreement is the reward's fault.** The 0.6B
embedder on StackExchange keeps paying for a paraphrase of the question that is closer to the accepted answer than
the caption query, and the policy finds that a content-free restatement does that best. The 8B retriever on MRMR,
and BM25 above all, want the terms a drafted answer brings. The third run stopped while it still kept the draft; the
fourth trained long enough to drop it. For the full run on Sol this means the reward needs a term that rewards
retrieval rather than embedding proximity (the append-scored reward, or a retrieval reward against the
StackExchange answer pool), and that MRMR, not the dev reward, has to pick the checkpoint. The beta change by
itself cannot be separated from the extra steps here: only the step-500, 550 and 600 checkpoints were kept
(`save_total_limit: 3`), so the step-300 policy of this run was never scored on MRMR.

## Next

- Run 5: the third run's config (300 steps, beta 0.008) with `reward.score: append`, which scores what the rewrite
  adds to the original query and cannot be satisfied by a paraphrase of it. Keep `save_total_limit` high enough to
  score every 100th checkpoint on MRMR, since the dev reward alone picks the wrong one.
- A retrieval reward: recall of the accepted answer among the site's answers under the 0.6B embedder, so that
  dropping content terms costs reward on the training data the way it does on MRMR.
- Larger: the 7B policy once a reward variant tracks MRMR. Sol (above) for the full fine-tune.
