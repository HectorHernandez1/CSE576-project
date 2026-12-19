# MM-RQR: Multimodal Reinforced Query Reasoning for Reasoning-Intensive Retrieval

CSE 576 (Fall 2026), Project 11, Team 2. Mentor: Sandipan De.

> © 2026 Siddharth Jain, Haamid Juvale, Priyanshu Patra, Hector Hernandez, Venkata Sai Ganesh Manda\
> Developed as a course project for **CSE 576: Topics in NLP, Fall 2026**, at **Arizona State University**.\
> Course instructor: **Dr. Vivek Gupta**.

Released under the [MIT License](LICENSE), which covers our code, configs, docs and results only; the third-party
models, datasets and libraries keep their own licenses (see "License and notices" at the end).

Two-stage pipeline: **stage 1** a small vision-language model rewrites an image+text query into a reasoned
search query (trained with GRPO, our contribution); **stage 2** an off-the-shelf retriever searches a
captioned document index. Evaluated on [MRMR](https://huggingface.co/MRMRbenchmark).

```mermaid
flowchart LR
  subgraph box1 ["Box 1: search index (built once)"]
    mrmr["MRMR corpus<br/>5 subsets, 42k docs"] -->|"01_download_mrmr"| docs["doc text + images"]
    docs -->|"02_caption_images<br/>Qwen2-VL-2B"| cdocs["captioned docs"]
    cdocs -->|"03_embed_corpus<br/>Qwen3-Embedding 4B / 8B"| faiss[("FAISS index")]
    cdocs -->|"04_build_index"| bm25[("BM25 index")]
  end

  subgraph box2 ["Box 2: train the rewriter"]
    se["StackExchange dump<br/>171 sites"] -->|"01_build_stackexchange"| pairs["74k questions with images<br/>+ accepted answer"]
    pairs -->|"01_caption_train_images<br/>Qwen2-VL-2B"| cpairs["captioned questions"]
    cpairs --> grpo["GRPO (TRL + vLLM)<br/>Qwen2.5-VL-3B, LoRA"]
    reward["reward = cos(rewrite, answer)<br/>− cos(caption query, answer)<br/>Qwen3-Embedding-0.6B"] --> grpo
    grpo -->|"merge adapter"| policy["merged policy"]
  end

  subgraph eval ["Query time (MRMR evaluation)"]
    q["query: text + images"] -->|"caption query images<br/>Qwen2-VL-2B"| cq["captioned query"]
    cq --> rew{"stage 1 rewriter<br/>none / prompted VLM / trained policy"}
    rew -->|"replaces the query"| sq["search query"]
    sq --> ret["stage 2 retriever"]
    ret -->|"eval_stage2"| m["nDCG@10, Recall@100<br/>metrics.json + run.trec"]
  end

  policy -.-> rew
  faiss --> ret
  bm25 --> ret
```

Only the stage-1 rewriter is trained; the captioner, the embedders and the indexes are frozen. Box 1, the prompted
baselines and the 3B LoRA runs of box 2 run on the desktop; the full fine-tune of the 3B runs on ASU Sol, where the
same pipeline also scores the result (see "Running on ASU Sol").

Writing the M1 proposal? Start with [`proposal/README.md`](proposal/README.md): it maps each template section
to the facts, numbers and papers it needs.

This file holds the pipeline, the commands and the headline numbers. The rest lives next to it:

- [`docs/results.md`](docs/results.md): every result table in full (all rewriters, GRPO and VGPO runs, all three
  retrievers), the paper's reference rows, and the commentary on each table.
- [`docs/grpo_runs.md`](docs/grpo_runs.md): every GRPO run so far, one section each, the "Best so far" board, the
  run Queue and the VGPO matched-run comparison.
- [`docs/vgpo.md`](docs/vgpo.md): the TRL VGPO implementation, compatibility notes, and the ablation matrix.
- [`docs/sol.md`](docs/sol.md): training the full model on ASU Sol (transfer, config, job script).
- [`docs/training_set.md`](docs/training_set.md): how the StackExchange build works and its history.
- [`docs/append_mode.md`](docs/append_mode.md): archived append-mode numbers, kept for data review only.
- [`docs/evqa_analysis.md`](docs/evqa_analysis.md): why training on E-VQA made MRMR knowledge worse (runs 11, 20, 21):
  paired CIs, what the policy wrote, where the loss is, threats to validity.
- [`docs/evqa_tuning.md`](docs/evqa_tuning.md): handover for tuning the GRPO settings (tuned on StackExchange) for
  E-VQA: data access, each setting and what to try, order of experiments.
- [`docs/short_expansion_ablation.md`](docs/short_expansion_ablation.md) and `results/query_comparison/` (Siddharth):
  per-query comparison of the original query against the E-VQA policies' append rewrites (runs 20 and 21, 8B
  retriever, nDCG@10, paired CIs, a per-query selection oracle), and a short neutral expansion pilot on 20 design queries (prepared and
  reviewed, not yet scored).
- [`Research_papers/`](Research_papers/README.md): the papers we build on, with links, one line each on how they relate, and the PDFs.
- [`docs/development.md`](docs/development.md): code layout, architecture, commands and the team's working rules.
- [`scripts/demo/`](scripts/demo/README.md): the live demo from the M3 video (trained 7B rewriter, then
  Qwen3-Embedding-4B dense retrieval, one MRMR question at a time).
- [`docs/paper_findings_experiment_A.md`](docs/paper_findings_experiment_A.md): experiment A (runs 39 and 40, rollout
  cap raised to 1,024 tokens) written up for the final report. `figures/`: its chart against the untrained 7B and two
  screenshots of the live demo.
- `reports/`: dated progress reports and the mentor brief. `STATUS.md`: what has run and what is running.

## Reproducing the main results

**Dependencies.** Linux, Python 3.12, [uv](https://docs.astral.sh/uv/), one NVIDIA GPU with 32 GB (every result except
the full-weight runs was produced on an RTX 5090; the full-weight 3B runs used one A100 80 GB on ASU Sol, the 7B two).
`uv sync` installs the pipeline (vLLM, Transformers, FAISS, bm25s, pytrec_eval), `uv sync --extra train` adds TRL, PEFT
and DeepSpeed for training; exact versions are pinned in `uv.lock` and the ones that worked are listed under "Setup".
`uv run pytest` checks the install. Model weights are downloaded from Hugging Face on first use; all paths are set in
`configs/index.yaml` (`paths:`) relative to the repo root, and `data/`, `artifacts/` and `runs/` are not in git.

**Data.**

- MRMR (evaluation): `scripts/index/01_download_mrmr.py` reads the benchmark's Hugging Face parquet files into
  `data/mrmr/<subset>/`. The `knowledge` subset is ~31 GB of images and needs `--approve-large`.
- StackExchange (GRPO training set): `scripts/train/01_build_stackexchange.py` filters
  `HuggingFaceH4/stack-exchange-preferences` to questions with images and an accepted answer and downloads the images
  (70,548 train / 3,726 dev questions, 13 GB; see "Training set" below and [`docs/training_set.md`](docs/training_set.md)).
- E-VQA (second training set, runs 20 to 35): `scripts/train/03_build_evqa.py`, see
  [`docs/evqa_tuning.md`](docs/evqa_tuning.md).

**Steps**, in order (each step is resumable; run long ones through `scripts/launch.sh <name> <command>`):

```bash
S="knowledge theorem negation design traffic"; E8=Qwen/Qwen3-Embedding-8B
# 1. Index and the no-rewrite rows ("Results: stage 2 only")
uv run python scripts/index/01_download_mrmr.py --subset $S --approve-large
uv run python scripts/index/02_caption_images.py --subset $S                  # Qwen2-VL-2B captions
uv run python scripts/index/03_embed_corpus.py --subset $S --embedder $E8 --batch-size 4
uv run python scripts/index/04_build_index.py --subset $S --embedder $E8       # FAISS + BM25
uv run python scripts/eval/eval_stage2.py --subset $S --embedder $E8 --batch-size 4
# 2. Prompted rewriter baselines (untrained 3B and 7B), replace and append mode
uv run python scripts/rewrite/01_prompted_vlm.py --model Qwen/Qwen2.5-VL-3B-Instruct --subset $S
uv run python scripts/eval/eval_stage2.py --rewrites results/rewrites/Qwen2.5-VL-3B-Instruct \
    --rewrite-mode replace append --embedder $E8 --batch-size 4
# 3. Training set and GRPO (run 3, desktop LoRA; run 6, full weights on Sol)
uv run python scripts/train/01_build_stackexchange.py
uv run python scripts/grpo/01_caption_train_images.py
uv run python scripts/grpo/02_train.py --run-name 3b_len --set grpo.beta=0.008 grpo.max_steps=300
sbatch scripts/grpo/sol_train.sbatch --run-name 3b_full \
    --set reward.length_penalty=0 grpo.mask_truncated_completions=true          # run 6 as it trained on Oct 25, 2026
# 4. Score a trained policy on MRMR, report, tables and paired bootstrap CIs
scripts/grpo/03_eval_policy.sh 3b_len
uv run python scripts/grpo/04_report_run.py 3b_len --examples 4
uv run python scripts/eval/write_status.py
uv run python scripts/eval/compare_runs.py --base results/rewrites/Qwen2.5-VL-3B-Instruct --treat 3b_len --mode replace
```

Every later run is a `--set` variant of `configs/grpo.yaml`, `configs/grpo_sol.yaml` or a `configs/grpo_sol_7b*.yaml`
file; the command of each one is in the Queue table of [`docs/grpo_runs.md`](docs/grpo_runs.md), and the 7B runs use
`scripts/grpo/sol_7b.sh` ([`docs/sol.md`](docs/sol.md)). Expect seed-to-seed variance: run 3's recipe scored 67.1 on
knowledge, and 62.4 and 63.5 when replayed (runs 16 and 17); run 6 scored 67.7 and its second seed 67.5 (run 11). The
noise floor we use is 1 point on knowledge, theorem and negation and 4 on design and traffic.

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
scripts/vgpo_trl/ 02_train, 03_eval_policy, Sol train/eval sbatch wrappers
configs/         index.yaml (pipeline, prompts, paths); GRPO configs plus TRL VGPO configs for desktop and Sol
scripts/eval/    eval_stage2 (original or rewritten queries), crosscheck_mteb, write_status
docs/            full results, run notes, Sol, training-set history
```

Import rule: `index`, `train` and `rewrite` may import from `common`; `train` and `rewrite` never import
from each other (`tests/test_layering.py` enforces this).

## Setup

Requires an NVIDIA GPU (developed on an RTX 5090, 32 GB) and [uv](https://docs.astral.sh/uv/).

```bash
uv sync                 # index + eval dependencies (vLLM, transformers, faiss, bm25s, ...)
uv sync --extra train   # add trl / peft / deepspeed for GRPO
uv run pytest
```

Versions that worked on the 5090 (Blackwell, sm_120): vllm 0.30.0, torch 2.13.0+cu130, transformers 5.17.0,
sentence-transformers 6.1.0. Two things to know:

- vLLM's FlashInfer *sampler* is JIT-compiled and needs an nvcc at least as new as torch's CUDA; with the
  system nvcc 12.8 it fails with "FlashInfer requires GPUs with sm75 or higher". The captioner sets
  `VLLM_USE_FLASHINFER_SAMPLER=0` (vLLM's torch sampler), which is all we need. Attention uses FlashAttention.
- `captioning.gpu_memory_utilization` is 0.6 in the config so vLLM starts even when another process holds a
  few GB of the GPU.

Launch every long job with `scripts/launch.sh <name> <command>`: it runs the job in its own systemd scope with a
RAM cap, so a job that runs out of memory dies alone. `systemctl --user list-units 'mmrqr-*'` shows what runs.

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
per the professor's guidance. The 8B embedder was run once (Sep 30, 2026) to reproduce the paper's
reference row and is the main retriever for scoring GRPO policies; it is not the GRPO reward embedder.
Query-side instructions are the paper's Table 6; documents get none.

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
| knowledge | 26,223 |    555 | 1,014 |        21,485 |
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
| Qwen3-Embedding-8B | 63.6 / 91.8 | 48.2 / 83.4 | 11.1 / 53.5 | 71.7 / 100.0 | 57.0 / 93.6 |
| paper: Qwen3-Embedding-8B | ~68.0 | ~47.3 | ~12.0 | ~67.8 | ~54.2 |
<!-- results:end -->

Our knowledge number is below the paper's 8B row because the official evaluator captions only the 993 gold-pool
documents and leaves the 25,230 distractors uncaptioned; captioning everything is harder and is the fair setup for
MM-RQR. Re-running knowledge the official way reproduces the paper (69.3 vs 70.4 macro mean). Details in
[`docs/results.md`](docs/results.md).

## Results: query rewriting (prompted VLMs, GRPO and VGPO)

The paper's test-time-scaling baseline: a VLM is prompted with the query images + text to write a reasoning trace
(BRIGHT's three steps: identify the problem, reason about the relevant documents, draft an answer; see `rewrite:` in
`configs/index.yaml`), which replaces the original query as the search query, the paper's setting. The GRPO row is
the merged policy of the best training run so far, scored with the same pipeline. (The append mode, the trace added
to the original query instead of replacing it, is scored for every trained policy since Nov 7, 2026 and shown as
`(append)` rows in [`docs/results.md`](docs/results.md); the headline stays replace, see "Next".) The VGPO rows are runs 18 and 19 (`vgpo_trl_sol_full`, Haamid, and `vgpo_trl_sol_seed1`, its second
seed): run 7's full-weight recipe with VGPO's visual-focus advantage weighting, see [`docs/vgpo.md`](docs/vgpo.md).

```bash
uv run python scripts/rewrite/01_prompted_vlm.py --model Qwen/Qwen2-VL-2B-Instruct --subset knowledge theorem negation design traffic
uv run python scripts/eval/eval_stage2.py --rewrites results/rewrites/Qwen2-VL-2B-Instruct \
    --rewrite-mode replace --embedder Qwen/Qwen3-Embedding-4B --batch-size 8
uv run python scripts/rewrite/01_prompted_vlm.py --model Qwen/Qwen2.5-VL-3B-Instruct --prompt-variant no_answer \
    --out-name Qwen2.5-VL-3B-Instruct.no_answer --subset knowledge theorem negation design traffic   # a named prompt variant
    # (configs/index.yaml rewrite.prompt_variants): the untrained bar for a run trained with prompt.variant
scripts/launch.sh driver_rewrite scripts/rewrite/run_prompted_vlm.sh          # all three rewriters, both modes
```

<!-- rewrite-headline:start -->
nDCG@10 / Recall@100 (x100). Same index as above (captions from Qwen2-VL-2B-Instruct); the stage-1 rewrite *replaces* the original query (the paper's setting). Rewriter prompt: BRIGHT's three steps (identify the problem, reason about the relevant documents, draft an answer), greedy, max 1,024 new tokens.

| Qwen3-Embedding-4B, query = | knowledge | theorem | negation | design | traffic |
|---|---:|---:|---:|---:|---:|
| original query (no rewrite) | 64.8 / 91.3 | 43.5 / 77.5 | 7.4 / 50.0 | 61.9 / 100.0 | 46.6 / 93.6 |
| Qwen2.5-VL-3B (replace) | 64.1 / 88.6 | 44.7 / 80.3 | 3.1 / 32.0 | 21.9 / 93.2 | 46.5 / 86.7 |
| Qwen2.5-VL-7B (replace) | 69.2 / 92.5 | 46.0 / 80.9 | 6.3 / 52.5 | 58.8 / 100.0 | 52.0 / 92.4 |
| GRPO 3b_len (replace) | 67.4 / 92.0 | 43.6 / 80.0 | 7.2 / 49.0 | 52.8 / 96.6 | 47.0 / 84.3 |
| GRPO 3b_full (replace) | 67.4 / 92.1 | 44.7 / 81.2 | 5.1 / 41.5 | 42.7 / 94.3 | 44.4 / 89.6 |
| GRPO 3b_full_len (replace) | 65.2 / 90.5 | 43.3 / 77.6 | 5.2 / 40.0 | 42.1 / 89.8 | 46.0 / 86.5 |
| GRPO 3b_full_len_lr5e-6 (replace) | 61.5 / 88.7 | 43.4 / 77.3 | 6.4 / 51.5 | 62.2 / 100.0 | 42.4 / 86.6 |
| GRPO 3b_full_len200 (replace) | 65.1 / 89.4 | 43.7 / 79.9 | 5.6 / 40.5 | 48.4 / 95.5 | 43.3 / 84.4 |
| GRPO 3b_full_retr (replace) | 63.1 / 90.7 | 43.7 / 78.5 | 4.5 / 38.5 | 28.1 / 72.7 | 46.8 / 87.2 |
| VGPO TRL vgpo_trl_sol_full (replace) | 56.9 / 85.0 | 41.9 / 77.5 | 4.9 / 34.5 | 23.1 / 60.2 | 47.3 / 90.0 |
| VGPO TRL vgpo_trl_sol_seed1 (replace) | 58.8 / 87.1 | 42.6 / 76.8 | 6.2 / 46.0 | 24.9 / 76.1 | 45.5 / 85.6 |

| BM25 (captions), query = | knowledge | theorem | negation | design | traffic |
|---|---:|---:|---:|---:|---:|
| original query (no rewrite) | 35.4 / 70.8 | 20.7 / 49.5 | 8.8 / 48.5 | 18.7 / 80.7 | 15.3 / 61.6 |
| Qwen2.5-VL-3B (replace) | 52.6 / 79.7 | 30.2 / 63.3 | 2.7 / 24.0 | 14.6 / 56.8 | 37.4 / 79.2 |
| Qwen2.5-VL-7B (replace) | 61.4 / 87.8 | 31.3 / 65.0 | 6.9 / 44.0 | 41.0 / 92.0 | 33.2 / 78.9 |
| GRPO 3b_len (replace) | 54.8 / 82.6 | 29.6 / 62.8 | 8.8 / 43.5 | 24.8 / 85.2 | 37.1 / 76.8 |
| GRPO 3b_full (replace) | 58.6 / 84.9 | 28.9 / 63.6 | 5.8 / 31.5 | 26.6 / 83.0 | 31.4 / 74.5 |
| GRPO 3b_full_len (replace) | 52.1 / 79.6 | 31.0 / 61.7 | 5.4 / 32.5 | 25.2 / 69.3 | 33.7 / 75.7 |
| GRPO 3b_full_len_lr5e-6 (replace) | 45.9 / 74.0 | 25.2 / 55.0 | 6.4 / 43.0 | 47.7 / 97.7 | 34.7 / 79.3 |
| GRPO 3b_full_len200 (replace) | 53.0 / 81.0 | 32.7 / 64.1 | 4.9 / 31.0 | 46.4 / 87.5 | 34.2 / 75.4 |
| GRPO 3b_full_retr (replace) | 51.5 / 79.1 | 31.8 / 64.8 | 5.5 / 31.0 | 19.5 / 50.0 | 38.6 / 79.0 |
| VGPO TRL vgpo_trl_sol_full (replace) | 40.8 / 66.6 | 26.4 / 56.6 | 5.6 / 28.0 | 18.2 / 33.0 | 35.1 / 73.0 |
| VGPO TRL vgpo_trl_sol_seed1 (replace) | 42.4 / 69.0 | 26.2 / 55.0 | 7.4 / 36.5 | 20.7 / 54.5 | 31.5 / 76.1 |

| Qwen3-Embedding-8B, query = | knowledge | theorem | negation | design | traffic |
|---|---:|---:|---:|---:|---:|
| original query (no rewrite) | 63.6 / 91.8 | 48.2 / 83.4 | 11.1 / 53.5 | 71.7 / 100.0 | 57.0 / 93.6 |
| Qwen2.5-VL-3B (replace) | 64.4 / 90.5 | 49.8 / 84.4 | 5.3 / 37.0 | 15.2 / 90.9 | 50.1 / 86.0 |
| Qwen2.5-VL-7B (replace) | 69.6 / 94.4 | 51.4 / 85.3 | 9.4 / 49.0 | 55.2 / 100.0 | 54.4 / 92.0 |
| GRPO 3b_len (replace) | 67.1 / 93.2 | 49.4 / 84.7 | 9.8 / 50.5 | 57.3 / 96.6 | 53.3 / 88.1 |
| GRPO 3b_full (replace) | 67.7 / 92.7 | 48.5 / 85.1 | 7.0 / 44.0 | 41.5 / 93.2 | 48.7 / 89.4 |
| GRPO 3b_full_len (replace) | 65.2 / 92.0 | 47.6 / 82.6 | 9.6 / 43.0 | 44.6 / 93.2 | 48.7 / 87.7 |
| GRPO 3b_full_len_lr5e-6 (replace) | 62.2 / 89.9 | 47.7 / 83.9 | 8.9 / 51.5 | 63.4 / 100.0 | 50.0 / 88.1 |
| GRPO 3b_full_len200 (replace) | 64.7 / 90.8 | 48.6 / 83.9 | 8.1 / 44.0 | 52.0 / 92.0 | 45.9 / 84.8 |
| GRPO 3b_full_retr (replace) | 62.8 / 91.0 | 47.6 / 82.5 | 8.0 / 43.0 | 31.7 / 75.0 | 51.4 / 90.5 |
| VGPO TRL vgpo_trl_sol_full (replace) | 58.4 / 87.0 | 46.4 / 82.5 | 7.0 / 35.5 | 25.0 / 73.9 | 52.8 / 89.3 |
| VGPO TRL vgpo_trl_sol_seed1 (replace) | 60.3 / 88.6 | 47.0 / 83.7 | 9.2 / 49.5 | 26.5 / 71.6 | 49.6 / 85.2 |
<!-- rewrite-headline:end -->

**Takeaways.** A weak rewriter hurts a strong retriever in replace mode (the 2B loses on every subset with 4B), the
paper's finding; the untrained 7B beats the original query on knowledge, theorem and traffic. Design collapses under
every untrained rewriter because the rewrites drop the query's exact dimensions, and negation needs a contradicting
caption, not a reasoning trace. The trained 3B (`3b_len`, 300 GRPO steps with a length penalty) is the first
rewriter that keeps design (57.3 under 8B against 15.2 untrained) and beats the untrained 3B on knowledge under every
retriever. Runs 18 and 19 (VGPO on run 7's recipe, two seeds) are below run 7 under the 8B on knowledge (58.4 and
60.3 against 65.2) and design (25.0 and 26.5 against 44.6) by several noise floors, and run 18's traffic gain did not
repeat (49.6 against 48.7): the advantage shaping hurts this recipe.
Noise floor: about 1 point on knowledge, theorem and negation, 4 on design and traffic. The 2B rows, the
other GRPO runs, the paper's reference rows and the dated commentary are in [`docs/results.md`](docs/results.md);
helped and hurt examples are in `results/rewrites/examples.md`.

### Cross-check with the official evaluator

`scripts/eval/crosscheck_mteb.py` feeds our run file and qrels through the official MRMR fork of MTEB
(`github.com/rebeccaz4/MRMR`, `RetrievalEvaluator.evaluate`) and compares. On all subsets nDCG@10 and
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

A question is kept when it has an accepted answer (`pm_score >= 1`), 1 to 4 images that all download, 50 to 4,000
characters of text and an answer of 50 to 6,000 characters. Records have the MRMR layout (`text` with `<image N>`
placeholders + `images[...]`), so the captioner and `text_assembly` work on them unchanged. Every non-meta site except
Stack Overflow; MM-BRIGHT's 1,541 query posts are excluded by (site, post id), and MRMR's queries come from MMMU-Pro,
so neither benchmark leaks in. 5% dev by a hash of the record id (`train.jsonl` / `dev.jsonl`). Images are fetched
from `i.sstatic.net` at a paced rate with 429 backoff (the host is behind Cloudflare), stored by content hash under
`data/stackexchange/images/`.

**Full build (finished Oct 11, 2026):** 171 sites, **70,548 train / 3,726 dev** questions, 103,472 unique images
(13 GB), 23 sites at the 1,500-per-site cap. The filter details, the download mechanics and the build history are in
[`docs/training_set.md`](docs/training_set.md).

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
scripts/grpo/03_eval_policy.sh 3b_first                          # rewrite MRMR with the policy, score 8B (replace + append) and 4B
uv run python scripts/grpo/04_report_run.py 3b_first --examples 4   # results/grpo/3b_first/report.md + curves.png
uv run python scripts/grpo/02_train.py --run-name 3b_append --set reward.score=append   # a variant run
uv run python scripts/grpo/02_train.py --run-name 3b_noans --set prompt.variant=no_answer   # a named prompt variant (index.yaml
    # rewrite.prompt_variants); 03_eval_policy.sh reads it from the run's resolved config and scores with the same prompt
```

**Report.** `04_report_run.py` writes `results/grpo/<run>/report.md` (committed, like `results/rewrites/examples.md`)
from the run's own logs: the headline numbers, curves of reward (train and dev), base vs rewrite cosine, KL,
completion length and clipped ratio, the per-step table, and the best and worst logged rollout of the first and last
step. With `--examples N` it also rewrites N dev questions with the untrained model and the merged policy (greedy, in
subprocesses, since vLLM does not free the GPU in-process) and scores both with the training reward, so the same
question is shown before and after. It only needs the latest checkpoint, so it also works on a run in progress.

Two settings TRL 1.14 needs that are easy to miss: `model_init_kwargs: {dtype: bfloat16}` (a model given by name is
otherwise loaded in float32, which does not fit next to the vLLM engine on 32 GB), and the engine must process images
with the same `max_pixels` as the trainer's processor or the two disagree on the number of vision tokens; `GRPOConfig`
has no field for that, so `run.py` wraps the engine constructor (`patch_vllm_engine`).

**What to watch** in the log (TRL prints a metrics line every step; the history is also in
`runs/grpo/<run>/checkpoints/checkpoint-<step>/trainer_state.json`):

- `reward` (mean over the group) should drift up and `reward_std` should stay well above 0. If
  every rewrite in a group gets the same reward there is no gradient.
- `rewards/embedding_gain/mean` is the raw cosine gain, typically a few hundredths. `reward/base_cos` is the
  caption's score the policy has to beat; `reward/empty_frac` should be 0.
- `completions/mean_length` should not race to the 500-token cap (`completions/clipped_ratio` near 1 means the
  cap is binding) and should not collapse toward 0; the fourth run showed that a collapse to content-free
  restatements raises the dev reward while MRMR falls.
- `kl` should stay small (well below 1). A fast-growing KL with a jumping reward means the policy found a
  shortcut; look at the printed sample completions.
- The dev eval every 50 steps reports the same reward on 256 held-out questions. It is not enough to pick the
  checkpoint: score every 100th checkpoint on MRMR as well (`save_total_limit` high enough to keep them).

A 3B step (2 questions, 32 rollouts) takes on the order of a minute on the 5090, so a 300-step run is 3 to 4 hours.
If it runs out of memory: lower `vllm_gpu_memory_utilization` to 0.3, set `per_device_train_batch_size: 2` with
`gradient_accumulation_steps: 16` and `steps_per_generation: 16`, or `data.max_images: 2`. `use_vllm: false` falls
back to Hugging Face generation, several times slower but without the duplicate copy of the weights.

**Evaluation** is the prompted-baseline pipeline with the policy as the rewriter: `03_eval_policy.sh` writes
rewrites to `results/grpo/<run>/rewrites/merged/<subset>.jsonl` and metrics under `eval-replace/` (8B, the main
row, and 4B) and `eval-append/` (8B and BM25; the original query + captions, then the rewrite) there. Compare to the
untrained 3B rows in both modes (`results/rewrites/Qwen2.5-VL-3B-Instruct/eval-*/`); on knowledge the bar is its
append score, 68.5 under the 8B, which no trained run has beaten outside the paired CI yet
([`docs/evqa_analysis.md`](docs/evqa_analysis.md) section 9). A gain smaller than the noise floor is not a result.

### Runs so far

The branch names in this table and in `docs/` (`7b-hector`, `7b-siddharth`, `7b-run`, `mixed-data`, `training-data`)
record where each run was developed. Those branches were merged into main and deleted on Dec 8, 2026: every config,
script and result they held is on main.

| run | change | dev reward | knowledge | design |
|--------------|----------------------------------------|-----------:|----------:|-------:|
| untrained 3B | the prompted baseline | | 64.4 | 15.2 |
| 1 `3b_first` | RQR's learning rate 1e-6, LoRA | -0.062 | 63.4 | 19.7 |
| 2 `3b_lr2e-5` | learning rate 2e-5 | -0.045 | 66.6 | 28.6 |
| 3 `3b_len` | plus a length penalty, 300 steps | -0.022 | **67.1** | **57.3** |
| 4 `3b_len600` | run 3 for 600 steps, KL weight 0.02 | **-0.010** | 63.7 | 37.3 |
| 6 `3b_full` (Sol) | RQR's recipe on all the weights: lr 1e-6, fp32, Adafactor, no length shaping | -0.044 | **67.7** | 41.5 |
| 7 `3b_full_len` (Sol) | run 6 plus run 3's length shaping | -0.020 | 65.2 | 44.6 |
| 8 `3b_full_len_lr5e-6` (Sol) | run 7 at five times the rate | -0.000 | 62.2 | 63.4 |
| 9 `3b_full_len200` (Sol) | run 6 plus the shaping from 200 free tokens | -0.028 | 64.7 | 52.0 |
| 11 `3b_full_seed1` (Sol) | run 6 with seed 1 | -0.048 | 67.5 | 32.0 |
| 13 `3b_full_retr` (Sol) | run 6 plus the retrieval (rank) reward and run 9's shaping | -0.065 | 62.8 | 31.7 |
| 15 `3b_full_r8b` (Sol, scored on the 5090) | run 6 plus the 8B retriever as the reward embedder | -0.041 (8B scale) | 65.4 | 20.4 |
| 16 `3b_len_sol` (Sol, scored on the 5090) | run 3's recipe unchanged on an A100: the reproduction | **-0.008** | 62.4 | 31.3 |
| 17 `3b_len_seed1` | run 3's recipe on run 3's card, seed 1 instead of 0 | -0.008 | 63.5 | 37.9 |
| 18 `vgpo_trl_sol_full` (Sol, Haamid) | run 7's recipe with VGPO's visual-focus advantage weighting | -0.027 | 58.4 | 25.0 |
| 19 `vgpo_trl_sol_seed1` (Sol) | run 18 with seed 1, nothing else changed | -0.018 | 60.3 | 26.5 |
| 20 `3b_full_evqa` (Sol) | run 6 on the E-VQA training set (gold Wikipedia section as the target) | +0.021 (E-VQA dev) | 60.0 | 53.5 |
| 21 `3b_full_evqa_seed1` (Sol) | run 20 with seed 1 | +0.017 (E-VQA dev) | 62.6 | 38.4 |
| 22 `3b_full_evqa_append` (Sol, scored on the 5090) | run 20 with the append-scored reward (`reward.score=append`) | +0.019 (E-VQA dev, append scale) | 62.8 | 42.0 |
| 23 `3b_full_evqa_append_seed1` (Sol, scored on the 5090) | run 22 with seed 1 | +0.009 (E-VQA dev, append scale) | 57.3 | 45.2 |
| 24 `3b_full_evqa_append_b04` (Sol, scored on the 5090) | run 22 with the KL weight at 0.04 (`grpo.beta`, 5× run 6's 0.008) | -0.003 (E-VQA dev, append scale) | 63.3 | 16.5 |
| 25 `3b_full_evqa_append_b04_seed1` (Sol, scored on the 5090) | run 24 with seed 1 | +0.002 (E-VQA dev, append scale) | 64.7 | 34.4 |
| 26 `3b_full_evqa_noans_b04` (Sol, scored on the 5090) | run 24 with the prompt without "(3) Draft an answer." (`prompt.variant=no_answer`), in training and evaluation | -0.009 (E-VQA dev, append scale) | 59.1 | 17.9 |
| 27 `3b_full_evqa_noans_b04_seed1` (Sol, scored on the 5090) | run 26 with seed 1 | +0.002 (E-VQA dev, append scale) | 55.6 | 23.3 |
| 28 `3b_full_evqa_titlesec_b04` (Sol, scored on the 5090) | run 24 with the reward's target changed to the Wikipedia title followed by the gold section (`data.target=title_section`) | +0.007 (E-VQA dev, append scale) | 63.7 | 26.6 |
| 29 `3b_full_evqa_titlesec_b04_seed1` (Sol, scored on the 5090) | run 28 with seed 1 | +0.005 (E-VQA dev, append scale) | 65.2 | 29.5 |
| 30 `3b_full_evqa_titlesec_b04_s600` (Sol, scored on the 5090) | run 28 continued from its step-300 checkpoint to 600 steps, nothing else changed | +0.016 (E-VQA dev, append scale) | 63.2 | 34.0 |
| 31 `3b_full_evqa_titlesec_b04_s600_seed1` (Sol, scored on the 5090) | run 29 continued the same way (seed 1) | +0.018 (E-VQA dev, append scale) | 62.6 | 34.9 |
| 32 `3b_full_evqa_floor_b04` (Sol, scored on the 5090) | run 28's recipe with a floor on rollout length in the reward (0.03 charged to rollouts under 60 tokens, linearly) | -0.010 (E-VQA dev, append scale, penalty included) | 61.9 | 16.4 |
| 33 `3b_full_evqa_floor_b04_seed1` (Sol, scored on the 5090) | run 32 with seed 1 | -0.007 (E-VQA dev, append scale, penalty included) | 64.5 | 17.8 |
| 34 `3b_full_mix_titlesec_b04` (Sol, scored on the 5090, branch `mixed-data`) | runs 28 and 29's recipe on StackExchange and E-VQA mixed half and half (7,000 questions of each, each set with its own reward target) | -0.003 (128 + 128 dev questions of the two sets, append scale) | 63.4 | 30.3 |
| 35 `3b_full_mix_titlesec_b04_seed1` (Sol, scored on the 5090, branch `mixed-data`) | run 34 with seed 1 | -0.004 (128 + 128 dev questions of the two sets, append scale) | 64.6 | 28.2 |
| untrained 7B (scored under the 8B on Nov 23, 2026) | the prompted baseline with Qwen2.5-VL-7B | | 69.6 | 55.2 |
| 14 `7b_full_mix_titlesec_b04` (Sol, two A100s, scored on the 5090, branch `7b-hector`) | runs 34 and 35's recipe and data with the 7B as the policy, every weight trained; inside the CI of the untrained 7B on every subset | -0.015 (128 + 128 dev questions of the two sets, append scale) | 68.5 | 56.1 |
| 36 `7b_full_mix_titlesec_b04_seed1` (Sol, two A100s, scored on the 5090, branch `7b-hector`) | run 14 with seed 1 | -0.014 (128 + 128 dev questions of the two sets, append scale) | 70.4 | 55.9 |
| 37 `7b_full_lr3e-6_s600` (Sol, two A100s, scored on the 5090, branch `7b-hector`) | the 7B, every weight, with four changes in one run: learning rate 3e-6, capped rollouts unmasked, run 6's data and reward (StackExchange, rewrite-scored, KL 0.008), 600 steps; KL reached 0.1, knowledge inside the CI of the untrained 7B, theorem +1.7 in append mode | -0.036 (256 StackExchange dev questions, rewrite scale) | 70.3 | 55.7 |
| 38 `7b_full_lr3e-6_s600_seed1` (Sol, two A100s, scored on the 5090, branch `7b-hector`) | run 37 with seed 1; traffic below the untrained 7B outside the CI in both modes | -0.042 (256 StackExchange dev questions, rewrite scale) | 68.9 | 49.4 |
| 41 `7b_full_se_len300` (Sol, two A100s, scored on the 5090, branch `7b-hector`) | runs 37 and 38's recipe for 300 steps with a length penalty of up to 0.05 on the tokens past 300; the MRMR rewrites got shorter (knowledge median 289 tokens against the untrained 7B's 352), knowledge below the untrained 7B outside the CI in append mode (69.4 against 70.9), theorem +1.6 in append mode | -0.082 (256 StackExchange dev questions, rewrite scale, penalty included) | 68.4 | 48.2 |
| 42 `7b_full_se_len300_seed1` (Sol, two A100s, scored on the 5090, branch `7b-hector`) | run 41 with seed 1; knowledge inside the CI of the untrained 7B in both modes, theorem +2.4 in append mode | -0.070 (256 StackExchange dev questions, rewrite scale, penalty included) | 70.4 | 53.4 |
| 39 `7b_full_se_cap1024` (Sol, two A100s, Siddharth, scored on the 5090, branch `7b-siddharth`) | runs 37 and 38's recipe for 300 steps with the rollout cap raised from 500 to 1,024 tokens (6% to 14% of the rollouts cut instead of 64% to 82%); knowledge inside the CI of the untrained 7B in both modes, design +6.9 in append mode outside the CI under the 8B (not under the 4B), the theorem gain of runs 37, 38, 41 and 42 gone | -0.040 (256 StackExchange dev questions, rewrite scale) | 70.2 | 58.8 |
| 40 `7b_full_se_cap1024_seed1` (Sol, two A100s, Siddharth, scored on the 5090, branch `7b-siddharth`) | run 39 with seed 1; knowledge inside the CI of the untrained 7B in both modes, design +8.5 replace / +8.3 append outside the CI under the 8B (not under the 4B) | -0.046 (256 StackExchange dev questions, rewrite scale) | 68.8 | 63.7 |
| no rewrite | original query plus captions | | 63.4 | 71.3 |

Dev reward is the embedding gain at the last evaluation; knowledge and design are MRMR nDCG@10 (x100) under the 8B
retriever, replace mode. The lesson of runs 3 and 4: past a point the dev reward and MRMR disagree, because the
embedding reward pays for a paraphrase of the question while retrieval wants the terms a drafted answer brings. Each
run is read in [`docs/grpo_runs.md`](docs/grpo_runs.md); every run's MRMR rows are in
[`docs/results.md`](docs/results.md); curves and before/after rewrites in `results/grpo/<run>/report.md`.

## Running on ASU Sol (one 80 GB card)

Sol trains all the weights of the 3B (no LoRA, fp32 master weights, `configs/grpo_sol.yaml`) and scores the result
on MRMR there. One shared data copy in Hector's scratch, downloaded on Sol except the training set, which the laptop
streams from the desktop. Sol has trained and scored runs since Oct 24, 2026 (GRPO runs 6 to 9, 13, 15 and 16 in the
table above, and the two TRL VGPO runs 18 and 19); its no-rewrite row agrees with the desktop's within noise. The first
session, step by step, the cluster facts, the failure log and the memory budget are in [`docs/sol.md`](docs/sol.md);
the five-person workflow in[`docs/team.md`](docs/team.md); the run queue in [`docs/grpo_runs.md`](docs/grpo_runs.md).

```bash
scripts/grpo/sol_fetch.sh                        # on Sol: weights (and MRMR) from Hugging Face, once
scripts/grpo/sol_pack.sh <user>@<desktop>:/repo <asurite>@sol.asu.edu /scratch/<asurite>/CSE576-project   # on the laptop: the training set, once
sbatch scripts/grpo/sol_train.sbatch                                   # run 3b_full; variants: --run-name <n> --set key=value
sbatch scripts/grpo/sol_index.sbatch                                   # MRMR captions and 8B/4B indexes, once
sbatch scripts/grpo/sol_eval.sbatch 3b_full                            # MRMR eval + report into results/grpo/3b_full/
```

## Next

- VGPO ([`docs/vgpo.md`](docs/vgpo.md)): two seeds (runs 18 and 19) are 5 to 7 under run 7 on knowledge and 18 to
  20 under it on design, so the advantage shaping is not the next lever on this recipe. The VERL path was removed
  (Nov 3, 2026); the TRL implementation is the one that ran.

- Run 5: the third run's config (300 steps, beta 0.008) with `reward.score: append`, a reward setting (the reward
  embeds original query + rewrite, so a paraphrase of the query earns nothing); evaluation stays replace. Keep `save_total_limit` high enough to
  score every 100th checkpoint on MRMR, since the dev reward alone picks the wrong one.
- A retrieval reward: recall of the accepted answer among the site's answers under the 0.6B embedder, so that
  dropping content terms costs reward on the training data the way it does on MRMR.
- Larger: the 7B policy once a reward variant tracks MRMR. Sol (above) for the full fine-tune.
- Append mode (the rewrite added to the original query instead of replacing it) is scored for every trained policy
  since Nov 7, 2026 (`03_eval_policy.sh`, 8B and BM25; `(append)` rows in `docs/results.md`), after the E-VQA runs
  showed that keeping the question recovers most of a replace-mode loss and that no trained run beats the untrained
  3B in append mode (68.5 knowledge). The headline tables stay replace, the paper's setting; a training run is called
  better only if it wins in both. Pre-Nov 7 append numbers: `docs/append_mode.md`.

## License and notices

The course notice and copyright holders are at the top of this file. The code, configs, docs and our own results in this repository are released under the [MIT License](LICENSE).
The license covers only our work. It does not cover the third-party models, datasets and libraries below, which keep
their own licenses. None of their weights or data files are stored here: the scripts download them from their
sources, except for the short excerpts noted below.

| third party | how we use it | license |
|---|---|---|
| [MRMR](https://huggingface.co/MRMRbenchmark) (Zhang et al., ICLR 2026) | evaluation benchmark; example queries and one image (`proposal/latex/figures/negation_333745.jpg`) appear in our results and proposal | MIT |
| [StackExchange preferences](https://huggingface.co/datasets/HuggingFaceH4/stack-exchange-preferences) (StackExchange data dump) | GRPO training questions and accepted answers; short excerpts appear in `results/**/examples.jsonl` | CC BY-SA 4.0 (attribution to the original StackExchange authors) |
| [M2KR / Encyclopedic-VQA](https://huggingface.co/datasets/BByrneLab/multi_task_multi_modal_knowledge_retrieval_benchmark_M2KR) (Lin et al., 2024) | second training set (E-VQA) | MIT (M2KR); images from [BByrneLab/M2KR_Images](https://huggingface.co/datasets/BByrneLab/M2KR_Images) under their sources' terms |
| [Qwen2.5-VL-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct) | stage-1 rewriter policy | [Qwen Research License](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct/blob/main/LICENSE) (non-commercial research use); policies fine-tuned from it are under the same terms |
| [Qwen2.5-VL-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct), [Qwen2-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen2-VL-2B-Instruct) | larger policy; image captioner | Apache-2.0 |
| [Qwen3-Embedding 0.6B / 4B / 8B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) | reward embedder and stage-2 retrievers | Apache-2.0 |
| Libraries in `pyproject.toml` (vLLM, Transformers, TRL, PEFT, DeepSpeed, sentence-transformers, FAISS, bm25s, pytrec_eval, ...) | installed as dependencies, not vendored | each package's own license |

