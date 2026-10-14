# Status (updated 2026-10-14 03:21 MST)

## Running
- nothing

## Finished
- small subsets (theorem, negation, design, traffic): download, captions, 0.6B + 4B embeddings, FAISS + BM25, eval, official cross-check (09-29 22:36)
- knowledge: download (26,223 docs, ~31 GB, shard-checkpointed) (09-29 23:48)
- knowledge: caption doc + query images (Qwen2-VL-2B via vLLM) (09-30 00:02)
- knowledge: embed with Qwen3-Embedding-0.6B (09-30 00:06)
- knowledge: FAISS + BM25 index (0.6B) (09-30 00:06)
- knowledge: eval 0.6B dense + BM25 (09-30 00:06)
- knowledge: official cross-check (0.6B dense) (09-30 00:06)
- knowledge: official cross-check (BM25) (09-30 00:06)
- knowledge: embed with Qwen3-Embedding-4B (09-30 00:20)
- knowledge: FAISS index (4B) (09-30 00:20)
- knowledge: eval 4B dense (09-30 00:20)
- knowledge: official cross-check (4B dense) (09-30 00:20)
- negation: embed with Qwen3-Embedding-8B (09-30 20:23)
- negation: FAISS index (8B) (09-30 20:23)
- negation: eval 8B dense (09-30 20:23)
- negation: official cross-check (8B dense) (09-30 20:23)
- design: embed with Qwen3-Embedding-8B (09-30 20:23)
- design: FAISS index (8B) (09-30 20:23)
- design: eval 8B dense (09-30 20:23)
- design: official cross-check (8B dense) (09-30 20:23)
- traffic: embed with Qwen3-Embedding-8B (09-30 20:24)
- traffic: FAISS index (8B) (09-30 20:24)
- traffic: eval 8B dense (09-30 20:24)
- traffic: official cross-check (8B dense) (09-30 20:24)
- theorem: embed with Qwen3-Embedding-8B (09-30 20:32)
- theorem: FAISS index (8B) (09-30 20:32)
- theorem: eval 8B dense (09-30 20:32)
- theorem: official cross-check (8B dense) (09-30 20:32)
- knowledge: embed with Qwen3-Embedding-8B (09-30 20:53)
- knowledge: FAISS index (8B) (09-30 20:53)
- knowledge: eval 8B dense (09-30 20:53)
- knowledge: official cross-check (8B dense) (09-30 20:53)
- rewrite: Qwen2-VL-2B-Instruct: prompted rewrites, 5 subsets (10-01 09:40)
- rewrite: Qwen2-VL-2B-Instruct: eval 4B dense + BM25 (replace, append) (10-01 09:41)
- rewrite: Qwen2.5-VL-3B-Instruct: prompted rewrites, 5 subsets (10-01 09:48)
- rewrite: Qwen2.5-VL-3B-Instruct: eval 4B dense + BM25 (replace, append) (10-01 09:50)
- rewrite: Qwen2.5-VL-7B-Instruct: prompted rewrites, 5 subsets (10-01 10:01)
- rewrite: Qwen2.5-VL-7B-Instruct: eval 4B dense + BM25 (replace, append) (10-01 10:03)
- ablation v0: Qwen2-VL-2B-Instruct: eval BM25 + 0.6B (replace, append) (10-02 18:24)
- ablation v0: Qwen2-VL-2B-Instruct: eval 8B (replace, append) (10-02 18:27)
- ablation v0: Qwen2.5-VL-3B-Instruct: eval BM25 + 0.6B (replace, append) (10-02 18:27)
- ablation v0: Qwen2.5-VL-3B-Instruct: eval 8B (replace, append) (10-02 18:30)
- ablation v0: Qwen2.5-VL-7B-Instruct: eval BM25 + 0.6B (replace, append) (10-02 18:31)
- ablation v0: Qwen2.5-VL-7B-Instruct: eval 8B (replace, append) (10-02 18:34)
- ablation v1_keep_specifics: Qwen2-VL-2B-Instruct: prompted rewrites, 5 subsets (10-03 07:57)
- ablation v1_keep_specifics: Qwen2-VL-2B-Instruct: eval BM25 + 0.6B (replace, append) (10-03 07:58)
- ablation v1_keep_specifics: Qwen2-VL-2B-Instruct: eval 4B (replace, append) (10-03 07:59)
- ablation v1_keep_specifics: Qwen2-VL-2B-Instruct: eval 8B (replace, append) (10-03 08:01)
- ablation v1_keep_specifics: Qwen2.5-VL-3B-Instruct: prompted rewrites, 5 subsets (10-03 08:07)
- ablation v1_keep_specifics: Qwen2.5-VL-3B-Instruct: eval BM25 + 0.6B (replace, append) (10-03 08:07)
- ablation v1_keep_specifics: Qwen2.5-VL-3B-Instruct: eval 4B (replace, append) (10-03 08:09)
- ablation v1_keep_specifics: Qwen2.5-VL-3B-Instruct: eval 8B (replace, append) (10-03 08:11)
- ablation v1_keep_specifics: Qwen2.5-VL-7B-Instruct: prompted rewrites, 5 subsets (10-03 08:19)
- ablation v1_keep_specifics: Qwen2.5-VL-7B-Instruct: eval BM25 + 0.6B (replace, append) (10-03 08:20)
- ablation v1_keep_specifics: Qwen2.5-VL-7B-Instruct: eval 4B (replace, append) (10-03 08:22)
- ablation v1_keep_specifics: Qwen2.5-VL-7B-Instruct: eval 8B (replace, append) (10-03 08:24)
- ablation v2_no_guessing: Qwen2-VL-2B-Instruct: prompted rewrites, 5 subsets (10-03 08:29)
- ablation v2_no_guessing: Qwen2-VL-2B-Instruct: eval BM25 + 0.6B (replace, append) (10-03 08:29)
- ablation v2_no_guessing: Qwen2-VL-2B-Instruct: eval 4B (replace, append) (10-03 08:31)
- ablation v2_no_guessing: Qwen2-VL-2B-Instruct: eval 8B (replace, append) (10-03 08:33)
- ablation v2_no_guessing: Qwen2.5-VL-3B-Instruct: prompted rewrites, 5 subsets (10-03 08:39)
- ablation v2_no_guessing: Qwen2.5-VL-3B-Instruct: eval BM25 + 0.6B (replace, append) (10-03 08:40)
- ablation v2_no_guessing: Qwen2.5-VL-3B-Instruct: eval 4B (replace, append) (10-03 08:41)
- ablation v2_no_guessing: Qwen2.5-VL-3B-Instruct: eval 8B (replace, append) (10-03 08:44)
- ablation v2_no_guessing: Qwen2.5-VL-7B-Instruct: prompted rewrites, 5 subsets (10-03 08:52)
- ablation v2_no_guessing: Qwen2.5-VL-7B-Instruct: eval BM25 + 0.6B (replace, append) (10-03 08:53)
- ablation v2_no_guessing: Qwen2.5-VL-7B-Instruct: eval 4B (replace, append) (10-03 08:54)
- ablation v2_no_guessing: Qwen2.5-VL-7B-Instruct: eval 8B (replace, append) (10-03 08:57)
- ablation v3_keep_specifics_no_guessing: Qwen2-VL-2B-Instruct: prompted rewrites, 5 subsets (10-03 09:45)
- ablation v3_keep_specifics_no_guessing: Qwen2-VL-2B-Instruct: eval BM25 + 0.6B (replace, append) (10-03 09:46)
- ablation v3_keep_specifics_no_guessing: Qwen2-VL-2B-Instruct: eval 4B (replace, append) (10-03 09:48)
- ablation v3_keep_specifics_no_guessing: Qwen2-VL-2B-Instruct: eval 8B (replace, append) (10-03 09:50)
- ablation v3_keep_specifics_no_guessing: Qwen2.5-VL-3B-Instruct: prompted rewrites, 5 subsets (10-03 09:55)
- ablation v3_keep_specifics_no_guessing: Qwen2.5-VL-3B-Instruct: eval BM25 + 0.6B (replace, append) (10-03 09:55)
- ablation v3_keep_specifics_no_guessing: Qwen2.5-VL-3B-Instruct: eval 4B (replace, append) (10-03 09:57)
- ablation v3_keep_specifics_no_guessing: Qwen2.5-VL-3B-Instruct: eval 8B (replace, append) (10-03 09:59)
- ablation v3_keep_specifics_no_guessing: Qwen2.5-VL-7B-Instruct: prompted rewrites, 5 subsets (10-03 10:07)
- ablation v3_keep_specifics_no_guessing: Qwen2.5-VL-7B-Instruct: eval BM25 + 0.6B (replace, append) (10-03 10:08)
- ablation v3_keep_specifics_no_guessing: Qwen2.5-VL-7B-Instruct: eval 4B (replace, append) (10-03 10:10)
- ablation v3_keep_specifics_no_guessing: Qwen2.5-VL-7B-Instruct: eval 8B (replace, append) (10-03 10:12)
- ablation: RESULTS.md + PROMPTS.md (10-03 10:12)
- ablation: examples.md (7B, v0/v1/v2, 8B scores) (10-03 10:12)
- train: StackExchange training set, 171 sites (10-11 15:08) (10-11 18:45)
- grpo 3b_first: 300 steps, merged (10-12 02:26); dev eval flat at -0.06 (lr 1e-6 too small for LoRA) (10-12 02:26)
- grpo 3b_lr2e-5: 300 steps, merged (10-12 08:10); dev gain -0.051 -> -0.045 vs 3b_first flat -0.06 (10-12 08:12)
- MRMR eval + report of 3b_lr2e-5 (10-12 09:05) (10-12 09:06)
- grpo 3b_len: 300 steps, merged; dev gain -0.054 -> -0.019 (raw), 74-token rewrites (10-13 08:57)
- MRMR eval + report of 3b_len (10-13 09:05)
- grpo 3b_len600 (10-14 03:14)
- MRMR eval + report of 3b_len600 (10-14 03:21)

## Results so far (stage 2 only: original query + captions)

nDCG@10 / Recall@100 (x100), captions from Qwen2-VL-2B-Instruct, top-100 candidates. Paper reference: Qwen3-Embedding-8B row of MRMR Table 3 (nDCG@10; knowledge and theorem are means of their four categories; negation uses a different metric there).

| retriever | knowledge | theorem | negation | design | traffic |
|---|---:|---:|---:|---:|---:|
| BM25 (captions) | 35.4 / 70.8 | 20.7 / 49.5 | 8.8 / 48.5 | 18.7 / 80.7 | 15.3 / 61.6 |
| Qwen3-Embedding-0.6B | 54.7 / 85.8 | 39.5 / 74.4 | 7.7 / 55.0 | 57.7 / 100.0 | 44.0 / 84.4 |
| Qwen3-Embedding-4B | 64.8 / 91.3 | 43.5 / 77.5 | 7.4 / 50.0 | 61.9 / 100.0 | 46.6 / 93.6 |
| Qwen3-Embedding-8B | 63.4 / 91.8 | 48.2 / 83.7 | 11.1 / 53.5 | 71.3 / 100.0 | 56.9 / 93.6 |
| paper: Qwen3-Embedding-8B | ~68.0 | ~47.3 | ~12.0 | ~67.8 | ~54.2 |

## Results so far (prompted-VLM query rewriting, row 2)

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

Per-category and per-query numbers: `results/<captioner>/<subset>/<retriever>/metrics.json` and `results/rewrites/<rewriter>/eval-<mode>/<subset>/<retriever>/metrics.json`; rewrites in `results/rewrites/<rewriter>/<subset>.jsonl`. Logs: `logs/`.
