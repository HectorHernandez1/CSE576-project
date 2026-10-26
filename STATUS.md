# Status (updated 2026-10-26 13:00 MST)

## Running
- nothing

## Finished
- nothing yet

## Results so far (stage 2 only: original query + captions)

nDCG@10 / Recall@100 (x100), captions from Qwen2-VL-2B-Instruct, top-100 candidates. Paper reference: Qwen3-Embedding-8B row of MRMR Table 3 (nDCG@10; knowledge and theorem are means of their four categories; negation uses a different metric there).

| retriever | knowledge | theorem | negation | design | traffic |
|---|---:|---:|---:|---:|---:|
| BM25 (captions) | 35.4 / 70.8 | 20.7 / 49.5 | 8.8 / 48.5 | 18.7 / 80.7 | 15.3 / 61.6 |
| Qwen3-Embedding-0.6B | 54.7 / 85.8 | 39.5 / 74.4 | 7.7 / 55.0 | 57.7 / 100.0 | 44.0 / 84.4 |
| Qwen3-Embedding-4B | 64.8 / 91.3 | 43.5 / 77.5 | 7.4 / 50.0 | 61.9 / 100.0 | 46.6 / 93.6 |
| Qwen3-Embedding-8B | 63.6 / 91.8 | 48.2 / 83.4 | 11.1 / 53.5 | 71.7 / 100.0 | 57.0 / 93.6 |
| paper: Qwen3-Embedding-8B | ~68.0 | ~47.3 | ~12.0 | ~67.8 | ~54.2 |

## Results so far (prompted-VLM query rewriting, row 2)

nDCG@10 / Recall@100 (x100). Same index as above (captions from Qwen2-VL-2B-Instruct); the stage-1 rewrite *replaces* the original query (the paper's setting). Rewriter prompt: BRIGHT's three steps (identify the problem, reason about the relevant documents, draft an answer), greedy, max 1,024 new tokens.

| Qwen3-Embedding-4B, query = | knowledge | theorem | negation | design | traffic |
|---|---:|---:|---:|---:|---:|
| original query (no rewrite) | 64.8 / 91.3 | 43.5 / 77.5 | 7.4 / 50.0 | 61.9 / 100.0 | 46.6 / 93.6 |
| Qwen2-VL-2B (replace) | 60.2 / 88.3 | 42.0 / 76.8 | 5.7 / 49.5 | 31.7 / 88.6 | 41.6 / 89.3 |
| Qwen2.5-VL-3B (replace) | 64.1 / 88.6 | 44.7 / 80.3 | 3.1 / 32.0 | 21.9 / 93.2 | 46.5 / 86.7 |
| Qwen2.5-VL-7B (replace) | 69.2 / 92.5 | 46.0 / 80.9 | 6.3 / 52.5 | 58.8 / 100.0 | 52.0 / 92.4 |
| GRPO 3b_first (replace) | 63.9 / 88.0 | 45.9 / 80.1 | 2.8 / 29.5 | 27.0 / 92.0 | 47.2 / 85.4 |
| GRPO 3b_full (replace) | 67.4 / 92.1 | 44.7 / 81.2 | 5.1 / 41.5 | 42.7 / 94.3 | 44.4 / 89.6 |
| GRPO 3b_full_len (replace) | 65.2 / 90.5 | 43.3 / 77.6 | 5.2 / 40.0 | 42.1 / 89.8 | 46.0 / 86.5 |
| GRPO 3b_full_len200 (replace) | 65.1 / 89.4 | 43.7 / 79.9 | 5.6 / 40.5 | 48.4 / 95.5 | 43.3 / 84.4 |
| GRPO 3b_full_len_lr5e-6 (replace) | 61.5 / 88.7 | 43.4 / 77.3 | 6.4 / 51.5 | 62.2 / 100.0 | 42.4 / 86.6 |
| GRPO 3b_full_r8b (replace) | 65.2 / 90.2 | 45.0 / 79.0 | 4.8 / 40.0 | 20.6 / 61.4 | 46.3 / 82.6 |
| GRPO 3b_full_retr (replace) | 63.1 / 90.7 | 43.7 / 78.5 | 4.5 / 38.5 | 28.1 / 72.7 | 46.8 / 87.2 |
| GRPO 3b_len (replace) | 67.4 / 92.0 | 43.6 / 80.0 | 7.2 / 49.0 | 52.8 / 96.6 | 47.0 / 84.3 |
| GRPO 3b_len600 (replace) | 64.2 / 88.8 | 43.9 / 79.4 | 7.2 / 49.0 | 39.9 / 85.2 | 44.9 / 86.9 |
| GRPO 3b_lr2e-5 (replace) | 65.6 / 90.4 | 44.4 / 80.8 | 5.1 / 40.5 | 29.5 / 88.6 | 44.3 / 85.8 |

| BM25 (captions), query = | knowledge | theorem | negation | design | traffic |
|---|---:|---:|---:|---:|---:|
| original query (no rewrite) | 35.4 / 70.8 | 20.7 / 49.5 | 8.8 / 48.5 | 18.7 / 80.7 | 15.3 / 61.6 |
| Qwen2-VL-2B (replace) | 50.2 / 79.0 | 27.7 / 58.5 | 6.5 / 42.5 | 25.7 / 79.5 | 33.6 / 73.3 |
| Qwen2.5-VL-3B (replace) | 52.6 / 79.7 | 30.2 / 63.3 | 2.7 / 24.0 | 14.6 / 56.8 | 37.4 / 79.2 |
| Qwen2.5-VL-7B (replace) | 61.4 / 87.8 | 31.3 / 65.0 | 6.9 / 44.0 | 41.0 / 92.0 | 33.2 / 78.9 |
| GRPO 3b_first (replace) | 51.2 / 79.3 | 30.0 / 64.5 | 2.5 / 23.5 | 18.5 / 64.8 | 35.3 / 75.0 |
| GRPO 3b_full (replace) | 58.6 / 84.9 | 28.9 / 63.6 | 5.8 / 31.5 | 26.6 / 83.0 | 31.4 / 74.5 |
| GRPO 3b_full_len (replace) | 52.1 / 79.6 | 31.0 / 61.7 | 5.4 / 32.5 | 25.2 / 69.3 | 33.7 / 75.7 |
| GRPO 3b_full_len200 (replace) | 53.0 / 81.0 | 32.7 / 64.1 | 4.9 / 31.0 | 46.4 / 87.5 | 34.2 / 75.4 |
| GRPO 3b_full_len_lr5e-6 (replace) | 45.9 / 74.0 | 25.2 / 55.0 | 6.4 / 43.0 | 47.7 / 97.7 | 34.7 / 79.3 |
| GRPO 3b_full_r8b (replace) | 52.2 / 79.5 | 33.4 / 64.2 | 4.9 / 30.5 | 13.1 / 47.7 | 36.6 / 76.9 |
| GRPO 3b_full_retr (replace) | 51.5 / 79.1 | 31.8 / 64.8 | 5.5 / 31.0 | 19.5 / 50.0 | 38.6 / 79.0 |
| GRPO 3b_len (replace) | 54.8 / 82.6 | 29.6 / 62.8 | 8.8 / 43.5 | 24.8 / 85.2 | 37.1 / 76.8 |
| GRPO 3b_len600 (replace) | 47.0 / 74.9 | 27.9 / 58.8 | 8.7 / 44.0 | 26.5 / 61.4 | 34.6 / 75.6 |
| GRPO 3b_lr2e-5 (replace) | 56.2 / 82.5 | 29.7 / 61.4 | 6.8 / 37.5 | 24.0 / 62.5 | 36.6 / 75.1 |

| Qwen3-Embedding-8B, query = | knowledge | theorem | negation | design | traffic |
|---|---:|---:|---:|---:|---:|
| original query (no rewrite) | 63.6 / 91.8 | 48.2 / 83.4 | 11.1 / 53.5 | 71.7 / 100.0 | 57.0 / 93.6 |
| Qwen2.5-VL-3B (replace) | 64.4 / 90.5 | 49.8 / 84.4 | 5.3 / 37.0 | 15.2 / 90.9 | 50.1 / 86.0 |
| GRPO 3b_first (replace) | 63.4 / 90.6 | 49.5 / 85.2 | 5.2 / 35.5 | 19.7 / 93.2 | 50.6 / 84.2 |
| GRPO 3b_full (replace) | 67.7 / 92.7 | 48.5 / 85.1 | 7.0 / 44.0 | 41.5 / 93.2 | 48.7 / 89.4 |
| GRPO 3b_full_len (replace) | 65.2 / 92.0 | 47.6 / 82.6 | 9.6 / 43.0 | 44.6 / 93.2 | 48.7 / 87.7 |
| GRPO 3b_full_len200 (replace) | 64.7 / 90.8 | 48.6 / 83.9 | 8.1 / 44.0 | 52.0 / 92.0 | 45.9 / 84.8 |
| GRPO 3b_full_len_lr5e-6 (replace) | 62.2 / 89.9 | 47.7 / 83.9 | 8.9 / 51.5 | 63.4 / 100.0 | 50.0 / 88.1 |
| GRPO 3b_full_r8b (replace) | 65.4 / 90.6 | 49.2 / 82.4 | 7.4 / 41.5 | 20.4 / 65.9 | 51.1 / 82.2 |
| GRPO 3b_full_retr (replace) | 62.8 / 91.0 | 47.6 / 82.5 | 8.0 / 43.0 | 31.7 / 75.0 | 51.4 / 90.5 |
| GRPO 3b_len (replace) | 67.1 / 93.2 | 49.4 / 84.7 | 9.8 / 50.5 | 57.3 / 96.6 | 53.3 / 88.1 |
| GRPO 3b_len600 (replace) | 63.7 / 91.2 | 48.8 / 83.9 | 10.5 / 53.0 | 37.3 / 90.9 | 49.2 / 85.2 |
| GRPO 3b_lr2e-5 (replace) | 66.6 / 91.8 | 49.6 / 86.2 | 8.2 / 46.0 | 28.6 / 87.5 | 50.6 / 86.5 |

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
