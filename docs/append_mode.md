# Append mode: the Oct 17 to Nov 7, 2026 archive

Until Oct 17, 2026 every rewrite was scored two ways: *replace* (the rewrite is the search query, the MRMR
paper's setting) and *append* (original question text + query-image captions, then the rewrite, as one query).
From Oct 17 the project reported replace only and this file kept the append numbers for data review. **Since Nov 7,
2026 append is scored again for every trained policy** (`scripts/grpo/03_eval_policy.sh`, 8B and BM25) and the
`(append)` rows are in [results.md](results.md), because the E-VQA runs 20 and 21 showed that replace mode
exaggerates the damage of answer-style rewrites and that no trained run beats the untrained 3B in append mode
(68.5 knowledge under the 8B; [evqa_analysis.md](evqa_analysis.md) section 9). The headline stays replace. The
tables below are the pre-Nov 7 measurements, unchanged.

nDCG@10 / Recall@100 (x100), same index and prompt as the replace tables in [results.md](results.md). The
replace rows these sit next to are in that file; the dated reports under `reports/` show both side by side.

| Qwen3-Embedding-8B, query = | knowledge | theorem | negation | design | traffic |
|---|---:|---:|---:|---:|---:|
| Qwen2.5-VL-3B (append) | 68.5 / 92.8 | 48.2 / 84.6 | 11.1 / 57.0 | 13.3 / 93.2 | 53.8 / 88.5 |
| GRPO 3b_first (append) | 66.8 / 91.9 | 48.5 / 85.2 | 11.1 / 57.5 | 19.0 / 94.3 | 51.4 / 87.3 |
| GRPO 3b_lr2e-5 (append) | 69.3 / 93.7 | 49.0 / 85.1 | 11.3 / 55.0 | 28.4 / 94.3 | 52.4 / 87.5 |
| GRPO 3b_len (append) | 68.0 / 94.0 | 49.9 / 84.5 | 10.5 / 54.5 | 52.2 / 96.6 | 53.6 / 89.8 |
| GRPO 3b_len600 (append) | 66.9 / 93.1 | 49.7 / 84.9 | 11.0 / 54.5 | 41.1 / 100.0 | 51.4 / 90.4 |

| Qwen3-Embedding-4B, query = | knowledge | theorem | negation | design | traffic |
|---|---:|---:|---:|---:|---:|
| Qwen2-VL-2B (append) | 63.9 / 91.1 | 42.7 / 77.4 | 7.8 / 49.0 | 32.6 / 98.9 | 44.0 / 90.5 |
| Qwen2.5-VL-3B (append) | 67.2 / 90.9 | 45.3 / 80.7 | 7.7 / 51.0 | 18.6 / 100.0 | 51.2 / 88.5 |
| Qwen2.5-VL-7B (append) | 70.0 / 92.8 | 46.0 / 81.0 | 7.6 / 53.5 | 47.4 / 100.0 | 52.9 / 94.8 |
| GRPO 3b_first (append) | 67.3 / 90.5 | 46.0 / 80.9 | 7.9 / 51.0 | 24.1 / 97.7 | 48.9 / 87.3 |
| GRPO 3b_lr2e-5 (append) | 67.7 / 92.2 | 45.2 / 80.6 | 7.5 / 50.5 | 30.5 / 98.9 | 46.9 / 89.8 |
| GRPO 3b_len (append) | 67.6 / 92.8 | 44.9 / 79.8 | 8.6 / 52.5 | 59.7 / 100.0 | 46.7 / 91.0 |
| GRPO 3b_len600 (append) | 66.7 / 91.8 | 45.0 / 79.6 | 8.7 / 53.0 | 49.2 / 100.0 | 49.8 / 90.6 |

| BM25 (captions), query = | knowledge | theorem | negation | design | traffic |
|---|---:|---:|---:|---:|---:|
| Qwen2-VL-2B (append) | 51.0 / 82.2 | 27.8 / 59.4 | 8.6 / 51.5 | 27.0 / 86.4 | 34.2 / 76.4 |
| Qwen2.5-VL-3B (append) | 54.2 / 83.6 | 30.2 / 63.9 | 8.0 / 49.5 | 19.7 / 83.0 | 36.6 / 78.3 |
| Qwen2.5-VL-7B (append) | 60.8 / 88.2 | 31.2 / 66.5 | 8.9 / 52.0 | 38.2 / 93.2 | 34.8 / 81.2 |
| GRPO 3b_first (append) | 53.7 / 83.1 | 30.2 / 65.6 | 8.5 / 49.0 | 21.0 / 81.8 | 34.4 / 78.5 |
| GRPO 3b_lr2e-5 (append) | 54.9 / 85.2 | 29.7 / 63.1 | 9.3 / 50.5 | 26.0 / 77.3 | 33.3 / 76.1 |
| GRPO 3b_len (append) | 50.1 / 81.8 | 27.9 / 60.8 | 9.9 / 51.5 | 24.3 / 85.2 | 28.7 / 75.6 |
| GRPO 3b_len600 (append) | 46.7 / 79.1 | 26.2 / 58.6 | 9.8 / 52.0 | 25.1 / 78.4 | 25.1 / 76.7 |

Negation, Qwen3-Embedding-4B, append nDCG@10 of the untrained rewriters (from `03_negation_refusals.py` before it
was reduced to replace): 2B 7.8, 3B 7.7, 7B 7.6, against 7.4 for the caption alone.

What the numbers said, kept for when append is revisited: for the untrained rewriters append held design where
replace collapsed it under 4B (3B 18.6 and 7B 47.4 against 21.9 and 58.8 replace, with the original query at 61.9),
because the original text and its dimensions stay in the query; under 8B the untrained 3B's append row was as bad as
replace (13.3 vs 15.2), since a long rewrite still swamps the two sentences of specifics in one embedding. On
knowledge append was within noise of the untrained 3B for every trained run, the original query already carrying
most of the signal. The metrics files are on the desktop under `results/rewrites/<model>/eval-append/` and
`results/grpo/<run>/rewrites/merged/eval-append/`.
