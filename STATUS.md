# Status (updated 2026-12-07 21:37 MST)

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
| Qwen3-Embedding-8B | 63.6 / 91.8 | 48.2 / 83.4 | 11.1 / 53.5 | 71.7 / 100.0 | 57.0 / 93.6 |
| paper: Qwen3-Embedding-8B | ~68.0 | ~47.3 | ~12.0 | ~67.8 | ~54.2 |

## Results so far (query rewriting: prompted and trained policies)

nDCG@10 / Recall@100 (x100). Same index as above (captions from Qwen2-VL-2B-Instruct); the stage-1 rewrite *replaces* the original query (the paper's setting); `(append)` rows keep the original query and captions and add the rewrite after them (8B and BM25 only; scored for every trained policy since Nov 7, 2026, earlier runs where archived). Rewriter prompt: BRIGHT's three steps (identify the problem, reason about the relevant documents, draft an answer), greedy, max 1,024 new tokens.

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
| GRPO 3b_full (replace) | 67.4 / 92.1 | 44.7 / 81.2 | 5.1 / 41.5 | 42.7 / 94.3 | 44.4 / 89.6 |
| GRPO 3b_full_5090 (replace) | 68.3 / 91.5 | 45.2 / 80.4 | 4.3 / 38.5 | 44.1 / 96.6 | 43.2 / 88.8 |
| GRPO 3b_full_evqa (replace) | 59.9 / 87.6 | 42.0 / 76.8 | 5.5 / 40.0 | 47.2 / 90.9 | 40.4 / 87.1 |
| GRPO 3b_full_evqa_5090 (replace) | 59.8 / 87.7 | 41.7 / 76.2 | 5.3 / 42.5 | 48.7 / 86.4 | 44.7 / 85.8 |
| GRPO 3b_full_evqa_append (replace) | 62.3 / 88.4 | 39.0 / 74.1 | 4.1 / 35.0 | 38.7 / 95.5 | 36.0 / 84.1 |
| GRPO 3b_full_evqa_append_b04 (replace) | 62.9 / 88.5 | 44.6 / 80.0 | 5.4 / 39.5 | 31.5 / 88.6 | 46.4 / 86.7 |
| GRPO 3b_full_evqa_append_b04_seed1 (replace) | 64.5 / 89.1 | 45.2 / 79.2 | 6.3 / 43.5 | 42.7 / 95.5 | 48.1 / 87.5 |
| GRPO 3b_full_evqa_append_seed1 (replace) | 56.5 / 86.0 | 35.6 / 70.7 | 1.8 / 19.5 | 38.5 / 85.2 | 29.6 / 75.7 |
| GRPO 3b_full_evqa_floor_b04 (replace) | 61.9 / 87.7 | 45.1 / 80.9 | 3.6 / 33.5 | 17.0 / 65.9 | 36.5 / 75.7 |
| GRPO 3b_full_evqa_floor_b04_seed1 (replace) | 63.3 / 89.3 | 44.0 / 80.0 | 6.2 / 44.5 | 24.3 / 84.1 | 43.6 / 88.5 |
| GRPO 3b_full_evqa_noans_b04 (replace) | 57.7 / 88.2 | 44.9 / 79.9 | 5.7 / 46.5 | 23.4 / 77.3 | 44.3 / 87.8 |
| GRPO 3b_full_evqa_noans_b04_seed1 (replace) | 53.8 / 82.9 | 43.8 / 77.9 | 2.8 / 20.0 | 27.9 / 89.8 | 42.5 / 82.8 |
| GRPO 3b_full_evqa_seed1 (replace) | 62.1 / 88.9 | 43.6 / 78.4 | 4.5 / 48.5 | 36.1 / 93.2 | 45.7 / 87.6 |
| GRPO 3b_full_evqa_seed1_5090 (replace) | 61.9 / 88.9 | 43.5 / 79.5 | 4.7 / 49.5 | 38.3 / 96.6 | 45.1 / 81.4 |
| GRPO 3b_full_evqa_titlesec_b04 (replace) | 62.7 / 89.1 | 44.7 / 78.7 | 4.4 / 38.5 | 39.4 / 90.9 | 45.2 / 88.8 |
| GRPO 3b_full_evqa_titlesec_b04_s600 (replace) | 62.2 / 88.1 | 43.6 / 79.1 | 5.8 / 38.5 | 37.3 / 95.5 | 47.2 / 87.5 |
| GRPO 3b_full_evqa_titlesec_b04_s600_seed1 (replace) | 62.5 / 88.8 | 43.3 / 78.0 | 5.1 / 50.0 | 38.3 / 93.2 | 42.0 / 81.9 |
| GRPO 3b_full_evqa_titlesec_b04_seed1 (replace) | 65.7 / 89.8 | 44.8 / 79.5 | 5.8 / 47.0 | 44.3 / 100.0 | 46.7 / 88.4 |
| GRPO 3b_full_len (replace) | 65.2 / 90.5 | 43.3 / 77.6 | 5.2 / 40.0 | 42.1 / 89.8 | 46.0 / 86.5 |
| GRPO 3b_full_len200 (replace) | 65.1 / 89.4 | 43.7 / 79.9 | 5.6 / 40.5 | 48.4 / 95.5 | 43.3 / 84.4 |
| GRPO 3b_full_len_lr5e-6 (replace) | 61.5 / 88.7 | 43.4 / 77.3 | 6.4 / 51.5 | 62.2 / 100.0 | 42.4 / 86.6 |
| GRPO 3b_full_mix_titlesec_b04 (replace) | 62.7 / 89.2 | 45.4 / 80.7 | 3.0 / 31.5 | 34.2 / 90.9 | 46.3 / 86.0 |
| GRPO 3b_full_mix_titlesec_b04_seed1 (replace) | 64.3 / 89.5 | 45.7 / 80.4 | 4.6 / 35.0 | 38.8 / 89.8 | 44.3 / 85.8 |
| GRPO 3b_full_r8b (replace) | 65.2 / 90.2 | 45.0 / 79.0 | 4.8 / 40.0 | 20.6 / 61.4 | 46.3 / 82.6 |
| GRPO 3b_full_retr (replace) | 63.1 / 90.7 | 43.7 / 78.5 | 4.5 / 38.5 | 28.1 / 72.7 | 46.8 / 87.2 |
| GRPO 3b_full_retr_5090 (replace) | 62.7 / 90.3 | 43.5 / 77.8 | 4.1 / 39.5 | 21.1 / 58.0 | 46.4 / 86.7 |
| GRPO 3b_full_seed1 (replace) | 66.8 / 91.0 | 44.6 / 80.6 | 4.6 / 39.5 | 38.1 / 95.5 | 46.2 / 89.9 |
| GRPO 3b_full_seed1_5090 (replace) | 66.3 / 90.4 | 45.5 / 80.6 | 4.3 / 36.0 | 38.6 / 96.6 | 45.9 / 86.7 |
| GRPO 3b_len (replace) | 67.4 / 92.0 | 43.6 / 80.0 | 7.2 / 49.0 | 52.8 / 96.6 | 47.0 / 84.3 |
| GRPO 3b_len (append) | 67.6 / 92.8 | 44.9 / 79.8 | 8.6 / 52.5 | 59.7 / 100.0 | 46.7 / 91.0 |
| GRPO 3b_len600 (replace) | 64.2 / 88.8 | 43.9 / 79.4 | 7.2 / 49.0 | 39.9 / 85.2 | 44.9 / 86.9 |
| GRPO 3b_len600 (append) | 66.7 / 91.8 | 45.0 / 79.6 | 8.7 / 53.0 | 49.2 / 100.0 | 49.8 / 90.6 |
| GRPO 3b_len_seed1 (replace) | 64.1 / 90.5 | 42.6 / 77.9 | 6.7 / 45.5 | 37.0 / 80.7 | 46.0 / 86.1 |
| GRPO 3b_len_sol (replace) | 62.1 / 89.1 | 42.8 / 79.7 | 5.6 / 50.5 | 25.5 / 80.7 | 47.0 / 91.5 |
| GRPO 3b_lr2e-5 (replace) | 65.6 / 90.4 | 44.4 / 80.8 | 5.1 / 40.5 | 29.5 / 88.6 | 44.3 / 85.8 |
| GRPO 3b_lr2e-5 (append) | 67.7 / 92.2 | 45.2 / 80.6 | 7.5 / 50.5 | 30.5 / 98.9 | 46.9 / 89.8 |
| GRPO 7b_full_lr3e-6_s600 (replace) | 68.5 / 91.8 | 46.6 / 81.1 | 6.7 / 51.5 | 52.9 / 97.7 | 54.0 / 96.0 |
| GRPO 7b_full_lr3e-6_s600_seed1 (replace) | 68.0 / 92.0 | 47.0 / 82.0 | 5.8 / 51.0 | 51.5 / 95.5 | 45.4 / 91.2 |
| GRPO 7b_full_mix_titlesec_b04 (replace) | 68.1 / 91.4 | 46.7 / 81.0 | 5.9 / 53.5 | 56.2 / 100.0 | 51.2 / 91.5 |
| GRPO 7b_full_mix_titlesec_b04_seed1 (replace) | 69.6 / 92.8 | 46.0 / 81.0 | 6.2 / 53.0 | 53.1 / 100.0 | 47.8 / 91.7 |
| GRPO 7b_full_se_cap1024 (replace) | 69.3 / 92.9 | 46.8 / 81.1 | 5.7 / 51.5 | 59.8 / 100.0 | 50.6 / 89.8 |
| GRPO 7b_full_se_cap1024_seed1 (replace) | 67.9 / 92.1 | 45.8 / 80.7 | 6.4 / 51.5 | 61.0 / 100.0 | 49.8 / 92.1 |
| GRPO 7b_full_se_len300 (replace) | 67.7 / 92.7 | 46.7 / 82.0 | 5.7 / 49.0 | 44.7 / 96.6 | 47.2 / 90.1 |
| GRPO 7b_full_se_len300_seed1 (replace) | 69.2 / 92.2 | 46.3 / 81.2 | 5.9 / 47.5 | 47.7 / 98.9 | 50.0 / 88.8 |
| VGPO TRL vgpo_trl_sol_full (replace) | 56.9 / 85.0 | 41.9 / 77.5 | 4.9 / 34.5 | 23.1 / 60.2 | 47.3 / 90.0 |
| VGPO TRL vgpo_trl_sol_seed1 (replace) | 58.8 / 87.1 | 42.6 / 76.8 | 6.2 / 46.0 | 24.9 / 76.1 | 45.5 / 85.6 |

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
| GRPO 3b_full (replace) | 58.6 / 84.9 | 28.9 / 63.6 | 5.8 / 31.5 | 26.6 / 83.0 | 31.4 / 74.5 |
| GRPO 3b_full_5090 (replace) | 58.6 / 85.7 | 29.0 / 62.9 | 4.3 / 30.5 | 30.8 / 77.3 | 30.7 / 82.6 |
| GRPO 3b_full_5090 (append) | 56.5 / 85.8 | 29.3 / 63.8 | 8.7 / 49.5 | 32.4 / 83.0 | 32.1 / 79.3 |
| GRPO 3b_full_evqa (replace) | 46.5 / 73.9 | 28.0 / 57.9 | 5.4 / 33.0 | 43.2 / 85.2 | 29.6 / 71.0 |
| GRPO 3b_full_evqa (append) | 43.1 / 76.9 | 27.0 / 59.4 | 8.9 / 51.5 | 24.7 / 88.6 | 25.1 / 71.1 |
| GRPO 3b_full_evqa_5090 (replace) | 46.6 / 74.1 | 27.5 / 57.9 | 4.4 / 34.0 | 46.6 / 88.6 | 31.0 / 74.8 |
| GRPO 3b_full_evqa_5090 (append) | 43.1 / 76.7 | 27.0 / 59.7 | 8.7 / 51.0 | 25.2 / 88.6 | 23.0 / 72.4 |
| GRPO 3b_full_evqa_append (replace) | 48.3 / 75.0 | 25.0 / 52.5 | 4.1 / 27.5 | 35.7 / 77.3 | 31.2 / 69.3 |
| GRPO 3b_full_evqa_append (append) | 44.4 / 77.4 | 26.1 / 57.6 | 8.8 / 48.0 | 23.8 / 89.8 | 23.3 / 67.1 |
| GRPO 3b_full_evqa_append_b04 (replace) | 47.4 / 77.6 | 30.0 / 63.4 | 5.6 / 33.5 | 23.7 / 77.3 | 37.4 / 78.2 |
| GRPO 3b_full_evqa_append_b04 (append) | 48.8 / 80.9 | 29.7 / 64.2 | 9.0 / 52.0 | 26.4 / 90.9 | 33.2 / 81.4 |
| GRPO 3b_full_evqa_append_b04_seed1 (replace) | 52.7 / 79.8 | 29.9 / 61.9 | 6.5 / 39.0 | 28.9 / 85.2 | 32.5 / 80.5 |
| GRPO 3b_full_evqa_append_b04_seed1 (append) | 52.6 / 83.2 | 29.7 / 63.2 | 9.1 / 50.5 | 28.6 / 86.4 | 32.7 / 80.7 |
| GRPO 3b_full_evqa_append_seed1 (replace) | 46.4 / 71.7 | 22.8 / 47.7 | 1.2 / 14.5 | 31.0 / 68.2 | 28.9 / 66.1 |
| GRPO 3b_full_evqa_append_seed1 (append) | 43.2 / 77.6 | 24.1 / 55.5 | 8.7 / 49.0 | 22.5 / 83.0 | 21.8 / 66.7 |
| GRPO 3b_full_evqa_floor_b04 (replace) | 49.9 / 76.0 | 29.6 / 64.6 | 4.3 / 31.0 | 6.8 / 39.8 | 28.7 / 65.3 |
| GRPO 3b_full_evqa_floor_b04 (append) | 53.5 / 83.2 | 29.7 / 65.4 | 9.4 / 50.5 | 13.7 / 75.0 | 31.5 / 73.7 |
| GRPO 3b_full_evqa_floor_b04_seed1 (replace) | 54.2 / 80.2 | 29.3 / 63.0 | 6.4 / 36.5 | 16.3 / 60.2 | 28.5 / 77.3 |
| GRPO 3b_full_evqa_floor_b04_seed1 (append) | 55.0 / 84.2 | 29.1 / 63.4 | 9.0 / 50.5 | 21.3 / 79.5 | 31.9 / 78.6 |
| GRPO 3b_full_evqa_noans_b04 (replace) | 44.5 / 68.9 | 31.9 / 65.6 | 6.1 / 42.5 | 15.6 / 59.1 | 31.3 / 77.0 |
| GRPO 3b_full_evqa_noans_b04 (append) | 47.8 / 79.2 | 31.1 / 65.5 | 9.4 / 52.0 | 20.9 / 80.7 | 29.7 / 76.8 |
| GRPO 3b_full_evqa_noans_b04_seed1 (replace) | 40.1 / 63.0 | 30.6 / 61.9 | 1.7 / 19.5 | 14.7 / 54.5 | 34.0 / 76.7 |
| GRPO 3b_full_evqa_noans_b04_seed1 (append) | 42.1 / 75.1 | 29.7 / 62.6 | 8.8 / 48.5 | 18.9 / 83.0 | 28.8 / 76.0 |
| GRPO 3b_full_evqa_seed1 (replace) | 49.2 / 75.9 | 27.6 / 60.2 | 5.5 / 38.0 | 26.6 / 76.1 | 36.1 / 78.6 |
| GRPO 3b_full_evqa_seed1 (append) | 44.0 / 77.8 | 28.4 / 62.0 | 9.4 / 52.0 | 25.7 / 85.2 | 26.4 / 76.2 |
| GRPO 3b_full_evqa_seed1_5090 (replace) | 49.2 / 76.0 | 27.9 / 61.2 | 6.5 / 39.5 | 27.3 / 76.1 | 34.6 / 75.9 |
| GRPO 3b_full_evqa_seed1_5090 (append) | 44.2 / 77.9 | 28.5 / 61.5 | 9.2 / 49.5 | 28.5 / 81.8 | 24.9 / 78.1 |
| GRPO 3b_full_evqa_titlesec_b04 (replace) | 49.8 / 78.3 | 28.8 / 62.6 | 4.9 / 31.0 | 25.8 / 77.3 | 33.9 / 79.0 |
| GRPO 3b_full_evqa_titlesec_b04 (append) | 51.5 / 82.3 | 28.8 / 63.8 | 8.6 / 50.0 | 29.2 / 89.8 | 32.5 / 77.4 |
| GRPO 3b_full_evqa_titlesec_b04_s600 (replace) | 52.9 / 78.0 | 30.8 / 66.2 | 5.6 / 33.0 | 21.7 / 75.0 | 39.3 / 81.9 |
| GRPO 3b_full_evqa_titlesec_b04_s600 (append) | 51.1 / 82.2 | 30.1 / 66.3 | 8.1 / 50.0 | 23.9 / 78.4 | 37.6 / 81.1 |
| GRPO 3b_full_evqa_titlesec_b04_s600_seed1 (replace) | 50.0 / 76.3 | 28.7 / 62.4 | 6.4 / 42.0 | 31.3 / 81.8 | 34.8 / 77.3 |
| GRPO 3b_full_evqa_titlesec_b04_s600_seed1 (append) | 47.7 / 79.9 | 28.5 / 63.4 | 9.3 / 51.0 | 29.2 / 86.4 | 30.2 / 79.3 |
| GRPO 3b_full_evqa_titlesec_b04_seed1 (replace) | 54.7 / 81.1 | 29.9 / 63.8 | 8.3 / 39.5 | 35.4 / 88.6 | 38.1 / 78.0 |
| GRPO 3b_full_evqa_titlesec_b04_seed1 (append) | 53.5 / 82.9 | 29.8 / 64.8 | 9.3 / 49.5 | 35.2 / 90.9 | 38.3 / 78.4 |
| GRPO 3b_full_len (replace) | 52.1 / 79.6 | 31.0 / 61.7 | 5.4 / 32.5 | 25.2 / 69.3 | 33.7 / 75.7 |
| GRPO 3b_full_len200 (replace) | 53.0 / 81.0 | 32.7 / 64.1 | 4.9 / 31.0 | 46.4 / 87.5 | 34.2 / 75.4 |
| GRPO 3b_full_len_lr5e-6 (replace) | 45.9 / 74.0 | 25.2 / 55.0 | 6.4 / 43.0 | 47.7 / 97.7 | 34.7 / 79.3 |
| GRPO 3b_full_len_lr5e-6 (append) | 44.3 / 75.7 | 24.1 / 54.7 | 8.8 / 50.0 | 26.8 / 88.6 | 24.9 / 71.9 |
| GRPO 3b_full_mix_titlesec_b04 (replace) | 49.6 / 78.2 | 30.1 / 63.4 | 2.6 / 27.5 | 21.5 / 73.9 | 35.4 / 78.5 |
| GRPO 3b_full_mix_titlesec_b04 (append) | 51.8 / 82.4 | 29.6 / 65.3 | 8.5 / 50.5 | 21.7 / 84.1 | 34.6 / 78.3 |
| GRPO 3b_full_mix_titlesec_b04_seed1 (replace) | 52.0 / 77.8 | 29.9 / 63.7 | 5.1 / 29.0 | 32.0 / 70.5 | 32.9 / 79.7 |
| GRPO 3b_full_mix_titlesec_b04_seed1 (append) | 50.6 / 81.1 | 29.8 / 64.2 | 8.5 / 50.0 | 34.6 / 84.1 | 33.7 / 77.4 |
| GRPO 3b_full_r8b (replace) | 52.2 / 79.5 | 33.4 / 64.2 | 4.9 / 30.5 | 13.1 / 47.7 | 36.6 / 76.9 |
| GRPO 3b_full_r8b (append) | 52.2 / 81.9 | 30.2 / 63.4 | 9.0 / 49.0 | 20.1 / 85.2 | 33.6 / 81.0 |
| GRPO 3b_full_retr (replace) | 51.5 / 79.1 | 31.8 / 64.8 | 5.5 / 31.0 | 19.5 / 50.0 | 38.6 / 79.0 |
| GRPO 3b_full_retr_5090 (replace) | 50.8 / 78.3 | 32.2 / 64.3 | 5.4 / 31.5 | 10.6 / 35.2 | 35.7 / 81.8 |
| GRPO 3b_full_retr_5090 (append) | 50.5 / 82.0 | 30.8 / 63.9 | 9.8 / 51.0 | 19.0 / 77.3 | 31.2 / 78.1 |
| GRPO 3b_full_seed1 (replace) | 57.4 / 84.1 | 29.5 / 61.8 | 4.9 / 27.0 | 24.8 / 80.7 | 35.4 / 78.7 |
| GRPO 3b_full_seed1 (append) | 56.6 / 85.5 | 29.4 / 63.8 | 8.8 / 48.5 | 26.2 / 87.5 | 35.1 / 79.3 |
| GRPO 3b_full_seed1_5090 (replace) | 55.8 / 83.5 | 29.3 / 62.8 | 4.8 / 31.5 | 22.9 / 75.0 | 35.6 / 79.4 |
| GRPO 3b_full_seed1_5090 (append) | 56.2 / 84.7 | 29.3 / 64.1 | 8.4 / 49.5 | 25.1 / 80.7 | 34.9 / 78.7 |
| GRPO 3b_len (replace) | 54.8 / 82.6 | 29.6 / 62.8 | 8.8 / 43.5 | 24.8 / 85.2 | 37.1 / 76.8 |
| GRPO 3b_len (append) | 50.1 / 81.8 | 27.9 / 60.8 | 9.9 / 51.5 | 24.3 / 85.2 | 28.7 / 75.6 |
| GRPO 3b_len600 (replace) | 47.0 / 74.9 | 27.9 / 58.8 | 8.7 / 44.0 | 26.5 / 61.4 | 34.6 / 75.6 |
| GRPO 3b_len600 (append) | 46.7 / 79.1 | 26.2 / 58.6 | 9.8 / 52.0 | 25.1 / 78.4 | 25.1 / 76.7 |
| GRPO 3b_len_seed1 (replace) | 50.8 / 80.2 | 27.7 / 59.7 | 7.5 / 39.5 | 31.0 / 63.6 | 36.1 / 77.2 |
| GRPO 3b_len_seed1 (append) | 47.5 / 78.3 | 25.5 / 58.2 | 9.1 / 51.5 | 26.4 / 80.7 | 27.7 / 76.8 |
| GRPO 3b_len_sol (replace) | 44.3 / 72.0 | 27.4 / 57.8 | 8.1 / 41.5 | 15.8 / 46.6 | 37.0 / 79.6 |
| GRPO 3b_len_sol (append) | 42.8 / 76.4 | 24.8 / 56.5 | 9.0 / 51.0 | 23.6 / 76.1 | 25.6 / 75.0 |
| GRPO 3b_lr2e-5 (replace) | 56.2 / 82.5 | 29.7 / 61.4 | 6.8 / 37.5 | 24.0 / 62.5 | 36.6 / 75.1 |
| GRPO 3b_lr2e-5 (append) | 54.9 / 85.2 | 29.7 / 63.1 | 9.3 / 50.5 | 26.0 / 77.3 | 33.3 / 76.1 |
| GRPO 7b_full_lr3e-6_s600 (replace) | 60.8 / 88.2 | 31.3 / 63.8 | 4.8 / 42.5 | 37.8 / 87.5 | 33.1 / 81.8 |
| GRPO 7b_full_lr3e-6_s600 (append) | 60.7 / 89.2 | 30.8 / 64.5 | 8.6 / 48.5 | 36.9 / 90.9 | 34.4 / 82.2 |
| GRPO 7b_full_lr3e-6_s600_seed1 (replace) | 60.9 / 88.0 | 30.6 / 62.7 | 6.4 / 41.5 | 38.6 / 88.6 | 36.2 / 75.5 |
| GRPO 7b_full_lr3e-6_s600_seed1 (append) | 60.0 / 87.5 | 30.4 / 63.0 | 7.7 / 50.5 | 37.2 / 92.0 | 36.2 / 78.3 |
| GRPO 7b_full_mix_titlesec_b04 (replace) | 61.1 / 87.2 | 31.5 / 64.2 | 6.8 / 43.5 | 36.0 / 92.0 | 29.5 / 74.3 |
| GRPO 7b_full_mix_titlesec_b04 (append) | 59.8 / 87.9 | 30.7 / 65.5 | 8.9 / 50.0 | 35.8 / 94.3 | 32.5 / 77.6 |
| GRPO 7b_full_mix_titlesec_b04_seed1 (replace) | 61.5 / 88.7 | 31.4 / 64.6 | 7.3 / 44.5 | 35.8 / 87.5 | 35.1 / 77.4 |
| GRPO 7b_full_mix_titlesec_b04_seed1 (append) | 59.9 / 88.4 | 30.8 / 65.0 | 8.9 / 48.5 | 35.1 / 88.6 | 35.7 / 77.6 |
| GRPO 7b_full_se_cap1024 (replace) | 61.4 / 86.3 | 31.7 / 64.8 | 6.7 / 42.5 | 44.8 / 94.3 | 32.9 / 79.7 |
| GRPO 7b_full_se_cap1024 (append) | 60.4 / 88.7 | 31.2 / 65.3 | 8.4 / 49.5 | 43.7 / 92.0 | 34.0 / 77.6 |
| GRPO 7b_full_se_cap1024_seed1 (replace) | 61.6 / 87.5 | 30.3 / 61.2 | 8.2 / 45.5 | 45.6 / 89.8 | 38.8 / 78.9 |
| GRPO 7b_full_se_cap1024_seed1 (append) | 59.9 / 87.8 | 30.4 / 62.7 | 9.0 / 50.0 | 43.1 / 89.8 | 38.4 / 79.9 |
| GRPO 7b_full_se_len300 (replace) | 59.4 / 87.6 | 30.6 / 61.9 | 7.1 / 44.5 | 33.6 / 80.7 | 34.0 / 81.2 |
| GRPO 7b_full_se_len300 (append) | 58.5 / 87.4 | 30.3 / 63.5 | 9.3 / 51.5 | 32.7 / 84.1 | 34.0 / 81.8 |
| GRPO 7b_full_se_len300_seed1 (replace) | 60.0 / 86.4 | 31.7 / 64.4 | 7.0 / 43.5 | 28.4 / 84.1 | 33.0 / 79.4 |
| GRPO 7b_full_se_len300_seed1 (append) | 58.4 / 86.4 | 30.7 / 65.1 | 10.2 / 51.0 | 29.2 / 87.5 | 34.6 / 80.6 |
| VGPO TRL vgpo_trl_sol_full (replace) | 40.8 / 66.6 | 26.4 / 56.6 | 5.6 / 28.0 | 18.2 / 33.0 | 35.1 / 73.0 |
| VGPO TRL vgpo_trl_sol_seed1 (replace) | 42.4 / 69.0 | 26.2 / 55.0 | 7.4 / 36.5 | 20.7 / 54.5 | 31.5 / 76.1 |

| Qwen3-Embedding-8B, query = | knowledge | theorem | negation | design | traffic |
|---|---:|---:|---:|---:|---:|
| original query (no rewrite) | 63.6 / 91.8 | 48.2 / 83.4 | 11.1 / 53.5 | 71.7 / 100.0 | 57.0 / 93.6 |
| Qwen2.5-VL-3B (replace) | 64.4 / 90.5 | 49.8 / 84.4 | 5.3 / 37.0 | 15.2 / 90.9 | 50.1 / 86.0 |
| Qwen2.5-VL-3B (append) | 68.5 / 92.8 | 48.2 / 84.6 | 11.1 / 57.0 | 13.3 / 93.2 | 53.8 / 88.5 |
| Qwen2.5-VL-7B (replace) | 69.6 / 94.4 | 51.4 / 85.3 | 9.4 / 49.0 | 55.2 / 100.0 | 54.4 / 92.0 |
| Qwen2.5-VL-7B (append) | 70.9 / 94.2 | 49.0 / 84.9 | 10.7 / 52.0 | 45.3 / 100.0 | 56.2 / 91.2 |
| GRPO 3b_first (replace) | 63.4 / 90.6 | 49.5 / 85.2 | 5.2 / 35.5 | 19.7 / 93.2 | 50.6 / 84.2 |
| GRPO 3b_first (append) | 66.8 / 91.9 | 48.5 / 85.2 | 11.1 / 57.5 | 19.0 / 94.3 | 51.4 / 87.3 |
| GRPO 3b_full (replace) | 67.7 / 92.7 | 48.5 / 85.1 | 7.0 / 44.0 | 41.5 / 93.2 | 48.7 / 89.4 |
| GRPO 3b_full_5090 (replace) | 68.0 / 92.5 | 49.4 / 84.0 | 7.4 / 41.0 | 35.7 / 95.5 | 51.9 / 86.9 |
| GRPO 3b_full_5090 (append) | 68.7 / 93.3 | 49.3 / 84.0 | 12.1 / 55.5 | 32.1 / 97.7 | 55.3 / 89.4 |
| GRPO 3b_full_evqa (replace) | 60.0 / 89.5 | 46.4 / 82.2 | 7.5 / 41.5 | 53.5 / 88.6 | 41.3 / 86.2 |
| GRPO 3b_full_evqa (append) | 66.9 / 92.4 | 49.2 / 84.4 | 11.5 / 53.5 | 60.1 / 96.6 | 47.3 / 87.9 |
| GRPO 3b_full_evqa_5090 (replace) | 59.7 / 89.2 | 46.0 / 82.5 | 7.7 / 42.0 | 54.3 / 88.6 | 45.8 / 86.9 |
| GRPO 3b_full_evqa_5090 (append) | 66.4 / 92.3 | 49.3 / 85.3 | 11.5 / 53.5 | 60.3 / 96.6 | 49.4 / 88.5 |
| GRPO 3b_full_evqa_append (replace) | 62.8 / 88.9 | 42.1 / 80.1 | 5.6 / 37.5 | 42.0 / 97.7 | 40.3 / 85.4 |
| GRPO 3b_full_evqa_append (append) | 68.0 / 93.0 | 47.5 / 84.9 | 10.4 / 50.5 | 52.2 / 100.0 | 49.3 / 88.6 |
| GRPO 3b_full_evqa_append_b04 (replace) | 63.3 / 89.7 | 48.2 / 84.0 | 8.4 / 42.5 | 16.5 / 87.5 | 51.4 / 85.7 |
| GRPO 3b_full_evqa_append_b04 (append) | 67.8 / 92.9 | 48.2 / 84.1 | 11.7 / 56.5 | 17.1 / 93.2 | 53.0 / 87.8 |
| GRPO 3b_full_evqa_append_b04_seed1 (replace) | 64.7 / 90.8 | 48.6 / 84.5 | 9.6 / 51.5 | 34.4 / 95.5 | 52.6 / 84.3 |
| GRPO 3b_full_evqa_append_b04_seed1 (append) | 68.1 / 92.6 | 48.3 / 83.3 | 11.5 / 54.5 | 30.9 / 98.9 | 56.1 / 84.5 |
| GRPO 3b_full_evqa_append_seed1 (replace) | 57.3 / 86.4 | 38.8 / 75.8 | 2.4 / 25.0 | 45.2 / 85.2 | 34.0 / 76.6 |
| GRPO 3b_full_evqa_append_seed1 (append) | 67.1 / 92.9 | 48.1 / 84.3 | 10.4 / 54.0 | 63.3 / 100.0 | 48.9 / 88.1 |
| GRPO 3b_full_evqa_floor_b04 (replace) | 61.9 / 89.5 | 49.5 / 85.3 | 6.4 / 38.5 | 16.4 / 70.5 | 42.0 / 73.2 |
| GRPO 3b_full_evqa_floor_b04 (append) | 66.6 / 92.7 | 48.9 / 84.6 | 10.7 / 56.5 | 25.4 / 97.7 | 49.0 / 89.1 |
| GRPO 3b_full_evqa_floor_b04_seed1 (replace) | 64.5 / 91.5 | 48.8 / 85.3 | 9.6 / 46.0 | 17.8 / 81.8 | 47.1 / 87.3 |
| GRPO 3b_full_evqa_floor_b04_seed1 (append) | 67.2 / 92.9 | 48.4 / 84.1 | 11.9 / 55.5 | 20.4 / 95.5 | 49.4 / 88.3 |
| GRPO 3b_full_evqa_noans_b04 (replace) | 59.1 / 89.5 | 49.4 / 84.9 | 10.8 / 51.5 | 17.9 / 77.3 | 48.9 / 87.6 |
| GRPO 3b_full_evqa_noans_b04 (append) | 66.4 / 94.0 | 49.5 / 85.2 | 12.3 / 55.0 | 24.8 / 95.5 | 50.7 / 88.5 |
| GRPO 3b_full_evqa_noans_b04_seed1 (replace) | 55.6 / 84.0 | 46.9 / 83.2 | 4.0 / 24.0 | 23.3 / 84.1 | 47.9 / 85.3 |
| GRPO 3b_full_evqa_noans_b04_seed1 (append) | 67.1 / 92.7 | 47.5 / 84.7 | 11.9 / 55.0 | 30.9 / 96.6 | 49.6 / 87.2 |
| GRPO 3b_full_evqa_seed1 (replace) | 62.6 / 90.3 | 48.7 / 84.9 | 7.1 / 51.0 | 38.4 / 93.2 | 50.9 / 86.9 |
| GRPO 3b_full_evqa_seed1 (append) | 67.7 / 92.4 | 49.1 / 84.8 | 10.1 / 55.0 | 38.6 / 97.7 | 53.9 / 87.9 |
| GRPO 3b_full_evqa_seed1_5090 (replace) | 62.7 / 90.3 | 48.2 / 84.6 | 8.0 / 49.0 | 38.1 / 93.2 | 47.8 / 83.1 |
| GRPO 3b_full_evqa_seed1_5090 (append) | 67.5 / 92.5 | 48.8 / 84.8 | 11.9 / 57.0 | 40.3 / 93.2 | 51.5 / 86.0 |
| GRPO 3b_full_evqa_titlesec_b04 (replace) | 63.7 / 90.8 | 47.2 / 83.6 | 8.4 / 44.5 | 26.6 / 89.8 | 50.6 / 89.0 |
| GRPO 3b_full_evqa_titlesec_b04 (append) | 68.4 / 93.1 | 47.1 / 84.2 | 12.0 / 55.5 | 23.4 / 93.2 | 52.0 / 89.4 |
| GRPO 3b_full_evqa_titlesec_b04_s600 (replace) | 63.2 / 90.1 | 46.9 / 83.5 | 8.0 / 45.0 | 34.0 / 94.3 | 52.1 / 87.4 |
| GRPO 3b_full_evqa_titlesec_b04_s600 (append) | 68.1 / 93.2 | 47.7 / 84.2 | 11.0 / 53.5 | 30.5 / 96.6 | 55.1 / 88.9 |
| GRPO 3b_full_evqa_titlesec_b04_s600_seed1 (replace) | 62.6 / 89.5 | 45.9 / 83.0 | 7.3 / 51.5 | 34.9 / 92.0 | 49.1 / 84.4 |
| GRPO 3b_full_evqa_titlesec_b04_s600_seed1 (append) | 67.5 / 93.0 | 47.9 / 83.8 | 10.2 / 55.0 | 36.0 / 97.7 | 51.3 / 84.5 |
| GRPO 3b_full_evqa_titlesec_b04_seed1 (replace) | 65.2 / 91.6 | 48.9 / 83.4 | 10.2 / 51.0 | 29.5 / 98.9 | 52.7 / 87.6 |
| GRPO 3b_full_evqa_titlesec_b04_seed1 (append) | 68.4 / 92.6 | 47.7 / 83.0 | 11.9 / 55.0 | 29.2 / 98.9 | 55.3 / 89.6 |
| GRPO 3b_full_len (replace) | 65.2 / 92.0 | 47.6 / 82.6 | 9.6 / 43.0 | 44.6 / 93.2 | 48.7 / 87.7 |
| GRPO 3b_full_len200 (replace) | 64.7 / 90.8 | 48.6 / 83.9 | 8.1 / 44.0 | 52.0 / 92.0 | 45.9 / 84.8 |
| GRPO 3b_full_len_lr5e-6 (replace) | 62.2 / 89.9 | 47.7 / 83.9 | 8.9 / 51.5 | 63.4 / 100.0 | 50.0 / 88.1 |
| GRPO 3b_full_len_lr5e-6 (append) | 66.2 / 92.4 | 49.4 / 85.5 | 11.9 / 54.0 | 67.1 / 100.0 | 52.6 / 91.6 |
| GRPO 3b_full_mix_titlesec_b04 (replace) | 63.4 / 90.4 | 49.9 / 85.2 | 5.6 / 37.0 | 30.3 / 92.0 | 50.7 / 84.5 |
| GRPO 3b_full_mix_titlesec_b04 (append) | 68.0 / 93.2 | 49.4 / 85.0 | 10.8 / 58.0 | 28.3 / 96.6 | 51.4 / 85.7 |
| GRPO 3b_full_mix_titlesec_b04_seed1 (replace) | 64.6 / 91.6 | 49.6 / 84.9 | 6.6 / 41.0 | 28.2 / 88.6 | 49.8 / 83.5 |
| GRPO 3b_full_mix_titlesec_b04_seed1 (append) | 67.5 / 93.1 | 49.0 / 85.1 | 10.8 / 54.0 | 30.0 / 97.7 | 52.5 / 87.9 |
| GRPO 3b_full_r8b (replace) | 65.4 / 90.6 | 49.2 / 82.4 | 7.4 / 41.5 | 20.4 / 65.9 | 51.1 / 82.2 |
| GRPO 3b_full_r8b (append) | 67.6 / 93.2 | 50.2 / 83.6 | 11.8 / 56.0 | 32.8 / 96.6 | 51.1 / 83.9 |
| GRPO 3b_full_retr (replace) | 62.8 / 91.0 | 47.6 / 82.5 | 8.0 / 43.0 | 31.7 / 75.0 | 51.4 / 90.5 |
| GRPO 3b_full_retr_5090 (replace) | 62.2 / 90.7 | 47.3 / 82.5 | 8.1 / 41.0 | 22.8 / 62.5 | 48.1 / 87.3 |
| GRPO 3b_full_retr_5090 (append) | 67.9 / 93.6 | 48.8 / 84.1 | 12.5 / 52.5 | 38.9 / 98.9 | 52.1 / 88.8 |
| GRPO 3b_full_seed1 (replace) | 67.5 / 92.4 | 47.9 / 85.5 | 7.9 / 41.5 | 32.0 / 95.5 | 50.9 / 89.2 |
| GRPO 3b_full_seed1 (append) | 69.3 / 93.6 | 48.0 / 85.4 | 11.6 / 56.0 | 28.5 / 97.7 | 54.5 / 91.4 |
| GRPO 3b_full_seed1_5090 (replace) | 66.0 / 92.3 | 49.1 / 84.5 | 8.1 / 39.5 | 31.4 / 94.3 | 51.9 / 87.6 |
| GRPO 3b_full_seed1_5090 (append) | 68.2 / 93.5 | 48.7 / 84.8 | 11.3 / 55.0 | 29.2 / 96.6 | 54.0 / 88.2 |
| GRPO 3b_len (replace) | 67.1 / 93.2 | 49.4 / 84.7 | 9.8 / 50.5 | 57.3 / 96.6 | 53.3 / 88.1 |
| GRPO 3b_len (append) | 68.0 / 94.0 | 49.9 / 84.5 | 10.5 / 54.5 | 52.2 / 96.6 | 53.6 / 89.8 |
| GRPO 3b_len600 (replace) | 63.7 / 91.2 | 48.8 / 83.9 | 10.5 / 53.0 | 37.3 / 90.9 | 49.2 / 85.2 |
| GRPO 3b_len600 (append) | 66.9 / 93.1 | 49.7 / 84.9 | 11.0 / 54.5 | 41.1 / 100.0 | 51.4 / 90.4 |
| GRPO 3b_len_seed1 (replace) | 63.5 / 91.7 | 47.9 / 83.5 | 10.1 / 49.0 | 37.9 / 81.8 | 50.8 / 86.9 |
| GRPO 3b_len_seed1 (append) | 67.3 / 93.5 | 49.4 / 85.8 | 12.7 / 53.5 | 41.9 / 100.0 | 52.7 / 89.8 |
| GRPO 3b_len_sol (replace) | 62.4 / 90.0 | 48.3 / 83.8 | 9.8 / 52.0 | 31.3 / 78.4 | 52.5 / 87.9 |
| GRPO 3b_len_sol (append) | 66.5 / 93.2 | 49.9 / 85.7 | 11.7 / 54.5 | 42.4 / 97.7 | 55.3 / 90.0 |
| GRPO 3b_lr2e-5 (replace) | 66.6 / 91.8 | 49.6 / 86.2 | 8.2 / 46.0 | 28.6 / 87.5 | 50.6 / 86.5 |
| GRPO 3b_lr2e-5 (append) | 69.3 / 93.7 | 49.0 / 85.1 | 11.3 / 55.0 | 28.4 / 94.3 | 52.4 / 87.5 |
| GRPO 7b_full_lr3e-6_s600 (replace) | 70.3 / 93.3 | 52.4 / 86.7 | 10.1 / 50.5 | 55.7 / 97.7 | 54.2 / 90.8 |
| GRPO 7b_full_lr3e-6_s600 (append) | 70.9 / 93.9 | 50.7 / 84.9 | 10.8 / 53.5 | 49.6 / 98.9 | 57.2 / 90.0 |
| GRPO 7b_full_lr3e-6_s600_seed1 (replace) | 68.9 / 93.3 | 51.6 / 86.0 | 8.4 / 54.0 | 49.4 / 95.5 | 48.5 / 90.0 |
| GRPO 7b_full_lr3e-6_s600_seed1 (append) | 70.2 / 93.9 | 50.8 / 85.8 | 10.5 / 53.0 | 43.0 / 100.0 | 51.3 / 90.0 |
| GRPO 7b_full_mix_titlesec_b04 (replace) | 68.5 / 93.3 | 51.8 / 86.0 | 8.5 / 55.0 | 56.1 / 100.0 | 52.2 / 90.0 |
| GRPO 7b_full_mix_titlesec_b04 (append) | 70.4 / 93.9 | 49.3 / 84.3 | 9.7 / 55.5 | 42.0 / 98.9 | 53.7 / 90.0 |
| GRPO 7b_full_mix_titlesec_b04_seed1 (replace) | 70.4 / 94.3 | 51.9 / 85.3 | 8.9 / 55.5 | 55.9 / 100.0 | 50.5 / 90.6 |
| GRPO 7b_full_mix_titlesec_b04_seed1 (append) | 71.1 / 95.0 | 49.1 / 83.9 | 10.9 / 52.0 | 43.5 / 97.7 | 52.4 / 90.6 |
| GRPO 7b_full_se_cap1024 (replace) | 70.2 / 93.2 | 51.0 / 86.0 | 8.3 / 55.0 | 58.8 / 100.0 | 54.8 / 88.1 |
| GRPO 7b_full_se_cap1024 (append) | 70.5 / 93.8 | 48.5 / 84.5 | 9.0 / 54.0 | 52.2 / 100.0 | 56.0 / 88.1 |
| GRPO 7b_full_se_cap1024_seed1 (replace) | 68.8 / 93.0 | 51.7 / 86.5 | 8.8 / 54.5 | 63.7 / 98.9 | 51.3 / 91.1 |
| GRPO 7b_full_se_cap1024_seed1 (append) | 70.1 / 94.0 | 49.4 / 85.3 | 9.3 / 55.5 | 53.6 / 98.9 | 54.0 / 91.1 |
| GRPO 7b_full_se_len300 (replace) | 68.4 / 93.7 | 51.5 / 87.7 | 8.5 / 52.5 | 48.2 / 96.6 | 51.9 / 88.9 |
| GRPO 7b_full_se_len300 (append) | 69.4 / 94.4 | 50.6 / 86.4 | 9.5 / 54.5 | 43.2 / 100.0 | 53.1 / 89.2 |
| GRPO 7b_full_se_len300_seed1 (replace) | 70.4 / 93.7 | 51.4 / 86.0 | 8.0 / 51.5 | 53.4 / 100.0 | 53.1 / 88.8 |
| GRPO 7b_full_se_len300_seed1 (append) | 70.8 / 94.2 | 51.4 / 86.2 | 10.6 / 57.5 | 46.7 / 98.9 | 53.9 / 91.2 |
| VGPO TRL vgpo_trl_sol_full (replace) | 58.4 / 87.0 | 46.4 / 82.5 | 7.0 / 35.5 | 25.0 / 73.9 | 52.8 / 89.3 |
| VGPO TRL vgpo_trl_sol_seed1 (replace) | 60.3 / 88.6 | 47.0 / 83.7 | 9.2 / 49.5 | 26.5 / 71.6 | 49.6 / 85.2 |

Paper reference (MRMR Appendix F.3, Tables 9-10): nDCG@10 of two multimodal retrievers over raw images (no captions), original query vs. rewrite *replacing* it; knowledge/theorem only, means of the four category groups printed there.

| paper: retriever / query | knowledge | theorem |
|---|---:|---:|
| GME-Qwen2-VL / original | 46.7 | 35.0 |
| GME-Qwen2-VL / Qwen2-VL-2B | 57.0 | 35.0 |
| GME-Qwen2-VL / Qwen2.5-VL-72B | 72.0 | 39.5 |
| Ops-MM-Embedding / original | 67.4 | 37.4 |
| Ops-MM-Embedding / Qwen2-VL-2B | 62.0 | 35.0 |
| Ops-MM-Embedding / Qwen2.5-VL-72B | 68.5 | 40.1 |

Per-category and per-query numbers: `results/<captioner>/<subset>/<retriever>/metrics.json`, `results/rewrites/<rewriter>/eval-<mode>/<subset>/<retriever>/metrics.json`, `results/grpo/<run>/rewrites/merged/eval-<mode>/<subset>/<retriever>/metrics.json`, and `results/vgpo/trl/<run>/rewrites/merged/eval-<mode>/<subset>/<retriever>/metrics.json`. Logs: `logs/`.
