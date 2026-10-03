# Prompt ablation for prompted-VLM query rewriting (Oct 2, 2026)

Three prompts (see `PROMPTS.md`): **v0** = BRIGHT's three steps (control, the row-2 baseline in the README; its rewrites are the ones in `results/rewrites/`), **v1_keep_specifics** = v0 plus "keep every number, name, measurement, and technical term from the original query verbatim", **v2_no_guessing** = v0 with step (3) replaced by "draft the answer only if confident; otherwise do not guess a name or fact, list the concepts, terms and entities a relevant document would contain". Three rewriters (Qwen2-VL-2B, Qwen2.5-VL-3B, Qwen2.5-VL-7B, greedy, 1,024 new tokens, full-resolution query images), four retrievers over the same Qwen2-VL-2B caption index (BM25, Qwen3-Embedding-0.6B / 4B / 8B). Cells are nDCG@10 / Recall@100 (x100), top-100 candidates. **Replace** mode (the rewrite is the query, the paper's setting) is the main result; **append** mode (original text + query-image captions, then the rewrite) is in the appendix. Metrics: `results/rewrites_ablation/<variant>/<rewriter>/eval-<mode>/<subset>/<retriever>/metrics.json` (v0's 4B and BM25 are in `results/rewrites/<rewriter>/eval-<mode>/`). Rewrites: `results/rewrites_ablation/<variant>/<rewriter>/<subset>.jsonl`.

## Control: no rewrite (original query + captions, README stage-2 table)

| retriever | knowledge | theorem | negation | design | traffic |
|---|---:|---:|---:|---:|---:|
| BM25 (captions) | 35.4 / 70.8 | 20.7 / 49.5 | 8.8 / 48.5 | 18.7 / 80.7 | 15.3 / 61.6 |
| Qwen3-Embedding-0.6B | 54.7 / 85.8 | 39.5 / 74.4 | 7.7 / 55.0 | 57.7 / 100.0 | 44.0 / 84.4 |
| Qwen3-Embedding-4B | 64.8 / 91.3 | 43.5 / 77.5 | 7.4 / 50.0 | 61.9 / 100.0 | 46.6 / 93.6 |
| Qwen3-Embedding-8B | 63.4 / 91.8 | 48.2 / 83.7 | 11.1 / 53.5 | 71.3 / 100.0 | 56.9 / 93.6 |
| paper: Qwen3-Embedding-8B (no rewrite, reference) | ~68.0 | ~47.3 | ~12.0 | ~67.8 | ~54.2 |

## Replace mode (main result)

### v0 / Qwen2-VL-2B (replace)

| retriever | knowledge | theorem | negation | design | traffic |
|---|---:|---:|---:|---:|---:|
| BM25 (captions) | 50.2 / 79.0 | 27.7 / 58.5 | 6.5 / 42.5 | 25.7 / 79.5 | 33.6 / 73.3 |
| Qwen3-Embedding-0.6B | 56.5 / 85.1 | 38.0 / 73.3 | 7.1 / 50.5 | 37.4 / 93.2 | 37.0 / 86.2 |
| Qwen3-Embedding-4B | 60.2 / 88.3 | 42.0 / 76.8 | 5.7 / 49.5 | 31.7 / 88.6 | 41.6 / 89.3 |
| Qwen3-Embedding-8B | 61.5 / 89.3 | 44.8 / 82.7 | 8.4 / 51.0 | 31.8 / 88.6 | 44.7 / 87.5 |
| paper: Qwen3-Embedding-8B (no rewrite, reference) | ~68.0 | ~47.3 | ~12.0 | ~67.8 | ~54.2 |

### v0 / Qwen2.5-VL-3B (replace)

| retriever | knowledge | theorem | negation | design | traffic |
|---|---:|---:|---:|---:|---:|
| BM25 (captions) | 52.6 / 79.7 | 30.2 / 63.3 | 2.7 / 24.0 | 14.6 / 56.8 | 37.4 / 79.2 |
| Qwen3-Embedding-0.6B | 59.2 / 85.1 | 41.0 / 76.0 | 4.6 / 33.0 | 29.4 / 93.2 | 40.1 / 85.8 |
| Qwen3-Embedding-4B | 64.1 / 88.6 | 44.7 / 80.3 | 3.1 / 32.0 | 21.9 / 93.2 | 46.5 / 86.7 |
| Qwen3-Embedding-8B | 64.4 / 90.5 | 49.8 / 84.4 | 5.3 / 37.0 | 15.2 / 90.9 | 50.1 / 86.0 |
| paper: Qwen3-Embedding-8B (no rewrite, reference) | ~68.0 | ~47.3 | ~12.0 | ~67.8 | ~54.2 |

### v0 / Qwen2.5-VL-7B (replace)

| retriever | knowledge | theorem | negation | design | traffic |
|---|---:|---:|---:|---:|---:|
| BM25 (captions) | 61.4 / 87.8 | 31.3 / 65.0 | 6.9 / 44.0 | 41.0 / 92.0 | 33.2 / 78.9 |
| Qwen3-Embedding-0.6B | 65.8 / 90.9 | 42.9 / 77.6 | 7.5 / 49.5 | 67.9 / 100.0 | 45.4 / 89.2 |
| Qwen3-Embedding-4B | 69.2 / 92.5 | 46.0 / 80.9 | 6.3 / 52.5 | 58.8 / 100.0 | 52.0 / 92.4 |
| Qwen3-Embedding-8B | 69.6 / 94.4 | 51.4 / 85.3 | 9.4 / 49.0 | 55.2 / 100.0 | 54.4 / 92.0 |
| paper: Qwen3-Embedding-8B (no rewrite, reference) | ~68.0 | ~47.3 | ~12.0 | ~67.8 | ~54.2 |

### v1_keep_specifics / Qwen2-VL-2B (replace)

| retriever | knowledge | theorem | negation | design | traffic |
|---|---:|---:|---:|---:|---:|
| BM25 (captions) | 43.5 / 72.6 | 27.2 / 59.3 | 2.2 / 22.5 | 22.5 / 73.9 | 28.7 / 71.8 |
| Qwen3-Embedding-0.6B | 53.1 / 81.3 | 37.3 / 72.9 | 2.9 / 29.5 | 47.9 / 90.9 | 39.3 / 84.0 |
| Qwen3-Embedding-4B | 57.9 / 86.0 | 40.0 / 76.9 | 2.8 / 30.5 | 42.0 / 92.0 | 44.5 / 88.5 |
| Qwen3-Embedding-8B | 58.5 / 87.5 | 43.6 / 81.5 | 4.1 / 32.0 | 42.6 / 92.0 | 46.3 / 87.0 |
| paper: Qwen3-Embedding-8B (no rewrite, reference) | ~68.0 | ~47.3 | ~12.0 | ~67.8 | ~54.2 |

### v1_keep_specifics / Qwen2.5-VL-3B (replace)

| retriever | knowledge | theorem | negation | design | traffic |
|---|---:|---:|---:|---:|---:|
| BM25 (captions) | 52.4 / 81.1 | 30.8 / 64.6 | 4.0 / 31.0 | 20.9 / 68.2 | 33.6 / 76.2 |
| Qwen3-Embedding-0.6B | 58.6 / 86.0 | 41.0 / 76.4 | 5.5 / 39.0 | 34.2 / 85.2 | 39.1 / 82.1 |
| Qwen3-Embedding-4B | 64.3 / 89.2 | 44.5 / 80.3 | 3.2 / 34.0 | 26.1 / 84.1 | 43.9 / 85.2 |
| Qwen3-Embedding-8B | 65.1 / 91.7 | 48.3 / 85.4 | 5.3 / 39.5 | 26.2 / 83.0 | 48.7 / 81.0 |
| paper: Qwen3-Embedding-8B (no rewrite, reference) | ~68.0 | ~47.3 | ~12.0 | ~67.8 | ~54.2 |

### v1_keep_specifics / Qwen2.5-VL-7B (replace)

| retriever | knowledge | theorem | negation | design | traffic |
|---|---:|---:|---:|---:|---:|
| BM25 (captions) | 58.4 / 86.2 | 31.2 / 65.5 | 7.2 / 47.5 | 43.8 / 94.3 | 35.4 / 76.8 |
| Qwen3-Embedding-0.6B | 64.7 / 90.6 | 42.5 / 77.1 | 7.7 / 53.0 | 64.8 / 100.0 | 47.1 / 86.6 |
| Qwen3-Embedding-4B | 68.3 / 92.3 | 46.2 / 81.4 | 5.7 / 49.5 | 64.0 / 100.0 | 51.8 / 91.9 |
| Qwen3-Embedding-8B | 69.3 / 93.7 | 50.2 / 85.5 | 9.1 / 55.5 | 62.2 / 98.9 | 54.9 / 88.4 |
| paper: Qwen3-Embedding-8B (no rewrite, reference) | ~68.0 | ~47.3 | ~12.0 | ~67.8 | ~54.2 |

### v2_no_guessing / Qwen2-VL-2B (replace)

| retriever | knowledge | theorem | negation | design | traffic |
|---|---:|---:|---:|---:|---:|
| BM25 (captions) | pending | pending | pending | pending | pending |
| Qwen3-Embedding-0.6B | pending | pending | pending | pending | pending |
| Qwen3-Embedding-4B | pending | pending | pending | pending | pending |
| Qwen3-Embedding-8B | pending | pending | pending | pending | pending |
| paper: Qwen3-Embedding-8B (no rewrite, reference) | ~68.0 | ~47.3 | ~12.0 | ~67.8 | ~54.2 |

### v2_no_guessing / Qwen2.5-VL-3B (replace)

| retriever | knowledge | theorem | negation | design | traffic |
|---|---:|---:|---:|---:|---:|
| BM25 (captions) | pending | pending | pending | pending | pending |
| Qwen3-Embedding-0.6B | pending | pending | pending | pending | pending |
| Qwen3-Embedding-4B | pending | pending | pending | pending | pending |
| Qwen3-Embedding-8B | pending | pending | pending | pending | pending |
| paper: Qwen3-Embedding-8B (no rewrite, reference) | ~68.0 | ~47.3 | ~12.0 | ~67.8 | ~54.2 |

### v2_no_guessing / Qwen2.5-VL-7B (replace)

| retriever | knowledge | theorem | negation | design | traffic |
|---|---:|---:|---:|---:|---:|
| BM25 (captions) | pending | pending | pending | pending | pending |
| Qwen3-Embedding-0.6B | pending | pending | pending | pending | pending |
| Qwen3-Embedding-4B | pending | pending | pending | pending | pending |
| Qwen3-Embedding-8B | pending | pending | pending | pending | pending |
| paper: Qwen3-Embedding-8B (no rewrite, reference) | ~68.0 | ~47.3 | ~12.0 | ~67.8 | ~54.2 |

## Findings

(findings pending: the driver is still running)

### Change vs v0 (same rewriter and retriever, replace mode)

| v1_keep_specifics minus v0, nDCG@10 (replace) | knowledge | theorem | negation | design | traffic |
|---|---:|---:|---:|---:|---:|
| Qwen2-VL-2B / BM25 (captions) | -6.7 | -0.4 | -4.4 | -3.1 | -5.0 |
| Qwen2-VL-2B / Qwen3-Embedding-0.6B | -3.4 | -0.7 | -4.2 | +10.4 | +2.3 |
| Qwen2-VL-2B / Qwen3-Embedding-4B | -2.3 | -2.0 | -2.9 | +10.3 | +2.9 |
| Qwen2-VL-2B / Qwen3-Embedding-8B | -3.1 | -1.2 | -4.3 | +10.8 | +1.6 |
| Qwen2.5-VL-3B / BM25 (captions) | -0.2 | +0.6 | +1.3 | +6.3 | -3.7 |
| Qwen2.5-VL-3B / Qwen3-Embedding-0.6B | -0.6 | +0.1 | +0.8 | +4.8 | -1.1 |
| Qwen2.5-VL-3B / Qwen3-Embedding-4B | +0.2 | -0.1 | +0.1 | +4.1 | -2.6 |
| Qwen2.5-VL-3B / Qwen3-Embedding-8B | +0.7 | -1.5 | +0.0 | +11.0 | -1.4 |
| Qwen2.5-VL-7B / BM25 (captions) | -3.1 | -0.1 | +0.3 | +2.8 | +2.2 |
| Qwen2.5-VL-7B / Qwen3-Embedding-0.6B | -1.1 | -0.4 | +0.2 | -3.1 | +1.8 |
| Qwen2.5-VL-7B / Qwen3-Embedding-4B | -0.9 | +0.2 | -0.7 | +5.2 | -0.2 |
| Qwen2.5-VL-7B / Qwen3-Embedding-8B | -0.3 | -1.2 | -0.4 | +7.0 | +0.5 |

| v2_no_guessing minus v0, nDCG@10 (replace) | knowledge | theorem | negation | design | traffic |
|---|---:|---:|---:|---:|---:|
| Qwen2-VL-2B / BM25 (captions) | pending | pending | pending | pending | pending |
| Qwen2-VL-2B / Qwen3-Embedding-0.6B | pending | pending | pending | pending | pending |
| Qwen2-VL-2B / Qwen3-Embedding-4B | pending | pending | pending | pending | pending |
| Qwen2-VL-2B / Qwen3-Embedding-8B | pending | pending | pending | pending | pending |
| Qwen2.5-VL-3B / BM25 (captions) | pending | pending | pending | pending | pending |
| Qwen2.5-VL-3B / Qwen3-Embedding-0.6B | pending | pending | pending | pending | pending |
| Qwen2.5-VL-3B / Qwen3-Embedding-4B | pending | pending | pending | pending | pending |
| Qwen2.5-VL-3B / Qwen3-Embedding-8B | pending | pending | pending | pending | pending |
| Qwen2.5-VL-7B / BM25 (captions) | pending | pending | pending | pending | pending |
| Qwen2.5-VL-7B / Qwen3-Embedding-0.6B | pending | pending | pending | pending | pending |
| Qwen2.5-VL-7B / Qwen3-Embedding-4B | pending | pending | pending | pending | pending |
| Qwen2.5-VL-7B / Qwen3-Embedding-8B | pending | pending | pending | pending | pending |

### Best (prompt, rewriter, retriever) per subset

| subset | best (prompt, rewriter, retriever), replace | nDCG@10 / R@100 | best no-rewrite retriever | nDCG@10 / R@100 |
|---|---|---:|---|---:|
| knowledge | v0, Qwen2.5-VL-7B, Qwen3-Embedding-8B | 69.6 / 94.4 | Qwen3-Embedding-4B | 64.8 / 91.3 |
| theorem | v0, Qwen2.5-VL-7B, Qwen3-Embedding-8B | 51.4 / 85.3 | Qwen3-Embedding-8B | 48.2 / 83.7 |
| negation | v0, Qwen2.5-VL-7B, Qwen3-Embedding-8B | 9.4 / 49.0 | Qwen3-Embedding-8B | 11.1 / 53.5 |
| design | v0, Qwen2.5-VL-7B, Qwen3-Embedding-0.6B | 67.9 / 100.0 | Qwen3-Embedding-8B | 71.3 / 100.0 |
| traffic | v1_keep_specifics, Qwen2.5-VL-7B, Qwen3-Embedding-8B | 54.9 / 88.4 | Qwen3-Embedding-8B | 56.9 / 93.6 |

| subset | best (prompt, rewriter, retriever), append | nDCG@10 / R@100 | best no-rewrite retriever | nDCG@10 / R@100 |
|---|---|---:|---|---:|
| knowledge | v0, Qwen2.5-VL-7B, Qwen3-Embedding-8B | 70.9 / 94.2 | Qwen3-Embedding-4B | 64.8 / 91.3 |
| theorem | v1_keep_specifics, Qwen2.5-VL-7B, Qwen3-Embedding-8B | 49.7 / 86.1 | Qwen3-Embedding-8B | 48.2 / 83.7 |
| negation | v1_keep_specifics, Qwen2.5-VL-7B, Qwen3-Embedding-8B | 11.3 / 58.0 | Qwen3-Embedding-8B | 11.1 / 53.5 |
| design | v0, Qwen2.5-VL-7B, Qwen3-Embedding-0.6B | 65.6 / 100.0 | Qwen3-Embedding-8B | 71.3 / 100.0 |
| traffic | v0, Qwen2.5-VL-7B, Qwen3-Embedding-8B | 56.2 / 91.2 | Qwen3-Embedding-8B | 56.9 / 93.6 |

## Appendix: append mode

### v0 / Qwen2-VL-2B (append)

| retriever | knowledge | theorem | negation | design | traffic |
|---|---:|---:|---:|---:|---:|
| BM25 (captions) | 51.0 / 82.2 | 27.8 / 59.4 | 8.6 / 51.5 | 27.0 / 86.4 | 34.2 / 76.4 |
| Qwen3-Embedding-0.6B | 60.7 / 89.0 | 40.0 / 73.9 | 8.1 / 54.0 | 43.4 / 100.0 | 42.3 / 86.5 |
| Qwen3-Embedding-4B | 63.9 / 91.1 | 42.7 / 77.4 | 7.8 / 49.0 | 32.6 / 98.9 | 44.0 / 90.5 |
| Qwen3-Embedding-8B | 65.1 / 92.0 | 46.4 / 83.9 | 11.0 / 53.5 | 31.6 / 97.7 | 46.5 / 87.8 |
| paper: Qwen3-Embedding-8B (no rewrite, reference) | ~68.0 | ~47.3 | ~12.0 | ~67.8 | ~54.2 |

### v0 / Qwen2.5-VL-3B (append)

| retriever | knowledge | theorem | negation | design | traffic |
|---|---:|---:|---:|---:|---:|
| BM25 (captions) | 54.2 / 83.6 | 30.2 / 63.9 | 8.0 / 49.5 | 19.7 / 83.0 | 36.6 / 78.3 |
| Qwen3-Embedding-0.6B | 63.0 / 88.6 | 41.5 / 78.5 | 8.2 / 52.0 | 44.6 / 100.0 | 44.2 / 87.5 |
| Qwen3-Embedding-4B | 67.2 / 90.9 | 45.3 / 80.7 | 7.7 / 51.0 | 18.6 / 100.0 | 51.2 / 88.5 |
| Qwen3-Embedding-8B | 68.5 / 92.8 | 48.2 / 84.6 | 11.1 / 57.0 | 13.3 / 93.2 | 53.8 / 88.5 |
| paper: Qwen3-Embedding-8B (no rewrite, reference) | ~68.0 | ~47.3 | ~12.0 | ~67.8 | ~54.2 |

### v0 / Qwen2.5-VL-7B (append)

| retriever | knowledge | theorem | negation | design | traffic |
|---|---:|---:|---:|---:|---:|
| BM25 (captions) | 60.8 / 88.2 | 31.2 / 66.5 | 8.9 / 52.0 | 38.2 / 93.2 | 34.8 / 81.2 |
| Qwen3-Embedding-0.6B | 67.2 / 92.0 | 43.2 / 78.7 | 9.1 / 49.5 | 65.6 / 100.0 | 46.5 / 91.4 |
| Qwen3-Embedding-4B | 70.0 / 92.8 | 46.0 / 81.0 | 7.6 / 53.5 | 47.4 / 100.0 | 52.9 / 94.8 |
| Qwen3-Embedding-8B | 70.9 / 94.2 | 49.0 / 84.9 | 10.7 / 52.0 | 45.3 / 100.0 | 56.2 / 91.2 |
| paper: Qwen3-Embedding-8B (no rewrite, reference) | ~68.0 | ~47.3 | ~12.0 | ~67.8 | ~54.2 |

### v1_keep_specifics / Qwen2-VL-2B (append)

| retriever | knowledge | theorem | negation | design | traffic |
|---|---:|---:|---:|---:|---:|
| BM25 (captions) | 47.3 / 79.1 | 27.2 / 59.7 | 8.8 / 49.5 | 21.7 / 83.0 | 29.9 / 73.8 |
| Qwen3-Embedding-0.6B | 60.0 / 89.2 | 38.3 / 75.5 | 7.1 / 54.0 | 55.0 / 100.0 | 46.5 / 87.9 |
| Qwen3-Embedding-4B | 64.4 / 92.0 | 41.5 / 78.6 | 7.4 / 49.5 | 49.1 / 100.0 | 48.2 / 93.1 |
| Qwen3-Embedding-8B | 65.2 / 93.2 | 45.7 / 83.5 | 9.8 / 54.0 | 42.7 / 98.9 | 50.0 / 92.2 |
| paper: Qwen3-Embedding-8B (no rewrite, reference) | ~68.0 | ~47.3 | ~12.0 | ~67.8 | ~54.2 |

### v1_keep_specifics / Qwen2.5-VL-3B (append)

| retriever | knowledge | theorem | negation | design | traffic |
|---|---:|---:|---:|---:|---:|
| BM25 (captions) | 53.4 / 83.6 | 30.8 / 64.9 | 9.1 / 49.0 | 25.6 / 78.4 | 32.8 / 76.4 |
| Qwen3-Embedding-0.6B | 62.7 / 89.4 | 41.5 / 77.1 | 7.9 / 53.0 | 42.7 / 98.9 | 42.9 / 86.5 |
| Qwen3-Embedding-4B | 67.7 / 91.1 | 45.2 / 80.1 | 7.8 / 52.0 | 27.7 / 100.0 | 46.0 / 90.8 |
| Qwen3-Embedding-8B | 68.2 / 93.0 | 48.8 / 85.0 | 10.9 / 59.0 | 23.4 / 95.5 | 52.0 / 86.0 |
| paper: Qwen3-Embedding-8B (no rewrite, reference) | ~68.0 | ~47.3 | ~12.0 | ~67.8 | ~54.2 |

### v1_keep_specifics / Qwen2.5-VL-7B (append)

| retriever | knowledge | theorem | negation | design | traffic |
|---|---:|---:|---:|---:|---:|
| BM25 (captions) | 57.1 / 86.7 | 30.3 / 66.0 | 8.7 / 52.0 | 41.5 / 93.2 | 35.5 / 80.5 |
| Qwen3-Embedding-0.6B | 66.1 / 91.6 | 42.8 / 77.0 | 7.8 / 53.0 | 62.8 / 100.0 | 49.5 / 88.4 |
| Qwen3-Embedding-4B | 69.1 / 93.5 | 45.7 / 80.8 | 6.9 / 52.5 | 57.8 / 100.0 | 52.0 / 93.1 |
| Qwen3-Embedding-8B | 69.8 / 94.2 | 49.7 / 86.1 | 11.3 / 58.0 | 50.3 / 96.6 | 55.8 / 89.4 |
| paper: Qwen3-Embedding-8B (no rewrite, reference) | ~68.0 | ~47.3 | ~12.0 | ~67.8 | ~54.2 |

### v2_no_guessing / Qwen2-VL-2B (append)

| retriever | knowledge | theorem | negation | design | traffic |
|---|---:|---:|---:|---:|---:|
| BM25 (captions) | pending | pending | pending | pending | pending |
| Qwen3-Embedding-0.6B | pending | pending | pending | pending | pending |
| Qwen3-Embedding-4B | pending | pending | pending | pending | pending |
| Qwen3-Embedding-8B | pending | pending | pending | pending | pending |
| paper: Qwen3-Embedding-8B (no rewrite, reference) | ~68.0 | ~47.3 | ~12.0 | ~67.8 | ~54.2 |

### v2_no_guessing / Qwen2.5-VL-3B (append)

| retriever | knowledge | theorem | negation | design | traffic |
|---|---:|---:|---:|---:|---:|
| BM25 (captions) | pending | pending | pending | pending | pending |
| Qwen3-Embedding-0.6B | pending | pending | pending | pending | pending |
| Qwen3-Embedding-4B | pending | pending | pending | pending | pending |
| Qwen3-Embedding-8B | pending | pending | pending | pending | pending |
| paper: Qwen3-Embedding-8B (no rewrite, reference) | ~68.0 | ~47.3 | ~12.0 | ~67.8 | ~54.2 |

### v2_no_guessing / Qwen2.5-VL-7B (append)

| retriever | knowledge | theorem | negation | design | traffic |
|---|---:|---:|---:|---:|---:|
| BM25 (captions) | pending | pending | pending | pending | pending |
| Qwen3-Embedding-0.6B | pending | pending | pending | pending | pending |
| Qwen3-Embedding-4B | pending | pending | pending | pending | pending |
| Qwen3-Embedding-8B | pending | pending | pending | pending | pending |
| paper: Qwen3-Embedding-8B (no rewrite, reference) | ~68.0 | ~47.3 | ~12.0 | ~67.8 | ~54.2 |
