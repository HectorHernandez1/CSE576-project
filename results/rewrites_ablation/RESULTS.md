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
| BM25 (captions) | pending | pending | pending | pending | pending |
| Qwen3-Embedding-0.6B | pending | pending | pending | pending | pending |
| Qwen3-Embedding-4B | pending | pending | pending | pending | pending |
| Qwen3-Embedding-8B | pending | pending | pending | pending | pending |
| paper: Qwen3-Embedding-8B (no rewrite, reference) | ~68.0 | ~47.3 | ~12.0 | ~67.8 | ~54.2 |

### v1_keep_specifics / Qwen2.5-VL-3B (replace)

| retriever | knowledge | theorem | negation | design | traffic |
|---|---:|---:|---:|---:|---:|
| BM25 (captions) | pending | pending | pending | pending | pending |
| Qwen3-Embedding-0.6B | pending | pending | pending | pending | pending |
| Qwen3-Embedding-4B | pending | pending | pending | pending | pending |
| Qwen3-Embedding-8B | pending | pending | pending | pending | pending |
| paper: Qwen3-Embedding-8B (no rewrite, reference) | ~68.0 | ~47.3 | ~12.0 | ~67.8 | ~54.2 |

### v1_keep_specifics / Qwen2.5-VL-7B (replace)

| retriever | knowledge | theorem | negation | design | traffic |
|---|---:|---:|---:|---:|---:|
| BM25 (captions) | pending | pending | pending | pending | pending |
| Qwen3-Embedding-0.6B | pending | pending | pending | pending | pending |
| Qwen3-Embedding-4B | pending | pending | pending | pending | pending |
| Qwen3-Embedding-8B | pending | pending | pending | pending | pending |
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
| traffic | v0, Qwen2.5-VL-7B, Qwen3-Embedding-8B | 54.4 / 92.0 | Qwen3-Embedding-8B | 56.9 / 93.6 |

| subset | best (prompt, rewriter, retriever), append | nDCG@10 / R@100 | best no-rewrite retriever | nDCG@10 / R@100 |
|---|---|---:|---|---:|
| knowledge | v0, Qwen2.5-VL-7B, Qwen3-Embedding-8B | 70.9 / 94.2 | Qwen3-Embedding-4B | 64.8 / 91.3 |
| theorem | v0, Qwen2.5-VL-7B, Qwen3-Embedding-8B | 49.0 / 84.9 | Qwen3-Embedding-8B | 48.2 / 83.7 |
| negation | v0, Qwen2.5-VL-3B, Qwen3-Embedding-8B | 11.1 / 57.0 | Qwen3-Embedding-8B | 11.1 / 53.5 |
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
| BM25 (captions) | pending | pending | pending | pending | pending |
| Qwen3-Embedding-0.6B | pending | pending | pending | pending | pending |
| Qwen3-Embedding-4B | pending | pending | pending | pending | pending |
| Qwen3-Embedding-8B | pending | pending | pending | pending | pending |
| paper: Qwen3-Embedding-8B (no rewrite, reference) | ~68.0 | ~47.3 | ~12.0 | ~67.8 | ~54.2 |

### v1_keep_specifics / Qwen2.5-VL-3B (append)

| retriever | knowledge | theorem | negation | design | traffic |
|---|---:|---:|---:|---:|---:|
| BM25 (captions) | pending | pending | pending | pending | pending |
| Qwen3-Embedding-0.6B | pending | pending | pending | pending | pending |
| Qwen3-Embedding-4B | pending | pending | pending | pending | pending |
| Qwen3-Embedding-8B | pending | pending | pending | pending | pending |
| paper: Qwen3-Embedding-8B (no rewrite, reference) | ~68.0 | ~47.3 | ~12.0 | ~67.8 | ~54.2 |

### v1_keep_specifics / Qwen2.5-VL-7B (append)

| retriever | knowledge | theorem | negation | design | traffic |
|---|---:|---:|---:|---:|---:|
| BM25 (captions) | pending | pending | pending | pending | pending |
| Qwen3-Embedding-0.6B | pending | pending | pending | pending | pending |
| Qwen3-Embedding-4B | pending | pending | pending | pending | pending |
| Qwen3-Embedding-8B | pending | pending | pending | pending | pending |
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
