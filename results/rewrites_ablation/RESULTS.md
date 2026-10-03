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
| BM25 (captions) | 45.8 / 76.2 | 27.1 / 57.4 | 8.1 / 47.5 | 28.1 / 75.0 | 30.0 / 67.6 |
| Qwen3-Embedding-0.6B | 56.7 / 86.3 | 38.4 / 73.3 | 8.2 / 50.5 | 55.7 / 98.9 | 40.0 / 88.4 |
| Qwen3-Embedding-4B | 61.8 / 90.4 | 41.9 / 77.5 | 8.0 / 53.0 | 43.5 / 96.6 | 43.5 / 89.4 |
| Qwen3-Embedding-8B | 61.1 / 90.9 | 44.9 / 81.9 | 9.0 / 54.0 | 47.5 / 95.5 | 45.8 / 86.2 |
| paper: Qwen3-Embedding-8B (no rewrite, reference) | ~68.0 | ~47.3 | ~12.0 | ~67.8 | ~54.2 |

### v2_no_guessing / Qwen2.5-VL-3B (replace)

| retriever | knowledge | theorem | negation | design | traffic |
|---|---:|---:|---:|---:|---:|
| BM25 (captions) | 53.6 / 80.9 | 30.9 / 65.9 | 4.2 / 33.5 | 17.4 / 67.0 | 35.6 / 74.8 |
| Qwen3-Embedding-0.6B | 60.6 / 87.4 | 42.1 / 77.1 | 5.0 / 40.5 | 41.3 / 84.1 | 42.3 / 86.9 |
| Qwen3-Embedding-4B | 64.6 / 90.0 | 45.5 / 80.8 | 3.9 / 38.0 | 28.5 / 83.0 | 46.7 / 91.0 |
| Qwen3-Embedding-8B | 64.8 / 91.6 | 49.6 / 85.2 | 6.9 / 42.0 | 22.7 / 81.8 | 51.9 / 89.4 |
| paper: Qwen3-Embedding-8B (no rewrite, reference) | ~68.0 | ~47.3 | ~12.0 | ~67.8 | ~54.2 |

### v2_no_guessing / Qwen2.5-VL-7B (replace)

| retriever | knowledge | theorem | negation | design | traffic |
|---|---:|---:|---:|---:|---:|
| BM25 (captions) | 57.6 / 86.0 | 32.9 / 67.4 | 7.7 / 43.5 | 27.4 / 77.3 | 37.3 / 78.5 |
| Qwen3-Embedding-0.6B | 65.0 / 90.9 | 43.6 / 78.7 | 7.5 / 50.5 | 60.6 / 97.7 | 43.4 / 88.1 |
| Qwen3-Embedding-4B | 68.2 / 92.4 | 46.7 / 82.0 | 7.5 / 55.5 | 43.4 / 97.7 | 49.1 / 92.8 |
| Qwen3-Embedding-8B | 69.0 / 93.5 | 50.8 / 85.8 | 9.6 / 54.0 | 52.6 / 97.7 | 53.4 / 89.3 |
| paper: Qwen3-Embedding-8B (no rewrite, reference) | ~68.0 | ~47.3 | ~12.0 | ~67.8 | ~54.2 |

## Findings

All numbers below are nDCG@10 (x100), replace mode unless stated; "no-rewrite" is the control table at the top.
Timings on the 5090 (Oct 2, 2026): v1/v2 rewrites 2B ~3.5 min, 3B ~5 min, 7B ~8 min per prompt for all 1,435 queries;
each eval pass 0.5-2.5 min (8B slowest). One OOM at the first 2B start (vision-encoder peak with 8 GB of the GPU held
by other processes); the driver now leaves 3 GB headroom and resumed per query, so no rewrite was lost or repeated.

**Did v1 (keep specifics) fix design? Partly: it recovers about half the gap, never all of it.** With the 7B and the 8B
retriever design goes 55.2 (v0) to 62.2 (v1), with the 4B 58.8 to 64.0; the 3B gains 4 to 11 and the 2B 10 to 11 on
every dense retriever. But every v1 cell stays below the no-rewrite 8B score (71.3), and the best design cell of the
whole ablation is still v0 / 7B / 0.6B (67.9), i.e. the smaller the retriever the less the rewrite's genericness hurts.
Two reasons it cannot fully work: the design query *text* carries almost no numbers (13 digits in 88 queries; the
dimensions are inside the engineering drawing), and the 7B already kept all 13 under v0, so "verbatim" has little to
hold on to; and v1 still produces generic FSAE requirement prose (see examples.md, query 9), only shorter (7B mean
741 to 623 tokens). Append mode is where v1 helps design most: 7B/4B 47.4 to 57.8, 7B/8B 45.3 to 50.3.

**Did v2 (no guessing) reduce hallucination on knowledge? No, not where it matters.** For the 7B against the 8B retriever
the number of queries whose score collapses from >= 50 (original) to 0 (rewrite) is 6 under v0, 4 under v1, 7 under
v2 (of 555); the gains (0 to >= 50) are 17 / 21 / 19. Knowledge nDCG moves 69.6 (v0) to 69.3 (v1) to 69.0 (v2) with
the 8B and 69.2 / 68.3 / 68.2 with the 4B, all within noise, and the Art category (where the painter-name guesses
live) goes 84.7 / 82.3 / 78.7 (original 81.2). The 3B shows the intended effect only faintly: catastrophic drops 15 to
11, but gains 13 to 12, net +0.5. The examples explain it: when the 7B is confident it still names the artist (Bosch,
correct, under all three prompts, v2 merely prefixing "if I were confident ... I would draft"); when it is not, v2
emits "[Artist's Name]" placeholders and glossary terms, which score 0 just like the wrong name did (test_Art_93). And
on theorem the no-guessing line is ignored outright: all three prompts end the slope-field question with a boxed
differential equation. v2 changed the surface form (7B answer-like phrasing 33 percent to 8 percent by the keyword
heuristic, hedging 1 percent to 11 percent), not the retrieval outcome. The one subset where guessing less helps is
negation (7B/8B 9.4 to 9.6, 3B/8B 5.3 to 6.9; append v2/3B/8B 12.0 is the only rewrite cell above the no-rewrite
11.1), because an entity list of the image is closer to the gold caption than a reasoning trace is.

**What each variant cost elsewhere.**
- v1 on the 2B: a loss everywhere except design and traffic (knowledge -2 to -7, theorem -0.4 to -2, negation -3 to -4,
  BM25 the worst hit): the 2B obeys "verbatim" by echoing the prompt and the query and writing less (knowledge mean
  216 to 136 tokens). On the 3B: within +-1.5 except traffic (-1 to -4). On the 7B: knowledge -0.3 (8B) to -3.1
  (BM25, shorter rewrites carry fewer matching terms), theorem -1.2 (8B), negation ~0, traffic +0.5 to +2.2, design
  +7.0 (8B). v1 also makes the 7B refuse more on traffic (hedge phrasing 7.5 to 21 percent of queries) and on
  image-only negation queries (examples 144333, 105014), without changing negation nDCG.
- v2 on the 2B and 3B: a small gain almost everywhere (knowledge/theorem/negation/traffic +0.3 to +2.3 on the dense
  retrievers) plus large design gains (+7 to +18): small rewriters guess badly, so not guessing is a win. On the 7B it
  is a loss: design -2.7 (8B), -15.4 (4B), -13.6 (BM25), traffic -1.1 to -3.0, knowledge -0.6 to -1.0, theorem
  within +-0.7; its confident guesses are more often right, and under v2 it declines to commit (design query 9: "if
  you have a specific set of design requirements ... please provide them").

**Best (prompt, rewriter, retriever) per subset** (table below): knowledge v0 / 7B / 8B 69.6 (no-rewrite best 64.8),
theorem v0 / 7B / 8B 51.4 (48.2), negation v2 / 7B / 8B 9.6 (below the no-rewrite 11.1), design v0 / 7B / 0.6B 67.9
(below 71.3; the best 8B cell is v1 / 7B 62.2), traffic v1 / 7B / 8B 54.9 (below 56.9). In append mode the only
change of leader is theorem (v2 / 7B / 8B 49.8) and negation (v2 / 3B / 8B 12.0), while knowledge reaches 70.9 (v0 /
7B / 8B). The 7B is the best rewriter in every cell of both modes; no prompt makes the 2B or 3B beat the original query on
design, negation or traffic.

**Decision.** v0 stays the reported row-2 baseline: neither variant is a uniform improvement, and the two target
failure modes are not prompt-fixable with these models. If one prompt had to be picked per rewriter, v1 for the 7B
(design +7 at <= 1.2 cost elsewhere on the 8B retriever) and v2 for the 2B/3B. For the GRPO stage this says the
reward, not the prompt, has to teach the policy when a confident answer is worth more than an expansion and when the
query's own wording must survive.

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
| Qwen2-VL-2B / BM25 (captions) | -4.4 | -0.5 | +1.5 | +2.5 | -3.6 |
| Qwen2-VL-2B / Qwen3-Embedding-0.6B | +0.3 | +0.4 | +1.1 | +18.3 | +3.0 |
| Qwen2-VL-2B / Qwen3-Embedding-4B | +1.6 | -0.1 | +2.3 | +11.8 | +1.8 |
| Qwen2-VL-2B / Qwen3-Embedding-8B | -0.4 | +0.1 | +0.6 | +15.7 | +1.1 |
| Qwen2.5-VL-3B / BM25 (captions) | +1.0 | +0.7 | +1.4 | +2.8 | -1.7 |
| Qwen2.5-VL-3B / Qwen3-Embedding-0.6B | +1.4 | +1.1 | +0.4 | +11.9 | +2.2 |
| Qwen2.5-VL-3B / Qwen3-Embedding-4B | +0.5 | +0.8 | +0.8 | +6.5 | +0.3 |
| Qwen2.5-VL-3B / Qwen3-Embedding-8B | +0.5 | -0.2 | +1.6 | +7.5 | +1.8 |
| Qwen2.5-VL-7B / BM25 (captions) | -3.8 | +1.7 | +0.8 | -13.6 | +4.1 |
| Qwen2.5-VL-7B / Qwen3-Embedding-0.6B | -0.8 | +0.7 | -0.0 | -7.4 | -2.0 |
| Qwen2.5-VL-7B / Qwen3-Embedding-4B | -1.0 | +0.7 | +1.2 | -15.4 | -3.0 |
| Qwen2.5-VL-7B / Qwen3-Embedding-8B | -0.6 | -0.6 | +0.2 | -2.7 | -1.1 |

### Best (prompt, rewriter, retriever) per subset

| subset | best (prompt, rewriter, retriever), replace | nDCG@10 / R@100 | best no-rewrite retriever | nDCG@10 / R@100 |
|---|---|---:|---|---:|
| knowledge | v0, Qwen2.5-VL-7B, Qwen3-Embedding-8B | 69.6 / 94.4 | Qwen3-Embedding-4B | 64.8 / 91.3 |
| theorem | v0, Qwen2.5-VL-7B, Qwen3-Embedding-8B | 51.4 / 85.3 | Qwen3-Embedding-8B | 48.2 / 83.7 |
| negation | v2_no_guessing, Qwen2.5-VL-7B, Qwen3-Embedding-8B | 9.6 / 54.0 | Qwen3-Embedding-8B | 11.1 / 53.5 |
| design | v0, Qwen2.5-VL-7B, Qwen3-Embedding-0.6B | 67.9 / 100.0 | Qwen3-Embedding-8B | 71.3 / 100.0 |
| traffic | v1_keep_specifics, Qwen2.5-VL-7B, Qwen3-Embedding-8B | 54.9 / 88.4 | Qwen3-Embedding-8B | 56.9 / 93.6 |

| subset | best (prompt, rewriter, retriever), append | nDCG@10 / R@100 | best no-rewrite retriever | nDCG@10 / R@100 |
|---|---|---:|---|---:|
| knowledge | v0, Qwen2.5-VL-7B, Qwen3-Embedding-8B | 70.9 / 94.2 | Qwen3-Embedding-4B | 64.8 / 91.3 |
| theorem | v2_no_guessing, Qwen2.5-VL-7B, Qwen3-Embedding-8B | 49.8 / 85.7 | Qwen3-Embedding-8B | 48.2 / 83.7 |
| negation | v2_no_guessing, Qwen2.5-VL-3B, Qwen3-Embedding-8B | 12.0 / 56.0 | Qwen3-Embedding-8B | 11.1 / 53.5 |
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
| BM25 (captions) | 47.1 / 78.4 | 26.8 / 59.3 | 9.7 / 48.5 | 26.9 / 81.8 | 32.8 / 71.2 |
| Qwen3-Embedding-0.6B | 60.4 / 89.6 | 39.0 / 75.7 | 9.2 / 53.5 | 57.3 / 100.0 | 45.4 / 88.2 |
| Qwen3-Embedding-4B | 65.8 / 92.5 | 43.2 / 78.5 | 7.0 / 51.5 | 41.3 / 100.0 | 46.6 / 90.2 |
| Qwen3-Embedding-8B | 65.1 / 92.8 | 46.5 / 82.1 | 9.6 / 55.5 | 42.4 / 97.7 | 48.5 / 88.0 |
| paper: Qwen3-Embedding-8B (no rewrite, reference) | ~68.0 | ~47.3 | ~12.0 | ~67.8 | ~54.2 |

### v2_no_guessing / Qwen2.5-VL-3B (append)

| retriever | knowledge | theorem | negation | design | traffic |
|---|---:|---:|---:|---:|---:|
| BM25 (captions) | 55.0 / 84.6 | 31.1 / 65.7 | 8.6 / 50.5 | 26.3 / 85.2 | 34.1 / 77.9 |
| Qwen3-Embedding-0.6B | 62.4 / 90.8 | 42.2 / 78.3 | 8.1 / 53.0 | 50.2 / 100.0 | 44.7 / 89.1 |
| Qwen3-Embedding-4B | 66.9 / 92.6 | 45.8 / 80.1 | 8.3 / 52.0 | 30.0 / 97.7 | 48.5 / 94.7 |
| Qwen3-Embedding-8B | 67.9 / 93.4 | 48.0 / 84.5 | 12.0 / 56.0 | 21.3 / 93.2 | 52.9 / 93.5 |
| paper: Qwen3-Embedding-8B (no rewrite, reference) | ~68.0 | ~47.3 | ~12.0 | ~67.8 | ~54.2 |

### v2_no_guessing / Qwen2.5-VL-7B (append)

| retriever | knowledge | theorem | negation | design | traffic |
|---|---:|---:|---:|---:|---:|
| BM25 (captions) | 57.4 / 87.0 | 32.3 / 67.7 | 9.5 / 50.0 | 29.9 / 84.1 | 36.4 / 79.9 |
| Qwen3-Embedding-0.6B | 66.2 / 92.1 | 43.3 / 78.3 | 8.0 / 52.5 | 58.2 / 100.0 | 48.0 / 89.9 |
| Qwen3-Embedding-4B | 69.9 / 92.6 | 46.9 / 81.8 | 7.1 / 51.5 | 41.0 / 100.0 | 50.1 / 94.1 |
| Qwen3-Embedding-8B | 70.4 / 94.3 | 49.8 / 85.7 | 10.8 / 54.5 | 41.1 / 100.0 | 54.5 / 89.7 |
| paper: Qwen3-Embedding-8B (no rewrite, reference) | ~68.0 | ~47.3 | ~12.0 | ~67.8 | ~54.2 |
