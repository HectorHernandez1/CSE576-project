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
| BM25 (captions) | 43.9 / 73.5 | 26.5 / 58.6 | 2.3 / 22.5 | 22.4 / 78.4 | 29.8 / 72.8 |
| Qwen3-Embedding-0.6B | 54.0 / 80.8 | 37.3 / 73.2 | 3.1 / 30.0 | 50.0 / 92.0 | 38.2 / 85.1 |
| Qwen3-Embedding-4B | 57.4 / 86.5 | 40.3 / 77.2 | 3.3 / 31.0 | 42.5 / 93.2 | 43.7 / 90.9 |
| Qwen3-Embedding-8B | 58.6 / 87.4 | 43.6 / 81.8 | 4.4 / 33.0 | 45.2 / 90.9 | 46.6 / 90.9 |
| paper: Qwen3-Embedding-8B (no rewrite, reference) | ~68.0 | ~47.3 | ~12.0 | ~67.8 | ~54.2 |

### v1_keep_specifics / Qwen2.5-VL-3B (replace)

| retriever | knowledge | theorem | negation | design | traffic |
|---|---:|---:|---:|---:|---:|
| BM25 (captions) | 52.6 / 81.5 | 30.7 / 64.3 | 3.7 / 31.0 | 23.0 / 67.0 | 32.7 / 79.0 |
| Qwen3-Embedding-0.6B | 58.9 / 85.9 | 40.9 / 76.8 | 5.2 / 41.5 | 35.3 / 79.5 | 36.1 / 83.8 |
| Qwen3-Embedding-4B | 64.2 / 89.7 | 44.1 / 79.5 | 2.9 / 34.5 | 28.2 / 83.0 | 42.9 / 87.3 |
| Qwen3-Embedding-8B | 64.7 / 91.6 | 48.3 / 85.8 | 5.5 / 42.0 | 26.5 / 79.5 | 49.4 / 83.5 |
| paper: Qwen3-Embedding-8B (no rewrite, reference) | ~68.0 | ~47.3 | ~12.0 | ~67.8 | ~54.2 |

### v1_keep_specifics / Qwen2.5-VL-7B (replace)

| retriever | knowledge | theorem | negation | design | traffic |
|---|---:|---:|---:|---:|---:|
| BM25 (captions) | 57.3 / 86.2 | 31.1 / 65.7 | 6.8 / 47.0 | 43.8 / 93.2 | 35.4 / 76.8 |
| Qwen3-Embedding-0.6B | 64.3 / 90.0 | 42.7 / 76.8 | 7.4 / 52.5 | 63.7 / 100.0 | 47.1 / 86.6 |
| Qwen3-Embedding-4B | 68.5 / 92.6 | 46.3 / 81.7 | 5.4 / 50.5 | 63.9 / 100.0 | 51.8 / 91.9 |
| Qwen3-Embedding-8B | 69.3 / 93.4 | 50.7 / 85.9 | 9.5 / 55.0 | 63.2 / 98.9 | 54.9 / 88.4 |
| paper: Qwen3-Embedding-8B (no rewrite, reference) | ~68.0 | ~47.3 | ~12.0 | ~67.8 | ~54.2 |

### v2_no_guessing / Qwen2-VL-2B (replace)

| retriever | knowledge | theorem | negation | design | traffic |
|---|---:|---:|---:|---:|---:|
| BM25 (captions) | 44.8 / 75.6 | 26.3 / 56.0 | 8.2 / 46.5 | 26.8 / 72.7 | 32.5 / 64.0 |
| Qwen3-Embedding-0.6B | 56.9 / 86.0 | 38.5 / 73.7 | 7.2 / 51.5 | 54.8 / 97.7 | 38.5 / 85.9 |
| Qwen3-Embedding-4B | 62.0 / 90.3 | 41.8 / 77.9 | 7.1 / 53.0 | 41.6 / 96.6 | 43.9 / 87.5 |
| Qwen3-Embedding-8B | 61.3 / 90.8 | 44.7 / 81.9 | 8.3 / 52.0 | 44.9 / 96.6 | 45.4 / 85.4 |
| paper: Qwen3-Embedding-8B (no rewrite, reference) | ~68.0 | ~47.3 | ~12.0 | ~67.8 | ~54.2 |

### v2_no_guessing / Qwen2.5-VL-3B (replace)

| retriever | knowledge | theorem | negation | design | traffic |
|---|---:|---:|---:|---:|---:|
| BM25 (captions) | 53.5 / 80.6 | 31.0 / 66.1 | 4.6 / 34.0 | 17.8 / 67.0 | 33.8 / 75.8 |
| Qwen3-Embedding-0.6B | 60.4 / 87.3 | 42.0 / 77.6 | 4.8 / 40.0 | 41.5 / 80.7 | 41.4 / 85.3 |
| Qwen3-Embedding-4B | 65.0 / 89.9 | 45.0 / 80.8 | 4.1 / 39.0 | 26.7 / 78.4 | 46.4 / 89.7 |
| Qwen3-Embedding-8B | 65.0 / 91.7 | 49.4 / 85.3 | 7.0 / 43.5 | 20.7 / 80.7 | 49.1 / 87.9 |
| paper: Qwen3-Embedding-8B (no rewrite, reference) | ~68.0 | ~47.3 | ~12.0 | ~67.8 | ~54.2 |

### v2_no_guessing / Qwen2.5-VL-7B (replace)

| retriever | knowledge | theorem | negation | design | traffic |
|---|---:|---:|---:|---:|---:|
| BM25 (captions) | 57.9 / 85.2 | 32.5 / 66.6 | 7.2 / 43.0 | 29.2 / 80.7 | 37.2 / 76.2 |
| Qwen3-Embedding-0.6B | 64.8 / 91.0 | 42.7 / 78.1 | 7.3 / 50.5 | 64.7 / 97.7 | 44.6 / 88.8 |
| Qwen3-Embedding-4B | 68.3 / 92.5 | 46.5 / 81.9 | 7.9 / 54.5 | 46.6 / 97.7 | 50.2 / 93.4 |
| Qwen3-Embedding-8B | 68.9 / 93.2 | 50.7 / 85.6 | 9.6 / 54.0 | 55.8 / 97.7 | 53.4 / 88.6 |
| paper: Qwen3-Embedding-8B (no rewrite, reference) | ~68.0 | ~47.3 | ~12.0 | ~67.8 | ~54.2 |

### v3_keep_specifics_no_guessing / Qwen2-VL-2B (replace)

| retriever | knowledge | theorem | negation | design | traffic |
|---|---:|---:|---:|---:|---:|
| BM25 (captions) | 44.0 / 72.5 | 27.5 / 58.0 | 0.7 / 23.0 | 24.0 / 72.7 | 25.8 / 69.6 |
| Qwen3-Embedding-0.6B | 53.8 / 82.4 | 38.4 / 73.5 | 1.9 / 23.5 | 54.3 / 92.0 | 41.8 / 87.0 |
| Qwen3-Embedding-4B | 59.0 / 86.8 | 42.3 / 77.0 | 1.2 / 23.5 | 46.9 / 92.0 | 42.6 / 90.3 |
| Qwen3-Embedding-8B | 58.9 / 88.8 | 45.3 / 82.8 | 2.0 / 25.0 | 43.8 / 94.3 | 47.1 / 89.4 |
| paper: Qwen3-Embedding-8B (no rewrite, reference) | ~68.0 | ~47.3 | ~12.0 | ~67.8 | ~54.2 |

### v3_keep_specifics_no_guessing / Qwen2.5-VL-3B (replace)

| retriever | knowledge | theorem | negation | design | traffic |
|---|---:|---:|---:|---:|---:|
| BM25 (captions) | 52.2 / 79.5 | 30.7 / 65.0 | 4.7 / 26.0 | 13.8 / 47.7 | 29.1 / 76.7 |
| Qwen3-Embedding-0.6B | 58.7 / 86.8 | 41.1 / 76.2 | 4.3 / 29.5 | 29.9 / 69.3 | 40.3 / 80.7 |
| Qwen3-Embedding-4B | 63.3 / 91.2 | 44.2 / 79.6 | 3.8 / 30.0 | 23.3 / 68.2 | 43.5 / 85.7 |
| Qwen3-Embedding-8B | 63.8 / 90.9 | 48.1 / 83.2 | 4.9 / 36.5 | 23.6 / 65.9 | 48.5 / 87.3 |
| paper: Qwen3-Embedding-8B (no rewrite, reference) | ~68.0 | ~47.3 | ~12.0 | ~67.8 | ~54.2 |

### v3_keep_specifics_no_guessing / Qwen2.5-VL-7B (replace)

| retriever | knowledge | theorem | negation | design | traffic |
|---|---:|---:|---:|---:|---:|
| BM25 (captions) | 56.4 / 84.0 | 33.5 / 67.3 | 7.5 / 44.5 | 38.0 / 83.0 | 35.3 / 76.1 |
| Qwen3-Embedding-0.6B | 63.1 / 88.9 | 43.1 / 78.3 | 7.2 / 51.0 | 64.2 / 100.0 | 45.3 / 89.6 |
| Qwen3-Embedding-4B | 65.5 / 90.8 | 47.6 / 81.6 | 7.4 / 49.0 | 53.6 / 100.0 | 50.4 / 92.4 |
| Qwen3-Embedding-8B | 67.4 / 92.6 | 50.8 / 85.7 | 10.0 / 54.5 | 60.9 / 100.0 | 54.7 / 90.7 |
| paper: Qwen3-Embedding-8B (no rewrite, reference) | ~68.0 | ~47.3 | ~12.0 | ~67.8 | ~54.2 |

## Findings

All numbers below are nDCG@10 (x100), replace mode unless stated; "no-rewrite" is the control table at the top.
The tables are from the clean run of Oct 3, 2026 (GPU otherwise idle, vLLM at 0.75 like the v0 run): v1/v2 rewrites
2B ~3.5 min, 3B ~5.5 min, 7B ~8 min per prompt for all 1,435 queries; each eval pass 0.5-2.5 min (8B slowest). A
first run on Oct 2 (whisper-server holding 4 GB, so a smaller KV cache and one OOM-and-resume) is kept in
`results/rewrites_ablation_run1/` as a repeatability check, see the last paragraph.

**Did v1 (keep specifics) fix design? Partly: it recovers about half the gap, never all of it.** With the 7B and the 8B
retriever design goes 55.2 (v0) to 63.2 (v1), with the 4B 58.8 to 63.9; the 3B gains 5 to 11 and the 2B 11 to 13 on
every dense retriever. But every v1 cell stays below the no-rewrite 8B score (71.3), and the best design cell of the
whole ablation is still v0 / 7B / 0.6B (67.9): the smaller the retriever, the less the rewrite's genericness hurts
(v1 even costs the 7B 4.2 on the 0.6B). Two reasons it cannot fully work: the design query *text* carries almost no
numbers (13 digits in 88 queries; the dimensions are inside the engineering drawing), and the 7B already kept all 13
under v0, so "verbatim" has little to hold on to; and v1 still produces generic FSAE requirement prose (examples.md,
query 9), only shorter (7B mean 741 to 632 tokens). Append mode is where v1 helps design most: 7B/4B 47.4 to 56.4.

**Did v2 (no guessing) reduce hallucination on knowledge? No, not where it matters.** For the 7B against the 8B retriever
the number of queries whose score collapses from >= 50 (original) to 0 (rewrite) is 6 under v0, 4 under v1, 7 under
v2 (of 555); the gains (0 to >= 50) are 17 / 18 / 20. Knowledge nDCG moves 69.6 (v0) to 69.3 (v1) to 68.9 (v2) with
the 8B and 69.2 / 68.5 / 68.3 with the 4B, all within noise, and the Art category (where the painter-name guesses
live) goes 84.7 / 83.2 / 76.2 (original 81.2), i.e. v2 is the worst of the three there. The 3B shows the intended
effect only faintly: catastrophic drops 15 to 11, but gains 13 to 12, net +0.7. The examples explain it: when the 7B
is confident it still names the artist (Bosch, correct, under all three prompts, v2 merely prefixing "if I were
confident ... I would draft"); when it is not, v2 emits "[Artist's Name]" placeholders and glossary terms, which score
0 just like the wrong name did (test_Art_93). On theorem the no-guessing line is ignored outright: all three prompts
end the slope-field question with a boxed differential equation (three different ones). v2 changed the surface form
(7B answer-like phrasing 33 percent to 8 percent of knowledge rewrites by the keyword heuristic, hedging phrases 1
percent to 28 percent), not the retrieval outcome. The one subset where guessing less helps is negation (7B/8B 9.4 to
9.6, 3B/8B 5.3 to 7.0; in append mode v2 / 3B / 8B 12.4 and v1 / 7B / 8B 12.2 are the only rewrite cells above the
no-rewrite 11.1), because an entity list of the image is closer to the gold caption than a reasoning trace is.

**What each variant cost elsewhere.**
- v1 on the 2B: a loss everywhere except design and traffic (knowledge -2 to -6, theorem -1 to -2, negation -2 to -4,
  BM25 the worst hit): the 2B obeys "verbatim" by echoing the prompt and the query and writing less (knowledge mean
  216 to 136 tokens). On the 3B: within +-1.5 except traffic (-1 to -5) and design (+6 to +11). On the 7B: knowledge
  -0.3 (8B) to -4.1 (BM25; shorter rewrites carry fewer matching terms), theorem -0.7 (8B), negation ~0, traffic +0.5
  to +2.2, design +8.0 (8B). v1 also makes the 7B refuse more: on traffic the hedge phrasing goes from 7.5 to 22.5
  percent of queries, and on image-only negation queries it says "no contradictory information" almost always
  (examples 144333, 105014), without changing negation nDCG.
- v2 on the 2B and 3B: small gains on most cells (knowledge/theorem/negation/traffic -0.3 to +2.3 on the dense
  retrievers) plus large design gains (+5 to +17): small rewriters guess badly, so not guessing is a win. On the 7B it
  is a loss: design -12.3 (4B), -11.8 (BM25), -3.2 (0.6B), +0.6 (8B), traffic -0.7 to -1.8, knowledge -0.7 to -1.0,
  theorem within +-0.7; its confident guesses are more often right, and under v2 it declines to commit (design query 9:
  "if you have a specific set of design requirements ... please provide them").

**Best (prompt, rewriter, retriever) per subset** (table below): knowledge v0 / 7B / 8B 69.6 (no-rewrite best 64.8),
theorem v0 / 7B / 8B 51.4 (48.2), negation v2 / 7B / 8B 9.6 (below the no-rewrite 11.1), design v0 / 7B / 0.6B 67.9
(below 71.3; the best 8B cell is v1 / 7B 63.2), traffic v1 / 7B / 8B 54.9 (below 56.9). In append mode the leaders
change only on theorem (v2 / 7B / 8B 50.0) and negation (v2 / 3B / 8B 12.4), while knowledge reaches 70.9 (v0 / 7B /
8B). The 7B is the best rewriter in every cell of both modes; no prompt makes the 2B or 3B beat the original query on
design, negation or traffic.

**v3 = v1 + v2 combined (run Oct 3 after the two above): the effects do not add, they compound the hedging.** For the
7B against the 8B retriever v3 gives knowledge 67.4 (-2.2 vs v0, the worst of the four prompts), theorem 50.8 (-0.6),
negation 10.0 (+0.5, the best rewrite cell but still below the no-rewrite 11.1), design 60.9 (+5.6, less than v1's
+8.0) and traffic 54.7 (+0.3); against the 4B it loses 3.7 on knowledge and 5.2 on design. It inherits v2's knowledge
damage (Art 74.0, catastrophic drops 9 vs 6 under v0) and only part of v1's design gain, because the two instructions
together make the 7B hedge more, not less: hedge phrasing on 19 percent of knowledge rewrites, refusal phrasing on 8
percent of design and 70 percent of negation queries, and the shortest rewrites of the four (235 tokens on knowledge).
The 2B copies both instructions back and collapses on negation (2.0); the 3B gets v1's design gain (+8.4 on 8B) at
-1.6 to -8.2 on traffic. Prediction before the run was "about v1 on design, flat to slightly down on knowledge,
v2's negation gain survives": design came in 2 under v1, knowledge fell more than expected, negation held.

**Decision.** v0 stays the reported row-2 baseline: neither variant is a uniform improvement, and the two target
failure modes are not prompt-fixable with these models. If one prompt had to be picked per rewriter, v1 for the 7B
(design +8 at <= 0.7 cost elsewhere on the 8B retriever) and v2 for the 2B/3B; combining them (v3) is worse than either. For the GRPO stage this says the
reward, not the prompt, has to teach the policy when a confident answer is worth more than an expansion and when the
query's own wording must survive.

**Repeatability.** The Oct 2 and Oct 3 runs used identical prompts, seeds and greedy decoding but a different KV-cache
size and batch composition, and vLLM is not bit-reproducible under that change: only 44-78 percent of the 2B rewrites
are textually identical between runs (more for the 7B). The resulting nDCG cells differ by at most ~1 on knowledge,
theorem and negation and by up to 4.2 on design and traffic (88 and 80 queries), so differences of that size in the
tables above are noise, and every conclusion here held in both runs.

### Change vs v0 (same rewriter and retriever, replace mode)

| v1_keep_specifics minus v0, nDCG@10 (replace) | knowledge | theorem | negation | design | traffic |
|---|---:|---:|---:|---:|---:|
| Qwen2-VL-2B / BM25 (captions) | -6.3 | -1.1 | -4.2 | -3.3 | -3.8 |
| Qwen2-VL-2B / Qwen3-Embedding-0.6B | -2.4 | -0.7 | -4.0 | +12.6 | +1.2 |
| Qwen2-VL-2B / Qwen3-Embedding-4B | -2.8 | -1.7 | -2.4 | +10.8 | +2.0 |
| Qwen2-VL-2B / Qwen3-Embedding-8B | -2.9 | -1.2 | -4.0 | +13.4 | +1.9 |
| Qwen2.5-VL-3B / BM25 (captions) | -0.0 | +0.5 | +1.0 | +8.4 | -4.7 |
| Qwen2.5-VL-3B / Qwen3-Embedding-0.6B | -0.4 | -0.0 | +0.6 | +5.9 | -4.1 |
| Qwen2.5-VL-3B / Qwen3-Embedding-4B | +0.2 | -0.5 | -0.2 | +6.3 | -3.5 |
| Qwen2.5-VL-3B / Qwen3-Embedding-8B | +0.4 | -1.5 | +0.2 | +11.2 | -0.7 |
| Qwen2.5-VL-7B / BM25 (captions) | -4.1 | -0.2 | -0.1 | +2.8 | +2.2 |
| Qwen2.5-VL-7B / Qwen3-Embedding-0.6B | -1.5 | -0.3 | -0.1 | -4.2 | +1.8 |
| Qwen2.5-VL-7B / Qwen3-Embedding-4B | -0.7 | +0.3 | -0.9 | +5.0 | -0.2 |
| Qwen2.5-VL-7B / Qwen3-Embedding-8B | -0.3 | -0.7 | +0.1 | +8.0 | +0.5 |

| v2_no_guessing minus v0, nDCG@10 (replace) | knowledge | theorem | negation | design | traffic |
|---|---:|---:|---:|---:|---:|
| Qwen2-VL-2B / BM25 (captions) | -5.4 | -1.3 | +1.7 | +1.2 | -1.2 |
| Qwen2-VL-2B / Qwen3-Embedding-0.6B | +0.4 | +0.5 | +0.0 | +17.3 | +1.5 |
| Qwen2-VL-2B / Qwen3-Embedding-4B | +1.8 | -0.2 | +1.3 | +9.9 | +2.3 |
| Qwen2-VL-2B / Qwen3-Embedding-8B | -0.2 | -0.1 | -0.1 | +13.1 | +0.7 |
| Qwen2.5-VL-3B / BM25 (captions) | +0.9 | +0.8 | +1.9 | +3.2 | -3.6 |
| Qwen2.5-VL-3B / Qwen3-Embedding-0.6B | +1.2 | +1.0 | +0.2 | +12.1 | +1.3 |
| Qwen2.5-VL-3B / Qwen3-Embedding-4B | +0.9 | +0.3 | +1.0 | +4.8 | -0.1 |
| Qwen2.5-VL-3B / Qwen3-Embedding-8B | +0.7 | -0.3 | +1.6 | +5.4 | -1.0 |
| Qwen2.5-VL-7B / BM25 (captions) | -3.5 | +1.3 | +0.3 | -11.8 | +4.0 |
| Qwen2.5-VL-7B / Qwen3-Embedding-0.6B | -1.0 | -0.2 | -0.2 | -3.2 | -0.7 |
| Qwen2.5-VL-7B / Qwen3-Embedding-4B | -0.8 | +0.6 | +1.6 | -12.3 | -1.8 |
| Qwen2.5-VL-7B / Qwen3-Embedding-8B | -0.7 | -0.7 | +0.2 | +0.6 | -1.0 |

| v3_keep_specifics_no_guessing minus v0, nDCG@10 (replace) | knowledge | theorem | negation | design | traffic |
|---|---:|---:|---:|---:|---:|
| Qwen2-VL-2B / BM25 (captions) | -6.2 | -0.2 | -5.9 | -1.7 | -7.9 |
| Qwen2-VL-2B / Qwen3-Embedding-0.6B | -2.6 | +0.4 | -5.3 | +16.9 | +4.8 |
| Qwen2-VL-2B / Qwen3-Embedding-4B | -1.2 | +0.3 | -4.5 | +15.2 | +1.0 |
| Qwen2-VL-2B / Qwen3-Embedding-8B | -2.6 | +0.5 | -6.4 | +12.0 | +2.4 |
| Qwen2.5-VL-3B / BM25 (captions) | -0.4 | +0.5 | +1.9 | -0.8 | -8.2 |
| Qwen2.5-VL-3B / Qwen3-Embedding-0.6B | -0.5 | +0.2 | -0.3 | +0.4 | +0.1 |
| Qwen2.5-VL-3B / Qwen3-Embedding-4B | -0.7 | -0.4 | +0.7 | +1.4 | -3.0 |
| Qwen2.5-VL-3B / Qwen3-Embedding-8B | -0.6 | -1.7 | -0.5 | +8.4 | -1.6 |
| Qwen2.5-VL-7B / BM25 (captions) | -5.1 | +2.3 | +0.6 | -3.0 | +2.1 |
| Qwen2.5-VL-7B / Qwen3-Embedding-0.6B | -2.7 | +0.2 | -0.3 | -3.7 | -0.1 |
| Qwen2.5-VL-7B / Qwen3-Embedding-4B | -3.7 | +1.7 | +1.1 | -5.2 | -1.6 |
| Qwen2.5-VL-7B / Qwen3-Embedding-8B | -2.2 | -0.6 | +0.5 | +5.6 | +0.3 |

### Best (prompt, rewriter, retriever) per subset

| subset | best (prompt, rewriter, retriever), replace | nDCG@10 / R@100 | best no-rewrite retriever | nDCG@10 / R@100 |
|---|---|---:|---|---:|
| knowledge | v0, Qwen2.5-VL-7B, Qwen3-Embedding-8B | 69.6 / 94.4 | Qwen3-Embedding-4B | 64.8 / 91.3 |
| theorem | v0, Qwen2.5-VL-7B, Qwen3-Embedding-8B | 51.4 / 85.3 | Qwen3-Embedding-8B | 48.2 / 83.7 |
| negation | v3_keep_specifics_no_guessing, Qwen2.5-VL-7B, Qwen3-Embedding-8B | 10.0 / 54.5 | Qwen3-Embedding-8B | 11.1 / 53.5 |
| design | v0, Qwen2.5-VL-7B, Qwen3-Embedding-0.6B | 67.9 / 100.0 | Qwen3-Embedding-8B | 71.3 / 100.0 |
| traffic | v1_keep_specifics, Qwen2.5-VL-7B, Qwen3-Embedding-8B | 54.9 / 88.4 | Qwen3-Embedding-8B | 56.9 / 93.6 |

| subset | best (prompt, rewriter, retriever), append | nDCG@10 / R@100 | best no-rewrite retriever | nDCG@10 / R@100 |
|---|---|---:|---|---:|
| knowledge | v0, Qwen2.5-VL-7B, Qwen3-Embedding-8B | 70.9 / 94.2 | Qwen3-Embedding-4B | 64.8 / 91.3 |
| theorem | v2_no_guessing, Qwen2.5-VL-7B, Qwen3-Embedding-8B | 50.0 / 84.6 | Qwen3-Embedding-8B | 48.2 / 83.7 |
| negation | v2_no_guessing, Qwen2.5-VL-3B, Qwen3-Embedding-8B | 12.4 / 55.5 | Qwen3-Embedding-8B | 11.1 / 53.5 |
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
| BM25 (captions) | 47.4 / 79.5 | 26.8 / 59.3 | 9.1 / 50.0 | 21.1 / 84.1 | 30.7 / 71.8 |
| Qwen3-Embedding-0.6B | 60.9 / 89.1 | 38.3 / 75.7 | 7.2 / 53.5 | 54.6 / 100.0 | 44.3 / 88.2 |
| Qwen3-Embedding-4B | 64.9 / 92.2 | 41.5 / 78.4 | 7.3 / 51.0 | 49.0 / 100.0 | 48.3 / 93.8 |
| Qwen3-Embedding-8B | 66.0 / 92.8 | 45.5 / 83.6 | 9.9 / 54.0 | 47.0 / 98.9 | 48.4 / 93.9 |
| paper: Qwen3-Embedding-8B (no rewrite, reference) | ~68.0 | ~47.3 | ~12.0 | ~67.8 | ~54.2 |

### v1_keep_specifics / Qwen2.5-VL-3B (append)

| retriever | knowledge | theorem | negation | design | traffic |
|---|---:|---:|---:|---:|---:|
| BM25 (captions) | 53.1 / 83.8 | 30.9 / 65.1 | 9.1 / 49.5 | 24.7 / 78.4 | 31.1 / 79.5 |
| Qwen3-Embedding-0.6B | 62.2 / 89.2 | 41.7 / 77.1 | 8.1 / 53.5 | 41.5 / 98.9 | 42.0 / 87.7 |
| Qwen3-Embedding-4B | 67.5 / 90.9 | 44.7 / 80.6 | 7.8 / 51.5 | 31.1 / 100.0 | 45.1 / 90.4 |
| Qwen3-Embedding-8B | 67.5 / 92.7 | 48.6 / 85.2 | 11.2 / 58.5 | 23.8 / 95.5 | 51.4 / 87.3 |
| paper: Qwen3-Embedding-8B (no rewrite, reference) | ~68.0 | ~47.3 | ~12.0 | ~67.8 | ~54.2 |

### v1_keep_specifics / Qwen2.5-VL-7B (append)

| retriever | knowledge | theorem | negation | design | traffic |
|---|---:|---:|---:|---:|---:|
| BM25 (captions) | 56.9 / 85.8 | 30.4 / 66.3 | 8.4 / 52.0 | 41.0 / 93.2 | 35.5 / 79.3 |
| Qwen3-Embedding-0.6B | 65.8 / 91.1 | 42.9 / 77.0 | 7.9 / 53.0 | 63.0 / 100.0 | 49.5 / 88.4 |
| Qwen3-Embedding-4B | 69.1 / 93.2 | 46.1 / 80.8 | 7.1 / 53.0 | 56.4 / 100.0 | 52.0 / 93.1 |
| Qwen3-Embedding-8B | 69.9 / 93.8 | 50.0 / 85.4 | 12.2 / 58.0 | 47.9 / 96.6 | 55.8 / 89.4 |
| paper: Qwen3-Embedding-8B (no rewrite, reference) | ~68.0 | ~47.3 | ~12.0 | ~67.8 | ~54.2 |

### v2_no_guessing / Qwen2-VL-2B (append)

| retriever | knowledge | theorem | negation | design | traffic |
|---|---:|---:|---:|---:|---:|
| BM25 (captions) | 46.3 / 78.5 | 26.4 / 58.2 | 9.5 / 48.0 | 26.6 / 83.0 | 33.4 / 70.5 |
| Qwen3-Embedding-0.6B | 60.1 / 89.5 | 39.0 / 75.2 | 9.1 / 53.5 | 54.0 / 100.0 | 43.0 / 86.4 |
| Qwen3-Embedding-4B | 65.9 / 92.4 | 42.8 / 78.3 | 7.4 / 53.5 | 40.4 / 100.0 | 45.4 / 88.3 |
| Qwen3-Embedding-8B | 64.8 / 93.0 | 46.3 / 82.0 | 9.0 / 53.5 | 39.3 / 97.7 | 47.1 / 86.6 |
| paper: Qwen3-Embedding-8B (no rewrite, reference) | ~68.0 | ~47.3 | ~12.0 | ~67.8 | ~54.2 |

### v2_no_guessing / Qwen2.5-VL-3B (append)

| retriever | knowledge | theorem | negation | design | traffic |
|---|---:|---:|---:|---:|---:|
| BM25 (captions) | 55.4 / 84.6 | 30.6 / 65.8 | 8.7 / 49.5 | 25.8 / 83.0 | 34.6 / 77.7 |
| Qwen3-Embedding-0.6B | 62.6 / 90.9 | 42.1 / 78.1 | 8.1 / 51.5 | 47.7 / 100.0 | 45.0 / 89.1 |
| Qwen3-Embedding-4B | 66.9 / 92.4 | 45.3 / 80.6 | 8.3 / 52.5 | 30.8 / 94.3 | 46.9 / 95.3 |
| Qwen3-Embedding-8B | 67.8 / 93.5 | 47.7 / 84.0 | 12.4 / 55.5 | 21.5 / 90.9 | 50.5 / 92.0 |
| paper: Qwen3-Embedding-8B (no rewrite, reference) | ~68.0 | ~47.3 | ~12.0 | ~67.8 | ~54.2 |

### v2_no_guessing / Qwen2.5-VL-7B (append)

| retriever | knowledge | theorem | negation | design | traffic |
|---|---:|---:|---:|---:|---:|
| BM25 (captions) | 57.6 / 87.2 | 32.0 / 66.9 | 9.1 / 51.0 | 31.9 / 86.4 | 36.4 / 78.6 |
| Qwen3-Embedding-0.6B | 65.8 / 92.2 | 43.3 / 78.8 | 8.1 / 52.5 | 59.1 / 100.0 | 48.0 / 91.8 |
| Qwen3-Embedding-4B | 70.1 / 92.8 | 46.9 / 81.9 | 7.9 / 54.0 | 43.2 / 100.0 | 51.3 / 95.9 |
| Qwen3-Embedding-8B | 70.5 / 94.2 | 50.0 / 84.6 | 11.0 / 55.5 | 43.7 / 100.0 | 54.0 / 90.3 |
| paper: Qwen3-Embedding-8B (no rewrite, reference) | ~68.0 | ~47.3 | ~12.0 | ~67.8 | ~54.2 |

### v3_keep_specifics_no_guessing / Qwen2-VL-2B (append)

| retriever | knowledge | theorem | negation | design | traffic |
|---|---:|---:|---:|---:|---:|
| BM25 (captions) | 45.5 / 77.1 | 27.1 / 58.5 | 8.3 / 52.0 | 21.5 / 80.7 | 25.7 / 73.6 |
| Qwen3-Embedding-0.6B | 59.7 / 87.9 | 39.6 / 74.7 | 8.9 / 55.0 | 54.5 / 100.0 | 46.8 / 88.6 |
| Qwen3-Embedding-4B | 65.5 / 91.6 | 43.7 / 78.3 | 7.7 / 50.5 | 47.7 / 100.0 | 46.0 / 90.9 |
| Qwen3-Embedding-8B | 64.6 / 92.2 | 46.8 / 82.9 | 10.7 / 58.5 | 43.5 / 96.6 | 49.5 / 90.3 |
| paper: Qwen3-Embedding-8B (no rewrite, reference) | ~68.0 | ~47.3 | ~12.0 | ~67.8 | ~54.2 |

### v3_keep_specifics_no_guessing / Qwen2.5-VL-3B (append)

| retriever | knowledge | theorem | negation | design | traffic |
|---|---:|---:|---:|---:|---:|
| BM25 (captions) | 53.5 / 83.1 | 29.7 / 65.3 | 8.8 / 50.0 | 17.1 / 75.0 | 30.0 / 79.0 |
| Qwen3-Embedding-0.6B | 62.9 / 90.0 | 41.6 / 76.7 | 8.3 / 54.5 | 40.8 / 97.7 | 42.5 / 86.8 |
| Qwen3-Embedding-4B | 67.6 / 92.4 | 45.5 / 80.1 | 7.8 / 52.5 | 24.2 / 100.0 | 44.6 / 90.7 |
| Qwen3-Embedding-8B | 67.5 / 93.4 | 48.9 / 82.4 | 10.2 / 56.0 | 26.0 / 90.9 | 51.1 / 89.8 |
| paper: Qwen3-Embedding-8B (no rewrite, reference) | ~68.0 | ~47.3 | ~12.0 | ~67.8 | ~54.2 |

### v3_keep_specifics_no_guessing / Qwen2.5-VL-7B (append)

| retriever | knowledge | theorem | negation | design | traffic |
|---|---:|---:|---:|---:|---:|
| BM25 (captions) | 56.4 / 86.0 | 33.1 / 67.5 | 8.9 / 50.0 | 37.1 / 86.4 | 34.6 / 77.4 |
| Qwen3-Embedding-0.6B | 64.5 / 90.0 | 43.3 / 78.4 | 7.6 / 52.5 | 61.9 / 100.0 | 46.5 / 91.6 |
| Qwen3-Embedding-4B | 67.9 / 92.0 | 47.1 / 82.9 | 8.6 / 47.5 | 55.0 / 100.0 | 51.3 / 94.3 |
| Qwen3-Embedding-8B | 68.7 / 93.5 | 50.0 / 85.7 | 10.6 / 54.0 | 55.1 / 100.0 | 55.7 / 92.0 |
| paper: Qwen3-Embedding-8B (no rewrite, reference) | ~68.0 | ~47.3 | ~12.0 | ~67.8 | ~54.2 |
