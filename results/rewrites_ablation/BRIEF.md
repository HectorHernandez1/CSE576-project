# Rewriter prompt ablation: brief

MM-RQR row-2 baseline (prompted VLM query rewriting), MRMR, five subsets. Results of Oct 2-3, 2026. Full tables in
`RESULTS.md`, prompts in `PROMPTS.md`, side-by-side examples in `examples.md` (this folder). Shared page:
https://claude.ai/artifact/EZ8h53Thy9oH8oS7SdakwF

**Summary.** Two changes (and their combination, v3) to the rewriter prompt were tested against the two failure modes of the row-2 baseline (design
rewrites drop the query's specifics; knowledge rewrites hallucinate names). Neither change fixes its target well enough
to adopt: v1 recovers about half of the design loss, v2 does not reduce hallucination damage at all. Decision: keep v0
as the baseline prompt (replace mode) and put the effort into the GRPO reward. No change to main; the ablation data,
code and tables stay on branch `prompt-ablation`.

## The prompts

Each prompt follows the query text and image(s) in the user turn; the first line is the subset's task instruction
(MRMR Table 6, shown for knowledge). Greedy decoding, max 1,024 new tokens, full-resolution query images.

v0, control (BRIGHT three steps):

```
Task: retrieve relevant documents that help answer the question.
(1) Identify the essential problem in the query above (text and image(s)).
(2) Think step by step to reason about what should be included in the relevant documents.
(3) Draft an answer.
```

v1_keep_specifics (one line added after step 3):

```
Task: retrieve relevant documents that help answer the question.
(1) Identify the essential problem in the query above (text and image(s)).
(2) Think step by step to reason about what should be included in the relevant documents.
(3) Draft an answer.
Keep every number, name, measurement, and technical term from the original query verbatim in your output.
```

v2_no_guessing (step 3 replaced):

```
Task: retrieve relevant documents that help answer the question.
(1) Identify the essential problem in the query above (text and image(s)).
(2) Think step by step to reason about what should be included in the relevant documents.
(3) If you are confident of the answer, draft it. If not, do not guess a name or fact. Instead list the concepts, terms, and entities a relevant document would contain.
```

v3_keep_specifics_no_guessing (v1 + v2 combined; run afterwards to check whether the effects add):

```
Task: retrieve relevant documents that help answer the question.
(1) Identify the essential problem in the query above (text and image(s)).
(2) Think step by step to reason about what should be included in the relevant documents.
(3) If you are confident of the answer, draft it. If not, do not guess a name or fact. Instead list the concepts, terms, and entities a relevant document would contain.
Keep every number, name, measurement, and technical term from the original query verbatim in your output.
```

## Results

nDCG@10 (x100), rewrite replacing the query, Qwen3-Embedding-8B over the Qwen2-VL-2B caption index.

| prompt / rewriter | knowledge | theorem | negation | design | traffic |
|---|---:|---:|---:|---:|---:|
| no rewrite (original query + captions) | 63.4 | 48.2 | 11.1 | 71.3 | 56.9 |
| v0 / Qwen2-VL-2B | 61.5 | 44.8 | 8.4 | 31.8 | 44.7 |
| v0 / Qwen2.5-VL-3B | 64.4 | 49.8 | 5.3 | 15.2 | 50.1 |
| v0 / Qwen2.5-VL-7B | 69.6 | 51.4 | 9.4 | 55.2 | 54.4 |
| v1 / Qwen2-VL-2B | 58.6 | 43.6 | 4.4 | 45.2 | 46.6 |
| v1 / Qwen2.5-VL-3B | 64.7 | 48.3 | 5.5 | 26.5 | 49.4 |
| v1 / Qwen2.5-VL-7B | 69.3 | 50.7 | 9.5 | 63.2 | 54.9 |
| v2 / Qwen2-VL-2B | 61.3 | 44.7 | 8.3 | 44.9 | 45.4 |
| v2 / Qwen2.5-VL-3B | 65.0 | 49.4 | 7.0 | 20.7 | 49.1 |
| v2 / Qwen2.5-VL-7B | 68.9 | 50.7 | 9.6 | 55.8 | 53.4 |
| v3 (v1+v2) / Qwen2-VL-2B | 58.9 | 45.3 | 2.0 | 43.8 | 47.1 |
| v3 (v1+v2) / Qwen2.5-VL-3B | 63.8 | 48.1 | 4.9 | 23.6 | 48.5 |
| v3 (v1+v2) / Qwen2.5-VL-7B | 67.4 | 50.8 | 10.0 | 60.9 | 54.7 |
| paper: Qwen3-Embedding-8B, no rewrite (reference) | ~68.0 | ~47.3 | ~12.0 | ~67.8 | ~54.2 |

Same comparison, 7B rewriter, all four retrievers:

| retriever / prompt | knowledge | theorem | negation | design | traffic |
|---|---:|---:|---:|---:|---:|
| BM25 / no rewrite | 35.4 | 20.7 | 8.8 | 18.7 | 15.3 |
| BM25 / v0 | 61.4 | 31.3 | 6.9 | 41.0 | 33.2 |
| BM25 / v1 | 57.3 | 31.1 | 6.8 | 43.8 | 35.4 |
| BM25 / v2 | 57.9 | 32.5 | 7.2 | 29.2 | 37.2 |
| BM25 / v3 | 56.4 | 33.5 | 7.5 | 38.0 | 35.3 |
| 0.6B / no rewrite | 54.7 | 39.5 | 7.7 | 57.7 | 44.0 |
| 0.6B / v0 | 65.8 | 42.9 | 7.5 | 67.9 | 45.4 |
| 0.6B / v1 | 64.3 | 42.7 | 7.4 | 63.7 | 47.1 |
| 0.6B / v2 | 64.8 | 42.7 | 7.3 | 64.7 | 44.6 |
| 0.6B / v3 | 63.1 | 43.1 | 7.2 | 64.2 | 45.3 |
| 4B / no rewrite | 64.8 | 43.5 | 7.4 | 61.9 | 46.6 |
| 4B / v0 | 69.2 | 46.0 | 6.3 | 58.8 | 52.0 |
| 4B / v1 | 68.5 | 46.3 | 5.4 | 63.9 | 51.8 |
| 4B / v2 | 68.3 | 46.5 | 7.9 | 46.6 | 50.2 |
| 4B / v3 | 65.5 | 47.6 | 7.4 | 53.6 | 50.4 |
| 8B / no rewrite | 63.4 | 48.2 | 11.1 | 71.3 | 56.9 |
| 8B / v0 | 69.6 | 51.4 | 9.4 | 55.2 | 54.4 |
| 8B / v1 | 69.3 | 50.7 | 9.5 | 63.2 | 54.9 |
| 8B / v2 | 68.9 | 50.7 | 9.6 | 55.8 | 53.4 |
| 8B / v3 | 67.4 | 50.8 | 10.0 | 60.9 | 54.7 |

Append mode (original + captions, then the rewrite) was run for every cell (RESULTS.md appendix); it is the safer mode
on design (v1 / 7B / 4B 56.4 vs 47.4 for v0) and never much worse elsewhere.

## What the numbers say

- v1 recovers about half of the design loss, not all of it: 7B on 8B 55.2 -> 63.2, still 8 below the original query.
  The design query text carries almost no numbers (13 digits across 88 queries; the dimensions are in the drawing) and
  the 7B already kept all of them under v0; the rewrites stay generic FSAE prose, only shorter.
- v2 does not reduce hallucination damage on knowledge: 7B on 8B, queries collapsing from >= 50 to 0 go 6 (v0) -> 4 (v1)
  -> 7 (v2) of 555. When confident the 7B still names the painter; when not, it writes "[Artist's Name]" placeholders,
  which score 0 like a wrong name. On theorem it ignores the instruction and still boxes an equation. Art 84.7 -> 76.2.
- Costs elsewhere are small for the 3B/7B, large for the 2B. v1 costs the 7B <= 0.7 outside design on 8B but shortens
  rewrites and hurts BM25 (-4 on knowledge). v2 helps the 2B/3B a little everywhere and hurts the 7B on design with
  the 4B and BM25 (-12).
- Negation is the one place "list entities, don't reason" helps, slightly: 9.4 -> 9.6 (7B), 5.3 -> 7.0 (3B); append
  v2 / 3B / 8B (12.4) is the only rewrite above the original (11.1).
- v3 (both changes together) does not add up: 7B on 8B knowledge 67.4 (worst of the four), design 60.9 (less than v1's
  63.2), negation 10.0 (best rewrite cell, still below 11.1). The two instructions together make the 7B hedge more and
  write less; the 2B collapses on negation (2.0).
- Noise floor: two full runs (one with a smaller vLLM KV cache) differ by <= 1 nDCG on knowledge/theorem/negation and
  up to 4 on design/traffic (88 and 80 queries). vLLM greedy decoding is not bit-reproducible across batch shapes.

## Recommendation

Keep v0 as the reported row-2 prompt, replace mode. Neither variant is a uniform improvement and the two failure modes
are not prompt-fixable with 2B-7B rewriters (if forced: v1 for the 7B, v2 for the 2B/3B; combining them is worse than either). Stop prompt engineering and
put the effort into the GRPO reward (box 2), which has to teach what no instruction did: when a confident answer beats
an expansion (knowledge, theorem), when the query's wording must survive (design), and when a flat entity list beats a
reasoning trace (negation).

## Proposed next steps

1. GRPO stage-1 policy on Qwen2.5-VL-3B (7B if compute allows); reward = nDCG@10 of the rewritten query against the
   frozen Qwen3-Embedding-4B index using the saved document embeddings; v0 as the rollout prompt.
2. Reward shaping to test: (a) score the rewrite alone vs "original + rewrite" (append protects design); (b) a small
   penalty when numbers/terms from the query are missing; (c) a length cap (shorter rewrites cost BM25, gain nothing dense).
3. Evaluation protocol: replace mode vs 4B as the main row, 8B as validation, the noise floor (+-1 big subsets, +-4
   small) stated next to any claimed gain.
4. Housekeeping: this ablation stays on branch `prompt-ablation`; main keeps only the core pipeline. Nothing is merged
   unless we decide to use the prompt variants for GRPO rollouts.
