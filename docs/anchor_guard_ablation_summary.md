# Evidence-anchor guard: completed two-subset ablation

## Question and scope
Does removing either guard check admit useful rewrites without increasing harm?
We evaluated original pretrained 3B and 7B checkpoints on 88 Design and
80 Traffic queries with the frozen Qwen3-Embedding-8B retriever.
This does not evaluate trained GRPO policies.

The same saved anchor-prompted rewrites are used across all four check conditions.
Design is exploratory. Traffic was selected and the conditions fixed before
its new generations and scores were inspected. No threshold tuning was performed.
The overall study remains exploratory.

## Design (88 queries)

Original baseline: nDCG@10 0.716675, Recall@100 1.000000.

| Model | Checks | Accepted | nDCG@10 | Recall@100 | Harm (%) |
|---|---|---:|---:|---:|---:|
| 3B | none | 88/88 | 0.334162 | 0.715909 | 59.09 |
| 3B | anchors | 7/88 | 0.680893 | 1.000000 | 5.68 |
| 3B | edit | 0/88 | 0.716675 | 1.000000 | 0.00 |
| 3B | both | 0/88 | 0.716675 | 1.000000 | 0.00 |
| 7B | none | 88/88 | 0.409544 | 0.829545 | 54.55 |
| 7B | anchors | 20/88 | 0.640724 | 0.977273 | 15.91 |
| 7B | edit | 1/88 | 0.716675 | 1.000000 | 0.00 |
| 7B | both | 0/88 | 0.716675 | 1.000000 | 0.00 |

## Traffic (80 queries)

Original baseline: nDCG@10 0.569630, Recall@100 0.936458.

| Model | Checks | Accepted | nDCG@10 | Recall@100 | Harm (%) |
|---|---|---:|---:|---:|---:|
| 3B | none | 80/80 | 0.435358 | 0.836458 | 47.50 |
| 3B | anchors | 26/80 | 0.545527 | 0.901042 | 18.75 |
| 3B | edit | 0/80 | 0.569630 | 0.936458 | 0.00 |
| 3B | both | 0/80 | 0.569630 | 0.936458 | 0.00 |
| 7B | none | 80/80 | 0.437220 | 0.865625 | 48.75 |
| 7B | anchors | 16/80 | 0.529373 | 0.936458 | 10.00 |
| 7B | edit | 0/80 | 0.569630 | 0.936458 | 0.00 |
| 7B | both | 0/80 | 0.569630 | 0.936458 | 0.00 |

## Anchors-only versus original retrieval

| Subset | Model | Mean nDCG difference | Unadjusted 95% interval | Accepted wins / losses / ties |
|---|---|---:|---|---|
| Design | 3B | -0.035782 | [-0.079975, -0.001894] | 1 / 5 / 1 |
| Design | 7B | -0.075951 | [-0.120608, -0.038341] | 0 / 14 / 6 |
| Traffic | 3B | -0.024103 | [-0.060485, +0.012290] | 6 / 15 / 5 |
| Traffic | 7B | -0.040257 | [-0.074653, -0.011661] | 0 / 8 / 8 |

Intervals use the existing paired bootstrap implementation, 4,000 resamples
and seed 0. They are not adjusted across comparisons. Accepted-query outcomes
describe selected, small groups; they are not population-wide reliability estimates.
The Traffic 3B interval crosses zero, so its lower point estimate should not
be described as a clear decrease.

## Conclusions
- Both checks rejected every rewrite on both subsets. Matching the baseline
  reflects fallback, not successful guarded rewriting.
- Removing the edit check increased acceptance, but anchors-only did not
  improve aggregate nDCG@10 in any tested model/subset condition.
- Literal anchor preservation is insufficient to establish retrieval usefulness.
  Some accepted 3B rewrites helped, while many accepted rewrites hurt.
- Edit-only accepted no 3B rewrites and only one 7B Design rewrite. That one
  tied the original score; edit-only accepted none on Traffic.
- Unchecked anchor-prompted replacement scored below the original baseline
  for both models on both subsets.
- These results do not demonstrate a guarded-rewriting improvement. Future
  changes to anchor selection or edit constraints require separate experiments.

## Evaluation control and limitations
Independently encoded Design runs changed query 54's ranking despite fallback.
The cause has not been established. Those runs remain diagnostic records.
The fixed-source method was added after observing this issue and then used
for Traffic. Each accepted query selects a verified saved rewrite ranking;
each fallback selects the same original ranking. Rank-derived output scores
preserve explicit ordering without six-decimal similarity ties.

The scorer reproduced the three source evaluations for each subset against
its relevance labels. Tests covered fallback identity, missing outputs,
coverage checks, malformed rankings, score reproduction and CLI integration.
The full suite passed: 194 tests and 74 subtests.

Limitations include two subsets, one generation per model/subset condition,
a 100-token output cap, the chosen caption cache and lexical anchor rules.
No comparison here establishes semantic or image-grounding fidelity.

## Evidence
- [Protocol](anchor_guard_ablation_protocol.md)
- [Fixed-ranking method](anchor_guard_fixed_rankings.md)
- [Design findings](anchor_guard_ablation_results.md)
- [Design comparisons](../reports/anchor_guard_ablation_design/comparison.json)
- [Traffic comparisons](../reports/anchor_guard_ablation_traffic/comparison.json)

Raw model reports beside each comparison retain per-query metrics, decisions
and input hashes. Full snapshots, rewrites and run files remain outside Git.
