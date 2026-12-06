# Design guard-check ablation

## Scope
Exploratory evaluation of the original pretrained Qwen2.5-VL 3B and 7B models
on all 88 Design queries, using Qwen3-Embedding-8B.
Every condition uses the same saved anchor-prompted rewrites.
The original-query baseline is nDCG@10 0.716675 and Recall@100 1.000000.

## Fixed-source ranking results

| Model | Checks | Accepted | nDCG@10 | Recall@100 | Harm |
|---|---|---:|---:|---:|---:|
| 3B | None | 88/88 | 0.334162 | 0.715909 | 59.09% |
| 3B | Anchors only | 7/88 | 0.680893 | 1.000000 | 5.68% |
| 3B | Edit only | 0/88 | 0.716675 | 1.000000 | 0.00% |
| 3B | Both | 0/88 | 0.716675 | 1.000000 | 0.00% |
| 7B | None | 88/88 | 0.409544 | 0.829545 | 54.55% |
| 7B | Anchors only | 20/88 | 0.640724 | 0.977273 | 15.91% |
| 7B | Edit only | 1/88 | 0.716675 | 1.000000 | 0.00% |
| 7B | Both | 0/88 | 0.716675 | 1.000000 | 0.00% |

Harm is a per-query nDCG@10 drop strictly greater than 0.05.

## What the accepted rewrites did
Among the seven 3B anchors-only acceptances, one improved, five worsened,
and one tied the original query. Among the twenty 7B acceptances, none improved,
fourteen worsened, and six tied. The single 7B edit-only acceptance was query 83;
its nDCG@10 remained 1.0.

Thus, preserving the selected strings did not ensure useful retrieval.
Removing the edit check increased acceptance but lowered aggregate scores.
Both checks retained the baseline entirely through fallback, not successful
guarded rewriting. These results do not demonstrate a retrieval improvement.

## Paired uncertainty
Using the existing paired bootstrap implementation with 4,000 resamples and
seed 0, anchors-only minus original nDCG@10 was:
- 3B: -0.035782, 95% interval [-0.079975, -0.001894].
- 7B: -0.075951, 95% interval [-0.120608, -0.038341].

These are exploratory, unadjusted intervals over the observed queries.
Design had already been inspected. Small accepted-query groups, especially
the single edit-only acceptance, do not support broad reliability claims.

## Why fixed source rankings were added
In independently encoded runs, query 54 used fallback but its first two
retrieved documents swapped, changing nDCG@10 from 0.630930 to 1.0.
The cause of that retrieval variation has not been established.
Those runs remain preserved as diagnostics.

The fixed-source evaluation was added after observing this issue.
Each accepted query selects its saved unchecked rewrite ranking; every fallback
selects the same saved original ranking. No query is re-embedded.
All 264 source-query evaluations reproduced against the relevance labels.
Explicit TREC ranks are preserved using strictly descending rank-derived scores,
rather than rounded embedding similarities. See
[the method documentation](anchor_guard_fixed_rankings.md).

## Artifacts and remaining work
- [3B raw report](../reports/anchor_guard_ablation_design/3b.json)
- [7B raw report](../reports/anchor_guard_ablation_design/7b.json)
- [Paired comparisons](../reports/anchor_guard_ablation_design/comparison.json)

Reports retain input hashes, guard decisions and per-query metrics.
The full suite passed: 194 tests and 74 subtests.
Traffic validation is complete; see anchor_guard_ablation_summary.md. No threshold was selected using these scores.
