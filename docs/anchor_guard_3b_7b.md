# Evidence-anchor evaluation: original 3B and 7B models

## Status
The 3B three-query smoke comparison is complete.
Full 88-query Design evaluation and the 7B comparison remain pending.

Source commit: aa94fe834d8ad42a8ab0fae012b2e330715642a9

## Planned comparison
Evaluate the original Qwen2.5-VL-3B-Instruct and
Qwen2.5-VL-7B-Instruct checkpoints without additional training.
Compare original-query retrieval, direct replacement, direct append,
and anchor-prompted rewriting with validation and fallback.

Use the same Design queries, captions and Qwen3-Embedding-8B retriever.
Keep greedy generation, a 100-token output cap, IDF threshold 3.5,
and maximum token edit ratio 0.5, as configured in configs/index.yaml.
Anchors were prepared for 88 queries against 700 Design documents.

## Completed smoke check
The first three Design queries (IDs 0, 1, 2) were used.
They were not randomly sampled and are not representative evidence
of full-benchmark performance.

| Mode | nDCG@10 | Recall@100 | Harm (%) | Accepted (%) |
|---|---:|---:|---:|---:|
| Original | 0.1667 | 1.0000 | 0.0 | — |
| Replace | 0.0000 | 0.6667 | 33.3 | — |
| Append | 0.1667 | 1.0000 | 0.0 | — |
| Guarded | 0.1667 | 1.0000 | 0.0 | 0.0 |

Scores are on the 0–1 scale. Harm means a per-query nDCG@10
drop greater than 0.05 relative to original-query retrieval.

The guard rejected two rewrites for missing anchors and one for
exceeding the edit limit. All three therefore used the original query.
This verifies the tested generation, validation, fallback and scoring
pipeline; it does not demonstrate a retrieval improvement.
Some anchor-prompted outputs appeared as keyword lists.

All eight anchor-guard unit tests passed on Sol.
Local trial: runs/anchor_guard_design.tUfVee/
CPU allocation: 3148168. GPU allocation: 3148944, now released.
