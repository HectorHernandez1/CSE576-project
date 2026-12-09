# Evidence-anchor evaluation: original 3B and 7B models

## Status
Full 88-query Design evaluation is complete for the original 3B and 7B models.
Both guarded conditions accepted 0/88 rewrites and matched original-query retrieval through fallback.
The earlier three-query smoke results are retained below.

Implementation base commit: aa94fe834d8ad42a8ab0fae012b2e330715642a9

## Evaluation protocol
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

## Full Design results

Both original pretrained rewriters were evaluated on the same 88 Design queries,
700 corpus documents, captions and Qwen3-Embedding-8B retriever. No additional
training was performed. Full generation used batch size 8; retrieval used batch
size 4. The configured greedy generation, 100-token cap, IDF threshold 3.5 and
maximum edit ratio 0.5 were retained throughout the comparison.

| Rewriter | Mode | nDCG@10 | Recall@100 | Harm (%) | Accepted (%) |
|---|---|---:|---:|---:|---:|
| Shared | original | 0.7167 | 1.0000 | 0.0 | - |
| 3B | replace | 0.1614 | 0.6136 | 76.1 | - |
| 3B | append | 0.6285 | 1.0000 | 30.7 | - |
| 3B | guarded | 0.7167 | 1.0000 | 0.0 | 0.0 |
| 7B | replace | 0.2332 | 0.6364 | 69.3 | - |
| 7B | append | 0.7175 | 1.0000 | 6.8 | - |
| 7B | guarded | 0.7167 | 1.0000 | 0.0 | 0.0 |

Scores are on the 0-1 scale. Harm is the percentage of queries whose nDCG@10
dropped by more than 0.05 relative to original-query retrieval. The original
baseline is shared between the two model comparisons.

### Guard outcomes

| Rewriter | Accepted | Lost anchors | Edit limit | Missing rewrite | Constrained outputs at token cap |
|---|---:|---:|---:|---:|---:|
| 3B | 0/88 | 81 | 7 | 0 | 0 |
| 7B | 0/88 | 68 | 20 | 0 | 3 |

Every guarded query used fallback to its original captioned query. Therefore,
the guarded scores and zero harm reflect fallback, not successful constrained
rewrites or an improvement in retrieval. With no accepted rewrites, this run
cannot assess the retrieval quality of accepted constrained outputs.

Direct replacement performed below the original baseline for both models.
The 3B append condition also performed below baseline. The 7B append score was
0.7175 versus 0.7167 for original retrieval, with 6.8% of queries harmed under
the stated threshold. This small aggregate difference alone does not establish
a reliable improvement.

Three 7B constrained outputs ended at the 100-token limit. All other full-run
outputs ended normally. These observations do not establish why every rewrite
was rejected; the cap, anchor requirements and edit constraint would need
separate controlled investigation.

### Scope and reproducibility

These results cover Design and the original pretrained checkpoints only.
They do not evaluate trained GRPO policies or other MRMR subsets. Any change
to anchor selection, the output cap or the edit threshold should be recorded
as a separate experiment.

The JSON reports preserve raw metrics, comparison tables, guard logs, model
revisions, generation counts, output hashes, settings and software versions:

- [3B full Design report](../reports/anchor_guard_3b_design.json)
- [7B full Design report](../reports/anchor_guard_7b_design.json)

Full scoring and 7B generation used an unchanged node-local copy of the team's
Python environment after slow imports from shared storage. The 3B rewrites
were generated earlier using the shared environment. Environment archives,
model weights and full rewrite files remain outside Git.

See [anchor_guard.md](anchor_guard.md) for anchor preparation and evaluation
commands. Use separate output folders for each model and condition.

## Follow-up rejection analysis

The [CPU rejection audit](anchor_guard_rejection_analysis.md) separates overlapping
failures, proves an observed-length lower bound, and audits anchor types. It
reproduces both saved guard evaluations without changing their retrieval results.
