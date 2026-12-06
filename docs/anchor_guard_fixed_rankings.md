# Guard ablations from fixed source rankings

## Why this additional evaluation is needed

The independently encoded Design ablations changed the retrieval result for
query 54 even when the guard selected the original captioned query. The first
two documents swapped order. The guard decisions reproduced correctly; the
cause of the embedding/retrieval variation has not been established.

This amendment isolates check selection by reusing one original-query ranking
and one unchecked anchor-prompted rewrite ranking per query. It is exploratory,
added after inspecting Design results. Retain the independently encoded runs
as diagnostics. Do not replace their saved metrics or claim that this controls
variation across new model generations or different retrieval systems.

## Selection and evaluation

`scripts/eval/compose_guard_rankings.py` validates a frozen input snapshot,
matching source metrics, complete TREC rankings and relevance-label coverage.
It reproduces both source evaluations with the existing repository evaluator
before writing output. Decisions depend on query text, anchors and the frozen
edit threshold, not relevance labels or retrieval scores.

For each of `none`, `anchors`, `edit` and `both`, accepted queries reuse the
unchecked rewrite ranking. Every rejected or missing rewrite reuses the same
original ranking. It verifies the resulting per-query scores against the
selected source scores. Fallback therefore cannot introduce a new retrieval
outcome. This measures a deterministic gate over two observed rankings.

The explicit TREC rank field is authoritative. The existing TREC exporter rounds
embedding similarities to six decimals, which can create ties. The composer
uses strictly descending rank-derived scores for evaluation and output. These
scores are ordering surrogates, not embedding similarities. The original source
files and similarities remain unchanged. A mismatch between a source ranking
and its saved metrics is an error, not something to silently repair.

## Interface

Pass `--snapshot`, `--candidate` (a label in that snapshot), `--original-run`,
`--rewrite-run` (the unchecked condition), `--original-metrics`,
`--rewrite-metrics`, `--qrels` and a fresh `--out-dir`.

The command needs the repository's CPU evaluation dependencies, including
`pytrec_eval`. It loads no model or index. Outputs contain an original baseline,
four condition folders with `metrics.json` and `run.trec`, and a provenance file
with input hashes and the composer source hash. Existing output directories are
refused. Keep full snapshots and run files outside Git; archive selected metrics
and findings for review after validation.
