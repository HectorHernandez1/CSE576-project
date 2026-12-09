# Why the Design guard accepted no rewrites

This follow-up audits the fixed 88-query Design outputs from the original 3B and
7B evaluation. It adds a CPU diagnostic tool and checks its recomputed decisions
against the saved evaluations. It does not change the guard, anchors, prompts,
checkpoints, thresholds, rewrites, or retrieval scores.

## What the original summary hid

`guard_rewrite` computes both missing anchors and edit distance, but reports
`missing_anchor` first. The original rejection counts are primary reasons, not
independent causes.

| Anchor-prompted condition | Both checks fail | Only anchors fail | Only edit fails | Accepted |
|---|---:|---:|---:|---:|
| 3B | 81 | 0 | 7 | 0 |
| 7B | 67 | 1 | 20 | 0 |

Thus edit distance exceeds 0.5 for all 88 constrained 3B outputs and 87 of the
88 constrained 7B outputs. Removing the anchor check alone from these fixed
outputs would accept 0 and 1 respectively. Removing the edit check alone would
accept 7 and 20. These are post-hoc acceptance counterfactuals, not measured
retrieval outcomes or claims that the accepted texts are faithful.

Anchor prompting increased the number passing the literal anchor check from
0 to 7 for 3B and from 0 to 20 for 7B, relative to the saved direct-prompt
outputs. All of those anchor-passing outputs still failed the edit check.
The direct outputs were audited post hoc; they were not newly scored in guarded
retrieval mode.

## A length constraint explains most edit failures

The guard measures token Levenshtein distance divided by the longer sequence
length, using case-folded whitespace tokens after removing artificial image
labels and retaining captions. For original length N and rewrite length M:

    edit_ratio >= abs(N - M) / max(N, M)

This is a necessary lower bound: at fixed lengths, even ideal word choices
cannot beat the number of insertions/deletions required by the length gap.

| Anchor-prompted condition | Original words, median | Rewrite words, median | Length gap alone exceeds 0.5 |
|---|---:|---:|---:|
| 3B | 206.5 | 24 | 88/88 |
| 7B | 206.5 | 25.5 | 86/88 |

The current short outputs are therefore incompatible with the edit limit in
almost every case, independently of the missing-anchor check. This is evidence
about the observed outputs and this normalization rule. It does not prove that
the 100-model-token cap caused the short outputs: every constrained 3B output
stopped normally below that cap. Model-generation tokens and the guard's
whitespace tokens are different units.

## Anchor-selection precision needs inspection

| Required type | Queries missing it: 3B constrained | Queries missing it: 7B constrained |
|---|---:|---:|
| Rare term | 81 | 67 |
| Entity | 59 | 60 |
| Numeric string | 54 | 44 |

Types overlap; their counts must not be added. Frequency counts deduplicate
case variants within each query and type. `we` was selected as a rare-term
anchor in all 88 queries and was missing under the implemented check in 72
3B outputs and 53 7B outputs. `our`, `can`, and `about` also occur among frequently
missing strings; number words such as `one` and `six` appear in entity anchors.
These are candidates for a contextual precision audit, not proof that every
such anchor is inappropriate. Inspect corpus frequencies, analyzer behavior,
NER spans and the original question/caption context before changing selection.

Passing the existing anchor predicate also has a lexical limitation: its
case-insensitive substring rule can count a string inside another word. In 3B
query 2, the selected `We` string matches inside `lower`; the output passes the
anchor check. A passed string check should not be described as established
semantic preservation.

## Five diagnostic examples

The tool selects cases by failure pattern and natural query-id order without
using retrieval scores. These examples illustrate mechanisms and are not a
representative sample for estimating retrieval harm.

| Candidate/query | Selection | Original/rewrite words | Length floor | Actual edit ratio | Missing checks |
|---|---|---:|---:|---:|---:|
| 3B constrained / 2 | Anchor check passes, edit fails | 204 / 41 | 0.7990 | 0.8775 | 0 |
| 7B constrained / 8 | Anchor check passes, edit fails | 215 / 41 | 0.8093 | 0.8744 | 0 |
| 7B constrained / 83 | Only anchors fail | 161 / 88 | 0.4534 | 0.4534 | 26 |
| 3B constrained / 0 | Fewest missing checks among both-failure cases | 181 / 38 | 0.7901 | 0.8564 | 1 |
| 7B constrained / 9 | Capped output failing both checks | 203 / 81 | 0.6010 | 0.7833 | 24 |

Query 83's 7B output copies a long prefix, reaches the 100-model-token cap and
omits later details. Its edit ratio passes while its anchor check fails. Query
9 also reaches the cap and fails both checks. Query 87 is the third capped
7B constrained output. These three truncations do not explain the uncapped
3B failures. Full original texts, outputs and diagnostics for the selected
cases are in the examples artifact.

## Concrete next experiment to discuss

A single-change validation ablation can keep the existing prompted outputs,
anchors and retriever fixed and remove only the edit constraint (equivalently,
allow normalized edit ratio up to 1). It would expose the 7/20 literal
anchor-passing outputs to retrieval scoring. Compare original, existing guarded
and that separately labeled ablation, reporting acceptance and paired harm
alongside nDCG@10. No benefit has yet been measured for that policy.

An anchor-selection revision is a separate experiment requiring fresh anchors
and, if prompting changes, fresh rewrites. Do not combine both changes and
attribute their effect to one. The current Design cases have already been
inspected; any follow-up on them is exploratory and needs independent data to
support a general improvement claim.

## Reproduce without a GPU

Use a CPU Python environment with the same data dependencies as anchor
preparation for the export. The analyzer itself uses only the standard library
and the existing guard implementation. No spaCy inference, model generation,
embedding, index rebuild or training is required by either command.

Set `trial_dir` to the existing trial and `analysis_python` to that CPU Python.
Use a new snapshot/output path for each invocation; existing outputs are refused.
From the repository root:

```bash
PYTHONPATH="$PWD" "$analysis_python" scripts/eval/export_anchor_analysis.py \
  --subset design --anchors "$trial_dir/anchors" \
  --candidate 3b_direct "$trial_dir/full/3b_direct" \
  --candidate 3b_constrained "$trial_dir/full/3b_constrained" \
  --candidate 7b_direct "$trial_dir/full/7b_direct" \
  --candidate 7b_constrained "$trial_dir/full/7b_constrained" \
  --out "$trial_dir/full/analysis_snapshot.json"

PYTHONPATH="$PWD" "$analysis_python" scripts/eval/analyze_anchor_rejections.py \
  --input "$trial_dir/full/analysis_snapshot.json" \
  --verify-evaluation 3b_constrained reports/anchor_guard_3b_design.json \
  --verify-evaluation 7b_constrained reports/anchor_guard_7b_design.json \
  --examples-for 3b_constrained 7b_constrained \
  --out-dir "$trial_dir/full/rejection_analysis_recheck" \
  --details "$trial_dir/full/rejection_details.jsonl"
```

The export binds each original captioned query to its saved anchor hash and
validates candidate IDs and generation settings. Verification checks all saved
rejected-query reasons, missing-string lists and edit ratios, as well as query
coverage, threshold and aggregate reason counts. When a full saved report is
supplied, its recorded guard/generation settings must also match the snapshot. The audit reproduced 88/88
saved decisions for each model. Optional per-query JSONL contains diagnostics,
not full rewrite texts. Keep full snapshots outside Git, like full rewrites.

Committed artifacts:

- [Generated audit report](../reports/anchor_guard_rejection_analysis/report.md)
- [Machine-readable summary](../reports/anchor_guard_rejection_analysis/summary.json)
- [Five selected examples](../reports/anchor_guard_rejection_analysis/examples.json)

Validation on Sol: all 23 focused tests passed, including 15 new analysis/export
tests and 8 existing guard tests. The exporter reproduced all 88 queries,
anchors, settings and four rewrite conditions. The analyzer reproduced both
saved evaluations and all three committed audit artifacts exactly.

The full repository suite passed: 178 tests and 11 subtests, with 16 warnings.
An initial run timed out in an existing training-script test; that test passed
in isolation, followed by a successful full-suite rerun. Both run logs were
retained in the local trial directory.
