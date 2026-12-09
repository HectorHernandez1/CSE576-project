# Evidence-anchor guard ablation protocol

## Question
Do anchor preservation and the edit limit independently reduce retrieval harm,
and what useful rewrites does each check reject?

## Controlled comparison
For each original pretrained 3B and 7B model, use the same saved
anchor-prompted rewrites in four conditions:
- No checks: use every nonempty rewrite.
- Anchors only: require anchor preservation.
- Edit only: require token edit ratio at most 0.5.
- Both checks: retain the existing guard.

Every condition falls back to the original captioned query for missing rewrites.
Also report original-query retrieval as the reference baseline.
The earlier direct-prompt replacement scores are not the unchecked baseline,
because those rewrites were generated with a different prompt.

## Fixed settings
Keep query IDs, captions, anchors, model revisions, saved rewrite texts,
retriever, index, retrieval cutoff and scoring settings identical.
Preserve existing defaults and results. Use separate experiment output folders.
Record input hashes and effective settings with each result.

## Evaluation
Report nDCG@10, Recall@100, rewrite acceptance, per-query harm
(nDCG@10 loss strictly greater than 0.05), and wins/losses/ties.
Report paired score differences with bootstrap intervals, reusing the existing
comparison implementation after checking complete query alignment.
Report accepted-query results alongside whole-subset results.

## Scope
Design is exploratory because its rejection patterns have already been inspected.
Traffic is the planned second-subset validation, subject to data availability.
Freeze the same four conditions before inspecting new Traffic results.
Do not select thresholds using either subset's relevance scores.
No new training is required. The initial Design study reuses saved generations.

## Status
Design implementation, scoring and fixed-source analysis are complete.
The fixed-source method was added after observing fallback ranking variation;
see anchor_guard_ablation_results.md. Traffic validation is complete; see anchor_guard_ablation_summary.md.
