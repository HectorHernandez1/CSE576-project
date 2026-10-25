# The retrieval reward (Queue row 13): pay for what MRMR measures

Written Oct 25, 2026 after runs 4, 7 and 8. Status: implemented on branch `retrieval-reward` (PR open), smoke run on Sol pending.

## Why

The embedding reward, cos(rewrite, accepted answer) minus cos(original query, accepted answer), can be satisfied by a
rewrite that embeds *near* the answer without carrying the terms that *distinguish* the answer from its neighbours.
Three runs now show the reward and MRMR moving apart as optimisation gets stronger: run 4 (600 steps) had the best
dev reward of the desktop runs and the worst MRMR since run 1; run 7 (full weights + length shaping) had the best
dev gain of any honest run, -0.020, and lost 2.5 knowledge points to run 6 while its BM25 knowledge fell to the
untrained level; run 8 (same at 5e-6) reached a dev gain of 0 with KL 14. Retrieval is a ranking problem: a
rewrite is good when the gold document ranks above the other documents, not when it is close to the gold in
isolation. So the reward should rank.

## What

For a training question q from StackExchange site s with accepted answer d+:

    pool(s)  = every accepted answer in the training set from site s        (700 to 1,500 answers per site)
    rank(x)  = 1 + #{d in pool(s) \ {d+} : cos(E(x), E(d)) >= cos(E(x), E(d+))}
    r(q')    = f(rank(q')) - f(rank(q))                                      (gain over the original query, as now)

with E the frozen Qwen3-Embedding-0.6B (`mmrqr.common.embedding.Qwen3Embedder`, the same instruction as today) and
f one of

- `mrr`:     f(rank) = 1 / rank                                              (smooth, favours top-1)
- `ndcg10`:  f(rank) = 1 / log2(rank + 1) if rank <= 10 else 0               (MRMR's own metric; zero gradient past 10)
- `recall@k`: f(rank) = 1 if rank <= k else 0                                (coarsest; the README "Next" wording)

Start with `mrr`: it gives every rollout a graded signal and matches the paper's nDCG@10 well in the top-10 region.
`ndcg10` is one line away for a later variant. The gain form keeps the reward centred where the original query
sits, as the current reward does, so the length penalty and `empty_completion_reward` compose unchanged.

The pool is the site's own answers because that is the hard negative set: same vocabulary, same community, same
image habits, so only the question-specific terms separate d+ from the rest. A global pool would be too easy (any
3D-printing word beats every cooking answer).

## How (as implemented)

- **No separate pool step.** `EmbeddingReward.precompute` already embeds every accepted answer of the training and
  dev sets; in `score: retrieval` mode those embeddings, grouped by the example's `site`, *are* the pools
  (`EmbeddingReward.pool(site)`, built lazily, 700 to 1,500 answers per site). The cache `targets.npz` gains a
  `site` column and a `score` tag, and a cosine-mode reward refuses a retrieval cache (use another run name).
- **The base score** is f(rank(original query)) per example, computed in `precompute` after all answers of the
  run are embedded, in the slot `base_cos` used for the cosine baseline. Per training step: embed the rollouts as
  before, then one matrix product per rollout against its site's pool and a count (`rank_of`).
- **Config:** `reward.score: retrieval` and `reward.rank_fn: mrr | ndcg10 | recall@<k>` (`rank_fn` sits in both
  yaml files, unused outside retrieval mode). `data.make_example` carries `site`, which TRL passes to the reward
  as a dataset column like `example_id`.
- **Metrics in the log:** `reward/base_rank_score`, `reward/rewrite_rank_score`, `reward/rewrite_rank` (mean rank
  of the rollouts' answers in their pools), `reward/rewrite_top1`. Watch these, not the cosine metrics.
- **Edge cases:** an example with no site is ranked against all answers, with a warning; a site with a single
  answer always ranks 1 and gives zero signal (fine, rare: sites have 300 to 1,500 answers).
- **Tests:** `tests/test_grpo.py` from `test_rank_score_functions` on: rank functions, site pools and cache round
  trip, zero gain for the original query, the no-site fallback, the `site` column.
- **Runs:** smoke first, `sbatch --time=01:00:00 --job-name=mmrqr-smoke-retr scripts/grpo/sol_train.sbatch --smoke --set reward.score=retrieval`,
  then run 13: `sbatch scripts/grpo/sol_train.sbatch --run-name 3b_full_retr --set reward.score=retrieval` on run 6's
  recipe (lr 1e-6, Adafactor, the shaping as run 9 settles it). Acceptance: MRMR knowledge >= 67 and design above
  run 6's 41.5 with BM25 knowledge not below run 6's 58.6, i.e. the first run where a better dev number comes
  with a better MRMR number.

## What it does not fix

Design, traffic and negation under the original query (71.7 / 57.0 / 11.1) stay the ceiling for a replace-mode
rewrite: those questions already contain the identifying terms. A ranking reward makes the policy keep them; it
cannot make a rewrite add terms that are not in the question. Append mode at evaluation time (deferred,
`docs/append_mode.md`) is the other half of that story and is unaffected by this change.
