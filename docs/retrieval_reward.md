# The retrieval reward (Queue row 13): pay for what MRMR measures

Written Oct 25, 2026 after runs 4, 7 and 8. Status: design, not implemented. Owner: open (see team.md).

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

## How

1. **Pool embeddings, once.** `scripts/grpo/00_embed_answer_pools.py`: group `data/stackexchange/train.jsonl` by
   site, embed every accepted answer with the 0.6B (`encode_docs`), store per site under
   `artifacts/reward_pools/<embedder>/<site>.npz` (ids, matrix). 70k answers x 1,024 dims in fp16 = 140 MB; the
   desktop embedded 26k MRMR docs in 228 s with this model, so ~10 min on an A100. Dev answers join the pool of
   their site too (they are legitimate negatives for train questions; a dev question's own answer is in the pool by
   construction, which is what we want).
2. **`RetrievalReward` in `mmrqr/train/grpo/reward.py`**, same interface as `EmbeddingReward` (callable with
   `completions, example_id, original_query, answer, completion_ids`), selected by `reward.score: retrieval` plus
   `reward.rank_fn: mrr | ndcg10 | recall@k`. Per step: embed the rollouts (as now), then for each rollout one
   matrix product against its site's pool (<= 1,500 x 1,024, microseconds) and a count. `precompute` stores
   `f(rank(q))` per example instead of `base_cos`, in the same `targets.npz` shape. The length penalty, the empty
   reward and the metrics logging are shared with `EmbeddingReward` (pull them into a base class).
3. **Records need the site.** `mmrqr/train/grpo/data.py` keeps `site` on each example (the jsonl has it per record;
   if not, the per-site file name is the site).
4. **Tests** (`tests/test_grpo.py`): rank arithmetic on a toy pool (gold first -> mrr 1, gold third -> 1/3), the gain
   is 0 when rewrite == original, ndcg10 is 0 past rank 10, a question whose site has no pool falls back to the
   global sample with a warning, and the config-drift test gains `reward.rank_fn`.
5. **Smoke, then run 13 on Sol**: `sbatch scripts/grpo/sol_train.sbatch --run-name 3b_full_retr --set reward.score=retrieval`
   on run 6's recipe (lr 1e-6, Adafactor, the shaping as run 9 settles it). Watch `reward/base_rank` and
   `reward/rewrite_rank` in the log, not the cosine metrics. Acceptance: MRMR knowledge >= 67 and design above run 6's
   41.5 with BM25 knowledge not below run 6's 58.6, i.e. the first run where a better dev number comes with a
   better MRMR number.

## Outcome of the first run (run 13, Oct 26, 2026)

It did not work as a training signal in this form. Over 300 steps the dev rank score stayed at 0.52 against the
question's own 0.58, top-1 at 45 percent; the length penalty that rode along did the steering and the rewrites
shrank into term-free templates (8B knowledge 62.8, design 31.7; the section in `grpo_runs.md`). Reciprocal rank
over pools of ~150 answers is flat where the policy lives (mean rank 100), so within-group differences are noise.
Before this reward trains again: score the MRMR rewrites of runs 3, 6 and 9 under it offline and check it orders
them as MRMR does; drop the length penalty; and use a denser signal (nDCG@10 or recall@k over hard negatives).

## What it does not fix

Design, traffic and negation under the original query (71.7 / 57.0 / 11.1) stay the ceiling for a replace-mode
rewrite: those questions already contain the identifying terms. A ranking reward makes the policy keep them; it
cannot make a rewrite add terms that are not in the question. Append mode at evaluation time (deferred,
`docs/append_mode.md`) is the other half of that story and is unaffected by this change.
