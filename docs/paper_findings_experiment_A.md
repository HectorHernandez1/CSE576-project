# Experiment A findings for the paper (Dec 7, 2026)

Notes for whoever updates the final report (M3, due Dec 9, 2026). The counts and compute (the 3.4.2 section below) are
in the paper since Dec 7, 2026; the findings themselves are not. Full record: [grpo_runs.md](grpo_runs.md) "Runs 39
and 40", [sol.md](sol.md) "Rows 39 and 40", commit `605e769` on main. All scores are MRMR
nDCG@10 × 100 under the Qwen3-Embedding-8B retriever, scored on the RTX 5090, unless marked otherwise. CIs are paired
per-query bootstrap, 4,000 resamples, 95% (`scripts/eval/compare_runs.py`; JSONs in
`results/grpo/7b_full_se_cap1024/`).

## What experiment A is

- Runs 39 and 40 (`7b_full_se_cap1024`, `_seed1`), trained by Siddharth on Sol (two A100s per seed), Dec 3 to 7, 2026.
- Runs 37 and 38's recipe (Qwen2.5-VL-7B, every weight, StackExchange, rewrite-scored reward under Qwen3-Embedding-0.6B,
  KL 0.008, lr 3e-6) for 300 steps with one change: the rollout token cap raised from 500 to 1,024 (the cap MRMR
  scoring uses), at batch 1 × accumulation 32.
- Why: 64% to 82% of runs 37 and 38's rollouts were cut at 500 tokens, so the reward scored rewrites that stop
  mid-sentence.

## Results

Knowledge (the main subset), against the untrained 7B (69.6 replace / 70.9 append):

| | replace | append |
|---|---|---|
| seed 0 | 70.2, +0.6 [-1.1, +2.3] | 70.5, -0.4 [-1.8, +1.1] |
| seed 1 | 68.8, -0.8 [-2.5, +0.9] | 70.1, -0.8 [-2.2, +0.7] |

All four intervals cross zero. Not a win: the success condition (knowledge above the untrained 7B outside the CI on both
seeds) is not met. No subset is below the untrained 7B outside the CI (nearest: negation append -1.6 [-3.5, +0.2] and
-1.4 [-3.0, +0.1]).

All subsets, nDCG@10:

| policy, mode | knowledge | theorem | negation | design | traffic |
|---|---|---|---|---|---|
| seed 0, replace | 70.2 | 51.0 | 8.3 | 58.8 | 54.8 |
| seed 1, replace | 68.8 | 51.7 | 8.8 | 63.7 | 51.3 |
| untrained 7B, replace | 69.6 | 51.4 | 9.4 | 55.2 | 54.4 |
| seed 0, append | 70.5 | 48.5 | 9.0 | 52.2 | 56.0 |
| seed 1, append | 70.1 | 49.4 | 9.3 | 53.6 | 54.0 |
| untrained 7B, append | 70.9 | 49.0 | 10.7 | 45.3 | 56.2 |

## Findings worth a sentence in the paper

1. **Complete rollouts did not move knowledge.** The cap worked as intended: 6% to 14% of training rollouts were cut
   at the cap (mean length 634 to 733 tokens), against 64% to 82% in runs 37 and 38. Knowledge still sits on the
   untrained 7B. Against runs 37 and 38 all eight knowledge pairings are inside the CI.
2. **Four 7B pairs, eight trained policies, none moved knowledge.** Runs 14/36 (mixed data), 37/38 (four changes,
   rollouts cut at 500), 41/42 (length penalty past 300 tokens), 39/40 (cap at 1,024). Cut, shortened, or complete
   rollouts: same result. This is the strongest single point for "Why RL did not pay" (3.4.4).
3. **The theorem gain of the earlier 7B runs is gone, so it was likely an artefact of the 500-token cap.** Runs 37, 38,
   41 and 42 rose +1.6 to +2.4 on theorem in append mode (outside the CI, all four). Experiment A: -0.6 [-1.6, +0.5]
   and +0.4 [-0.8, +1.5]; it is below runs 37, 38, 41 and 42 outside the CI in six of eight pairings. If the paper
   cites the theorem gain, it should say it only appeared with truncated rollouts.
4. **Design rose under the 8B retriever only.** Under the 8B: +6.9 [+0.6, +13.4] and +8.3 [+1.7, +15.4] in append
   mode, +3.6 [-3.1, +10.3] and +8.5 [+1.8, +15.0] in replace mode. Under the 4B (replace): +1.0 [-5.8, +7.3] and +2.2
   [-3.3, +7.7], inside the CI. Design has 88 queries and a 4-point noise floor. At most a hedged sentence, not a
   headline; the first 7B pair above the untrained 7B on design outside the CI on both seeds (8B, append).
5. **MRMR rewrites got slightly longer, not shorter.** Median tokens on knowledge 435 / 360 against the untrained 7B's
   352 (experiment B, length penalty: 289 / 227). On 61% and 63% of knowledge queries the trained policy ties the
   untrained 7B exactly (replace mode).
6. **Against the untrained 3B's 68.5 bar (append):** seed 0 +2.1 [+0.4, +3.7], seed 1 +1.6 [-0.0, +3.3]; the
   untrained 7B is +2.4 above that bar with no training.
7. **Training signals:** train reward flat (-0.048 → -0.049 seed 0, -0.048 → -0.043 seed 1 over 300 steps); dev reward
   at step 300 -0.040 / -0.046. KL had single-step overflow spikes (largest 1.4 × 10^24; one dev eval `inf`), each
   followed by a return to normal; no stop condition was met.

## What changed in 3.4.2 "What RL training cost" (in the paper since Dec 7, 2026, 10 PM)

The paper's abstract, 3.4.2, Table `tab:compute` and Figure `fig:compute` now include experiment A. Source of every
number: `gpu_hours.csv` and `figures/make_fig1_table2.py` in the report folder of the course repo.

| quantity | before experiment A | in the paper now |
|---|---|---|
| training runs | 37 | 39 (31 of the 3B, 8 of the 7B) |
| 7B runs | 6 | 8 |
| 7B A100-hours | 136 | 188 (136.1 + 52.2) |
| 3B GPU-hours | 134 (113 Sol A100 + 21 RTX 5090) | unchanged |
| total GPU-hours | about 270 | about 322 |
| trained 7B best knowledge (replace) | 70.4 (+0.8, inside CI) | unchanged, 70.4 |
| trained 7B mean knowledge (replace) | 69.5 | unchanged, 69.5 (555.9 / 8 = 69.49) |

- Earlier drafts said 140 GPU-hours for the 3B and 276 in total (this note said 138 and 275). Those sums counted runs
  28 and 29 twice: runs 30 and 31 resumed from their step-300 checkpoints (jobs 818635 and 818636, about 3 h each), and
  their rows in `gpu_hours.csv` carry the full 600 steps. The totals now subtract the shared 5.9 GPU-hours once; the
  figure still plots runs 30 and 31 at their full cost.
- Eight 7B replace-mode knowledge scores for the mean: 68.5, 70.4 (runs 14, 36), 70.3, 68.9 (37, 38), 68.4, 70.4
  (41, 42), 70.2, 68.8 (39, 40).
- Source of the 52.2 A100-hours: Siddharth's 12 job logs on Sol (first log line to last write, × 2 A100s): seed 0
  12.5 h, seed 1 13.6 h; the 3-step test (0.6 h, 1.2 A100-hours) is excluded, as the smoke tests are for the other
  runs. Sol's `sacct` does not show another user's jobs, so this is the only source; the other 7B hours come from
  `sacct`. Say so in a footnote if precision matters.
- Experiment A ran on Siddharth's class allowance, not Hector's. If the compute table splits by person or account,
  put it under Siddharth.
- Run 6 (`3b_full`, the best trained 3B): Hector decided Dec 7, 2026 to quote **68.0**, its score re-scored on the
  RTX 5090, because most runs were scored there (Sol gave 67.7; the docs' "Best so far" table still shows 67.7). Use
  68.0 (+3.6 over the untrained 3B's 64.4) everywhere in the paper, with a footnote that it is the 5090 score.

## Other notes

- Experiments C, D and E (rows 43 to 48) were dropped on Dec 6, 2026; experiment A is the last 7B result.
- Siddharth's contribution (experiment A training) belongs in the contributions table.
