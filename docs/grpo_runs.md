# GRPO runs on the desktop (box 2, step 2)

All MRMR numbers below are with the rewrite replacing the query, the paper's setting. The append-mode numbers these runs were also scored with are archived in [append_mode.md](append_mode.md) and are not part of the comparison.

What each training run changed, what the dev reward did, and what it scored on MRMR. The how-to (commands, what to
watch in the log, memory settings) is in the README section "GRPO training of the rewriter"; the full result tables
with every run as a row are in [results.md](results.md); each run's own report with curves and before/after dev
rewrites is `results/grpo/<run>/report.md`.

| run | change | dev reward | knowledge | design |
|--------------|----------------------------------------|-----------:|----------:|-------:|
| untrained 3B | the prompted baseline | | 64.4 | 15.2 |
| 1 `3b_first` | RQR's learning rate 1e-6, LoRA | -0.062 | 63.4 | 19.7 |
| 2 `3b_lr2e-5` | learning rate 2e-5 | -0.045 | 66.6 | 28.6 |
| 3 `3b_len` | plus a length penalty, 300 steps | -0.022 | **67.1** | **57.3** |
| 4 `3b_len600` | run 3 for 600 steps, KL weight 0.02 | -0.010 | 63.7 | 37.3 |
| 6 `3b_full` (Sol) | RQR's recipe on all the weights: lr 1e-6, fp32, Adafactor, no length shaping | -0.044 | **67.7** | 41.5 |
| 7 `3b_full_len` (Sol) | run 6 plus run 3's length shaping | -0.020 | 65.2 | 44.6 |
| 8 `3b_full_len_lr5e-6` (Sol) | run 7 at five times the rate | -0.000 | 62.2 | 63.4 |
| 9 `3b_full_len200` (Sol) | run 6 plus the shaping from 200 free tokens | -0.028 | 64.7 | 52.0 |
| 11 `3b_full_seed1` (Sol) | run 6 with seed 1 (Queue row 11) | -0.048 | 67.5 | 32.0 |
| 13 `3b_full_retr` (Sol) | run 6 plus the retrieval (rank) reward and run 9's shaping | -0.065 | 62.8 | 31.7 |
| 15 `3b_full_r8b` (Sol, scored on the 5090) | run 6 plus the 8B retriever as the reward embedder, two cards | -0.041 (8B scale) | 65.4 | 20.4 |
| 16 `3b_len_sol` (Sol, scored on the 5090) | run 3's recipe unchanged on an A100 (LoRA 2e-5, length shaping): the reproduction | **-0.008** | 62.4 | 31.3 |
| 17 `3b_len_seed1` | run 3's recipe on run 3's card, seed 1 instead of 0 | -0.008 | 63.5 | 37.9 |
| 18 `vgpo_trl_sol_full` (Sol, Haamid) | run 7's recipe with VGPO's visual-focus advantage weighting | -0.027 | 58.4 | 25.0 |
| 19 `vgpo_trl_sol_seed1` (Sol) | run 18 with seed 1, nothing else changed | -0.018 | 60.3 | 26.5 |
| 20 `3b_full_evqa` (Sol, branch `training-data`) | run 6 on the E-VQA training set: the gold Wikipedia section is the reward's target | **+0.021** | 60.0 | 53.5 |
| 21 `3b_full_evqa_seed1` (Sol, branch `training-data`) | run 20 with seed 1 | +0.017 | 62.6 | 38.4 |
| 22 `3b_full_evqa_append` (Sol, scored on the 5090) | run 20 with the append-scored reward (`reward.score=append`): the reward pays what the rewrite adds to the question | +0.019 | 62.8 | 42.0 |
| 23 `3b_full_evqa_append_seed1` (Sol, scored on the 5090) | run 22 with seed 1 | +0.009 | 57.3 | 45.2 |
| 24 `3b_full_evqa_append_b04` (Sol, scored on the 5090) | run 22 with the KL weight at 0.04 (`grpo.beta`, 5× run 6's 0.008): hold the policy near the reference | -0.003 | 63.3 | 16.5 |
| 25 `3b_full_evqa_append_b04_seed1` (Sol, scored on the 5090) | run 24 with seed 1 | +0.002 | 64.7 | 34.4 |
| 26 `3b_full_evqa_noans_b04` (Sol, scored on the 5090) | run 24 with the prompt without "(3) Draft an answer." (`prompt.variant=no_answer`) in training and evaluation | -0.009 | 59.1 | 17.9 |
| 27 `3b_full_evqa_noans_b04_seed1` (Sol, scored on the 5090) | run 26 with seed 1 | +0.002 | 55.6 | 23.3 |
| 28 `3b_full_evqa_titlesec_b04` (Sol, scored on the 5090) | run 24 with the reward's target changed to the Wikipedia title followed by the gold section (`data.target=title_section`) | +0.007 | 63.7 | 26.6 |
| 29 `3b_full_evqa_titlesec_b04_seed1` (Sol, scored on the 5090) | run 28 with seed 1 | +0.005 | 65.2 | 29.5 |
| no rewrite | original query plus captions | | 63.4 | 71.3 |

Dev reward is the embedding gain at the last evaluation. Knowledge and design are MRMR nDCG@10 times 100 under the
8B retriever with the rewrite replacing the query, the paper's setting. Noise floor is about 1 point on knowledge
and 4 on design. Runs 20 and 21 report a dev reward on a different dev set (256 E-VQA questions, not StackExchange),
so their dev column is not comparable with the rows above (runs 22 to 29 likewise, in append scoring). Runs 22 to 29 trained on Sol and were scored on the 5090 (their Sol copies were
never scored); the A100 and the 5090 decode differently (run 11: 67.5 there, 66.0 here), so their rows compare with
the `_5090` rows of runs 11, 20 and 21 in [results.md](results.md), not with the rows above.

**Run numbers.** A run's number is its row in the Queue table below, where it was claimed; numbers are not in time
order. Run 11 is the row reserved Oct 25 for run 6's second seed (named `3b_full_s1` there, submitted as
`3b_full_seed1`). Runs 16 and 17 landed on `main` and runs 18 and 19 (VGPO) on branch `vgpo-review` while the E-VQA
work was on branch `training-data`, so the E-VQA runs took the next free numbers, 20 and 21; the branches were merged
Nov 7, 2026. Runs 22 to 29 (branch `training-data-merge`) are the runs of the E-VQA tuning campaign
([evqa_tuning.md](evqa_tuning.md)).

## Best so far (updated as runs are scored)

Ranked by MRMR nDCG@10 under the 8B retriever, rewrite replacing the query, knowledge first and design as the
do-no-harm check; the dev reward never picks a winner (run 4 had the best dev reward and the worst MRMR). A run
has to beat the holder by more than the noise floor (1 point on knowledge, 4 on design) to take a row.

| what | holder | knowledge | design | note |
|---|---|---|---|---|
| best trained rewriter | run 3 `3b_len` (desktop, LoRA, lr 2e-5, length penalty) | **67.1** | 57.3 | the policy every new run has to beat |
| best full-weight run on Sol | run 6 `3b_full` (RQR's recipe, lr 1e-6, Adafactor, no length shaping) | 67.7 | 41.5 | knowledge within noise of run 3, design 16 under it: full-weight training alone lifts design from 15 to 42 without ever shortening the rewrites. **Reproduced on knowledge** by run 11 (seed 1): 67.5, paired difference -0.2 [-2.0, +1.5]; design is seed-noisy (32.0, -9.5 [-16.5, -2.4]) |
| reference, no rewrite | original query + captions | 63.4 | **71.3** | design's ceiling: a rewrite can only keep or lose its terms |
| best dev reward (not a criterion) | run 4 `3b_len600` | 63.7 | 37.3 | -0.010 dev reward, the worst MRMR since run 1 (StackExchange dev set; runs 20 and 21 reached +0.021 / +0.017 on the E-VQA dev set, and both scored below the untrained model on knowledge) |
| a different training set (not a winner) | runs 20 and 21 `3b_full_evqa`, `3b_full_evqa_seed1` | 60.0, 62.6 | 53.5, 38.4 | run 6's recipe on E-VQA (gold Wikipedia sections as targets), two seeds: knowledge below run 6 and run 11 in all four pairings (-4.9 to -7.7, every CI below 0) and below the untrained model; the policy learned one-sentence answers (11–14 tokens in training, median 17–19 on MRMR knowledge) |
| the append-scored reward on E-VQA (not a winner) | runs 22 and 23 `3b_full_evqa_append`, `3b_full_evqa_append_seed1` | 62.8, 57.3 | 42.0, 45.2 | run 20's recipe with `reward.score=append`, two seeds, scored on the 5090: the collapse to one-sentence answers happened anyway (median 23 / 16 tokens on knowledge, KL 0.4–0.6), knowledge in replace mode below run 11's 5090 copy (66.0) by -3.2 [-5.7, -0.6] and -8.7 [-11.4, -5.9]; in append mode 68.0 / 67.1 against the untrained 3B's 68.5 and run 11's 68.2, inside the CI. Append-mode design 52.2 / 63.3 is the highest of any run (run 11's copy 29.2): a short rewrite appended to the question keeps its terms |
| the KL weight on the append-scored reward (not a winner) | runs 24 and 25 `3b_full_evqa_append_b04`, `3b_full_evqa_append_b04_seed1` | 63.3, 64.7 | 16.5, 34.4 | run 22's recipe with `grpo.beta=0.04`, two seeds, scored on the 5090: the drift stopped (KL 0.07–0.09 against 0.4–0.6; median 67 / 105 tokens on knowledge against 23 / 16), replace mode came back to the untrained level (seed 1 inside run 11's CI, -1.3 [-3.3, +0.7]; seed 0 -2.7 [-4.9, -0.5]), append mode did not move: 67.8 / 68.1 against the untrained 68.5 and run 11's 68.2, inside every CI. Design's append jump of runs 22 and 23 went with the collapse (17.1 / 30.9). The reward never turned positive: the policy's appended rewrites lower the cosine to the gold section in every 50-step window of both runs |
| the prompt without the answer step on E-VQA (not a winner) | runs 26 and 27 `3b_full_evqa_noans_b04`, `3b_full_evqa_noans_b04_seed1` | 59.1, 55.6 | 17.9, 23.3 | run 24's recipe with the rewrite prompt reduced to BRIGHT's steps (1) and (2) (`prompt.variant=no_answer`) in training and evaluation, two seeds, scored on the 5090: the first pair below the replace floor (64.4) on both seeds, -6.9 [-9.5, -4.4] and -10.4 [-13.3, -7.5] under run 11's 5090 copy; append mode 66.4 / 67.1 against the untrained 3B with the same prompt (67.4) and the standard prompt (68.5), run 26 outside run 11's CI (-1.9 [-3.5, -0.3]). The untrained 3B answers under this prompt too, and the steps-only rewrites are text about the question ("look for documents that discuss the diet of the reptile") that lowers the cosine to the gold section; seed 1 collapsed to 20-token answers despite the KL weight (dev KL 0.51), seed 0 stayed tethered and lost in replace mode. Fourth pair on E-VQA with no run above the untrained model in append mode |
| the title + section reward target on E-VQA (not a winner; the campaign's best E-VQA pair) | runs 28 and 29 `3b_full_evqa_titlesec_b04`, `3b_full_evqa_titlesec_b04_seed1` | 63.7, 65.2 | 26.6, 29.5 | run 24's recipe (KL 0.04, append-scored reward) with the reward's target changed from the gold section to the Wikipedia title followed by the section (`data.target=title_section`, passed its offline check first), two seeds, scored on the 5090: append-mode knowledge 68.4 / 68.4 against the untrained 3B's 68.5 (-0.1 [-1.5, +1.2] and -0.1 [-1.7, +1.5]) and run 11's 5090 copy (+0.1 on both); replace mode 63.7 / 65.2, the first E-VQA pair inside the untrained floor's CI on both seeds (-0.6 [-2.6, +1.4], +0.9 [-1.3, +3.0]). The first pair whose dev reward turned positive (appended rewrite above the question's cosine from step 250 on both seeds), and its rewrites of 60 tokens or more beat the untrained 3B by 1 to 4 points in replace mode while the shorter ones lose 5 to 8: the lever pays for naming the entity as designed, and the gain is cancelled by the short rewrites. Fifth pair on E-VQA with no run above the untrained model in append mode; the campaign closes here |
| training length on the title-target recipe (not a winner) | runs 30 and 31 `3b_full_evqa_titlesec_b04_s600`, `_seed1` | 63.2, 62.6 | 34.0, 34.9 | runs 28 and 29 resumed from step 300 to 600, nothing else changed, scored on the 5090: the dev reward more than doubled (+0.016 / +0.018) while knowledge stayed inside the CI of the parents and the bar in append mode (68.1 / 67.5) and run 31 lost 2.6 on run 29 in replace mode; design the campaign's highest. Training length is not the lever; the dev reward and MRMR part ways past step 300 ("Runs 30 and 31") |
| a floor on rollout length on the title-target recipe (not a winner) | runs 32 and 33 `3b_full_evqa_floor_b04`, `_seed1` | 61.9, 64.5 | 16.4, 17.8 | runs 28 and 29's recipe with 0.03 of reward charged to rollouts under 60 tokens (passed its offline check first), two seeds, scored on the 5090: the rollouts stayed long (median 138 / 149 tokens, 22% / 18% under 60) and the dev reward never turned positive (-0.010 / -0.007 at step 300, KL 0.016 / 0.019); knowledge 66.6 / 67.2 in append mode, under runs 28 / 29 and the bar (run 32 outside the CI), design back at the untrained 15.2. The reward's only free direction was length and the floor closed it ("Runs 32 and 33") |
| StackExchange and E-VQA mixed half and half (not a winner) | runs 34 and 35 `3b_full_mix_titlesec_b04`, `_seed1` | 63.4, 64.6 | 30.3, 28.2 | runs 28 and 29's recipe on a pool of 7,000 E-VQA and 7,000 StackExchange questions, each set with its own reward target, two seeds, scored on the 5090: knowledge 68.0 / 67.5 in append mode against the untrained 3B's 68.5 (-0.5 [-2.0, +1.0], -1.0 [-2.4, +0.4]) and inside the CI of runs 28 and 29 in both modes; in replace mode under run 6's 5090 copy (68.0) by -4.6 [-6.8, -2.4] and -3.4 [-5.6, -1.2]. On knowledge queries the policy writes runs 28 and 29's short rewrites (median 82 / 83 tokens against 206 / 189 for runs 6 and 11), on theorem queries it writes long and keeps the untrained score; the StackExchange half of the dev reward stayed negative (-0.012). Eighth pair with E-VQA in the pool and none above the untrained model in append mode ("Runs 34 and 35") |
| the 7B policy, every weight, on the mixed recipe (not a winner: training changed nothing) | runs 14 and 36 `7b_full_mix_titlesec_b04`, `_seed1` | 68.5, 70.4 | 56.1, 55.9 | runs 34 and 35's recipe and data with Qwen2.5-VL-7B as the policy, full fine-tuning in fp32 over two A100s, two seeds, scored on the 5090: knowledge against the untrained 7B (69.6 replace / 70.9 append under the 8B) -1.1 [-2.5, +0.2] and +0.8 [-0.8, +2.3] in replace mode, -0.5 [-1.7, +0.7] and +0.2 [-1.2, +1.6] in append mode (70.4 / 71.1); every other subset inside the CI too. KL stayed at 0.002 to 0.004 and the dev reward did not move (-0.015 → -0.015, -0.016 → -0.014): the policy is the untrained 7B. Both seeds are above the untrained 3B's 68.5 in append mode outside the CI (+1.9 [+0.3, +3.5], +2.6 [+0.9, +4.3]), as the untrained 7B is (+2.4 [+0.7, +4.0]): the gain is the model's size, not the training ("Runs 14 and 36") |
| the 7B policy with four changes at once (not a winner: the policy moved, knowledge did not) | runs 37 and 38 `7b_full_lr3e-6_s600`, `_seed1` | 70.3, 68.9 | 55.7, 49.4 | the 7B, every weight, on run 6's data and reward (StackExchange, rewrite-scored, KL 0.008) at three times the learning rate (3e-6), capped rollouts unmasked, 600 steps, two seeds, scored on the 5090: KL reached 0.1 (0.003 in runs 14 and 36) and knowledge stayed inside the CI of the untrained 7B (69.6 replace / 70.9 append): +0.7 [-0.9, +2.2] and -0.8 [-2.4, +0.9] in replace mode, +0.0 [-1.4, +1.5] and -0.7 [-2.2, +0.8] in append mode. Theorem in append mode +1.7 on both seeds, outside the CI; seed 1 lost traffic (-6.0 [-11.3, -0.9] replace, -4.9 [-9.9, -0.3] append). See "Runs 37 and 38" |
| the 7B with a length penalty past 300 tokens (not a winner: shorter rewrites, knowledge unchanged) | runs 41 and 42 `7b_full_se_len300`, `_seed1` | 68.4, 70.4 | 48.2, 53.4 | experiment B: runs 37 and 38's recipe for 300 steps with up to 0.05 of reward charged on the tokens past 300, two seeds, scored on the 5090: against the untrained 7B (69.6 replace / 70.9 append) knowledge -1.2 [-2.8, +0.4] and +0.8 [-1.1, +2.7] in replace mode, -1.5 [-2.9, -0.2] and -0.1 [-1.6, +1.4] in append mode (69.4 / 70.8): seed 0 below it outside the CI in append mode. The MRMR rewrites got shorter (knowledge median 289 / 227 tokens against 352) without a gain. Theorem in append mode +1.6 and +2.4, outside the CI, as in runs 37 and 38. See "Runs 41 and 42" |
| the 7B with the rollout cap at 1,024 tokens (not a winner: complete rollouts, knowledge unchanged) | runs 39 and 40 `7b_full_se_cap1024`, `_seed1` | 70.2, 68.8 | 58.8, 63.7 | experiment A (Siddharth): runs 37 and 38's recipe for 300 steps with the rollout cap raised from 500 to 1,024 tokens, two seeds, scored on the 5090: 6% to 14% of the rollouts cut at the cap instead of 64% to 82%. Against the untrained 7B (69.6 replace / 70.9 append) knowledge +0.6 [-1.1, +2.3] and -0.8 [-2.5, +0.9] in replace mode, -0.4 [-1.8, +1.1] and -0.8 [-2.2, +0.7] in append mode (70.5 / 70.1): inside the CI on both seeds, no subset below it outside the CI. Design under the 8B +6.9 and +8.3 in append mode and +8.5 (seed 1) in replace mode, outside the CI, not under the 4B (+1.0, +2.2). The theorem gain of runs 37, 38, 41 and 42 is gone (-0.6, +0.4 in append mode). See "Runs 39 and 40" |
| highest design of a trained rewriter (not a winner) | run 8 `3b_full_len_lr5e-6` | 62.2 | 63.4 | 65-token restatements of the question: design nears the no-rewrite ceiling, knowledge falls below the untrained model; dev gain 0.000 with KL spikes to 14 |
| the retriever as the reward (not a winner) | run 15 `3b_full_r8b` | 65.4 | 20.4 | the dev reward rose at all six evals while MRMR fell below run 6 on every subset: the training targets (StackExchange accepted answers) are the gap, not the embedder; the policy learned to commit to a short answer |
| run 3's recipe replayed on Sol (not a winner) | run 16 `3b_len_sol` | 62.4 | 31.3 | the same LoRA recipe and seed on an A100 shortened twice as far (45-token restatements against run 3's 96) and lost the drafted-answer content: knowledge and BM25 below the untrained model, the best dev reward of any length-shaped run; run 3's result is a trajectory, not a recipe |
| run 3's recipe, second seed on the 5090 (not a winner) | run 17 `3b_len_seed1` | 63.5 | 37.9 | the same card, config and data as run 3 with seed 1: knowledge within noise of untrained, design 19 under run 3, rewrites 63 tokens on knowledge against run 3's 95; with run 16 it puts run 3 as the high draw, not the expected result, of this recipe |
| VGPO advantage shaping on run 7's recipe (not a winner) | runs 18 and 19 `vgpo_trl_sol_full`, `vgpo_trl_sol_seed1` | 58.4, 60.3 | 25.0, 26.5 | the same full-weight recipe as run 7 (65.2 / 44.6) with VGPO reweighting the token and trajectory advantages by visual focus, two seeds: 5 to 7 under run 7 on knowledge and 18 to 20 under it on design, the two seeds within 2 points of each other; run 18's traffic gain (52.8 against 48.7) did not repeat (49.6) |
| first ranking reward (not a winner) | run 13 `3b_full_retr` | 62.8 | 31.7 | the rank score never rose above the question's own in 300 steps, so the length penalty did the steering and the rewrites became term-free templates; a reward is tested offline against MRMR before the next run trains on it |

## Reward check (Oct 26, 2026): does the reward embedder agree with MRMR?

`scripts/eval/reward_vs_mrmr.py` pays the trainer's reward, the cosine gain of a rewrite over the original query
towards the gold documents, for the MRMR rewrites of every scored run, and compares it with the nDCG@10 those
rewrites earned under the 8B retriever (`results/reward_check/<embedder>.json`, computed on the 5090).

| embedder as reward | knowledge: Spearman per query (median over runs) | knowledge: orders the 8 runs | design: per query | design: orders the runs |
|---|---|---|---|---|
| Qwen3-Embedding-0.6B (runs 1 to 13) | 0.38 | 0.71 | 0.59 | 0.79 |
| Qwen3-Embedding-8B (run 15) | **0.55** | 0.62 | 0.52 | 0.69 |

Read. Per query, the 8B knows which knowledge rewrites helped much better than the 0.6B (0.55 against 0.38, sign
agreement 0.78 against 0.70), and it puts run 6 first, then runs 3 and 2, then the untrained model: the order MRMR
gives. Both embedders over-pay one run: run 8's 65-token restatements of the question get a better cosine gain than
the untrained model under both while scoring the worst nDCG, which is why the across-run correlation is not higher
and why no cosine reward will separate restating from answering by itself. On design, both embedders pay a positive
gain only to the two runs that kept the question's terms (runs 3 and 8) and a negative one to the rest, and the
per-query correlation for those two is low (0.07 to 0.4): design is decided by terms, not by closeness. Every
knowledge gain is negative in absolute terms, even for runs whose nDCG rose, so the reward's sign means nothing and
only its order does. Conclusion at the time: the 8B is the better proxy and run 15 is worth its two cards.

**After run 15.** Its MRMR rewrites get an 8B gain of -0.014 against run 6's -0.001, so on MRMR the 8B reward ranks
run 15 below run 6, correctly (nDCG 65.4 against 68.0), while on the StackExchange dev set the same reward rose at
every one of run 15's six evals. The reward is consistent with the metric; the training data is not consistent
with the benchmark. The accepted answers the trainer pays closeness to are short and commit to one answer; MRMR's
gold documents are long and explanatory. A policy that learns the first gets worse at the second.

## Queue (claim a row before you submit; see [team.md](team.md))

Runs 1 to 4 trained on the desktop (LoRA, `configs/grpo.yaml`); from run 6 on, Sol trains all the weights
(`configs/grpo_sol.yaml`). Sol variants compare to run 6 (RQR's recipe on full weights, the Sol baseline chosen Oct 25), desktop runs to run 3. A row is claimed by committing
it with your name and status `claimed`; `done` rows carry knowledge and design under the 8B retriever.

| # | run | owner | hypothesis | command | status |
|---|---|---|---|---|---|
| 5 | `3b_append` | Hector (desktop) | run 3's config with `reward.score=append`: a paraphrase of the query earns nothing, so the drift of run 4 should not happen | `scripts/launch.sh grpo_3b_append uv run python scripts/grpo/02_train.py --run-name 3b_append --set reward.score=append` | claimed |
| 6 | `3b_full` | Hector (Sol) | RQR's recipe on all the weights: lr 1e-6, fp32 master, Adafactor, no length shaping (the Sol config lacked run 3's length penalty and unmasked truncation until Oct 24; what full-weight training alone buys) | `sbatch scripts/grpo/sol_train.sbatch` | done Oct 25, 2026: 8B knowledge 67.7, design 41.5 (job 66510556, 4 h 40 min; eval job 66545109) |
| 7 | `3b_full_len` | Hector (Sol) | run 3's recipe on all the weights: length penalty 0.05 from 128 tokens, truncated rollouts unmasked, KL 0.008, lr 1e-6; isolates the shaping | `sbatch scripts/grpo/sol_train.sbatch --run-name 3b_full_len` | done Oct 25, 2026: 8B knowledge 65.2, design 44.6 (job 66526218, 5 h 45 min; eval job 66526223); best dev gain of any run, -0.020, and worse MRMR than run 6 |
| 8 | `3b_full_len_lr5e-6` | Hector (Sol) | run 7 at five times the learning rate; isolates the rate | `sbatch scripts/grpo/sol_train.sbatch --run-name 3b_full_len_lr5e-6 --set grpo.learning_rate=5e-6` | done Oct 25, 2026: 8B knowledge 62.2, design 63.4 (job 66560142, 4 h 51 min; scored on the 5090); KL blew up to 14, dev gain 0, the policy repeats the question |
| 9 | `3b_full_len200` | Hector (Sol) | run 6's recipe with the length penalty starting at 200 free tokens instead of 128, so rewrites land near run 3's ~100 tokens instead of run 7's 72 | `sbatch scripts/grpo/sol_train.sbatch --run-name 3b_full_len200 --set reward.length_free_tokens=200` | done Oct 25, 2026: 8B knowledge 64.7, design 52.0 (job 66585425, 5 h 41 min; eval job 66603027); rewrites landed at 104 tokens as planned, knowledge fell to the untrained level anyway |
| 10 | `3b_full_append` | open | run 6's recipe with the append-scored reward | `sbatch scripts/grpo/sol_train.sbatch --run-name 3b_full_append --set reward.score=append` | open |
| 11 | `3b_full_s1` (submitted as `3b_full_seed1`) | Sai (Sol, branch `training-data`) | run 6's recipe with seed 1: the size of seed noise on full weights | `sbatch -t 7:00:00 scripts/grpo/sol_train.sbatch --run-name 3b_full_seed1 --set reward.length_penalty=0 grpo.mask_truncated_completions=true grpo.seed=1` (the two settings undo what `grpo_sol.yaml` gained after run 6, so this is run 6's recipe) | done Nov 5, 2026: 8B knowledge 67.5, design 32.0 (job 511556, 5 h 20 min training, no restarts; eval job 525239, 34 min); knowledge reproduces run 6 (-0.2 [-2.0, +1.5]), design does not |
| 12 | `3b_full_dropped` | open | a penalty for dropping the question's identifying terms (needs `reward.py`, PR first): the direct version of what run 13's rewrites lost; no length penalty | after the PR | open |
| 13 | `3b_full_retr` | Hector (Sol, branch `retrieval-reward`, PR #2) | the retrieval reward: reciprocal rank of the accepted answer among the site's answers under the 0.6B ([retrieval_reward.md](retrieval_reward.md)), run 9's shaping (free zone 200), lr 1e-6; the fix for the reward diverging from MRMR | from the branch clone: `sbatch scripts/grpo/sol_train.sbatch --run-name 3b_full_retr --set reward.score=retrieval reward.length_free_tokens=200` | done Oct 26, 2026: 8B knowledge 62.8, design 31.7 (job 66597129, 5 h 55 min; eval job 66608395, also scored on the 5090); the dev rank score stayed at 0.52 against the question's 0.58 for the whole run, the length penalty did the steering, rewrites became term-free templates |
| 15 | `3b_full_r8b` | Hector (Sol) | run 6's recipe with the MRMR retriever itself as the reward embedder (Qwen3-Embedding-8B instead of the 0.6B): removes the proxy-embedder gap that every failed run optimised against; no length penalty; the 8B on a second A100; a fixed pool of 8,000 questions so the targets embed in minutes (a 300-step run sees 600) | `sbatch -G a100:2 -t 7:00:00 scripts/grpo/sol_train.sbatch --run-name 3b_full_r8b --set reward.embedder=Qwen/Qwen3-Embedding-8B reward.batch_size=8 reward.device=cuda:1 reward.targets_cache=artifacts/reward_targets/Qwen3-Embedding-8B.npz data.train_sample=8000` | running since Oct 26, 06:19 (job 66618217; the first attempt, 66617964, got one card on each of two nodes and died at start-up); targets for the 8,256-question pool embedded in 10 min, mean base cos 0.644; the offline reward check favours the 8B (section above); done Oct 26, 2026: 5 h 53 min on two A100s (sg008), scored on the 5090 at 12:53: 8B knowledge 65.4, design 20.4, BM25 knowledge 52.2 (run 6 on the same card 68.0 / 35.7 / 58.6); dev reward -0.079 -> -0.041 at every eval while MRMR fell |
| 16 | `3b_len_sol` | Hector (Sol) | the professor's ask (Oct 27, 2026): run 3's recipe unchanged on an A100, so the project's best run is reproduced card for card before its recipe is changed again. LoRA r=16 at 2e-5, bf16, AdamW, run 3's length shaping (0.05 from 128 tokens), KL weight 0.008, 300 steps, seed 0: `configs/grpo.yaml` is run 4's file (600 steps, KL 0.02), so those two keys are set back; the three keys added since (`train_sample`, `device`, `targets_cache`) are null and change nothing. Scored on Sol by the eval job and on the 5090, where run 3 was scored | `sbatch scripts/grpo/sol_train.sbatch --config configs/grpo.yaml --run-name 3b_len_sol --set grpo.beta=0.008 grpo.max_steps=300` | done Oct 28, 2026: job 66751909 on sg239, 5 h 48 min (19 min of it embedding the 70k targets), no restarts; scored on the 5090 at 04:51: 8B knowledge 62.4, design 31.3, BM25 knowledge 44.3 (run 3 on the same card 67.1 / 57.3 / 54.8); dev reward -0.083 -> -0.008, run 3's -0.084 -> -0.022; MRMR rewrites 45 tokens on knowledge against run 3's 96 |
| 17 | `3b_len_seed1` | Hector (5090) | run 16 showed run 3's recipe does not reproduce on an A100; this asks whether run 3 itself was one lucky draw: run 3's recipe on run 3's card, only the seed changed (0 -> 1). Same keys set back as run 16 (`grpo.beta=0.008`, `grpo.max_steps=300`); whisper-server (4 GB) stays resident | `scripts/launch.sh train_3b_len_seed1 uv run python scripts/grpo/02_train.py --run-name 3b_len_seed1 --set grpo.beta=0.008 grpo.max_steps=300 grpo.seed=1` | done Oct 29, 2026: 3 h 34 min on the 5090, no restarts; scored on the 5090 at 09:10: 8B knowledge 63.5, design 37.9, BM25 knowledge 50.8 (run 3: 67.1 / 57.3 / 54.8); dev reward -0.090 -> -0.008, the same final value as run 16 |
| 14 | `7b_full_mix_titlesec_b04` (claimed Nov 18, 2026 as the LoRA run `7b_lora_mix_titlesec_b04`; the row was `7b_full` before) | Hector (Sol, branch `7b-hector`; claimed Nov 18, 2026 for Siddharth on `7b-run`, taken over Nov 21, 2026) | the 7B policy (Qwen2.5-VL-7B) on runs 34 and 35's recipe and data, every weight trained: StackExchange and E-VQA half and half, each set against its own reward target, append-scored reward, KL weight 0.04, no length shaping, full fine-tuning in fp32 with Adafactor at 1e-6, 300 steps (`configs/grpo_sol_7b_full_mix.yaml`). Against runs 34 and 35 only the policy's size changes. Every weight of the 7B does not fit one 80 GB A100 (fp32 weights 31 GiB + gradients 31 GiB + the reference copy 31 GiB + vLLM 27 GiB), so one process spreads the layers over two A100s (`policy.max_memory`, no distributed training). Question: does the larger policy pass its own untrained level where the 3B on this recipe stayed on the untrained 3B? Bars under the 8B: the untrained 7B, knowledge 69.2 replace / 70.0 append, design 58.8 / 47.4; runs 34 and 35, knowledge 63.4 / 64.6 replace, 68.0 / 67.5 append. Two A100s, 8 h limit (the class QOS's 960 GPU-minutes), `MMRQR_NO_EVAL=1`, scored on the 5090 in both modes. Hector lifted the Oct 24, 2026 block on the 7B on Nov 18, 2026. The LoRA version on one A100 (`configs/grpo_sol_7b_mix.yaml`, `scripts/grpo/sol_7b.sh --lora`) stays as the fallback | from a clone on the branch (`/scratch/hehernan/CSE576-7b-hector`): `scripts/grpo/sol_7b.sh --steps-per-job 100 --no-smoke` (account `class_cse57669240fall2026`, two A100s, 96 GB of RAM, 4 h a job; each job trains 100 steps, stops at its checkpoint and submits the next: three jobs) | done Nov 23, 2026: three jobs of 100 steps a seed (2165623, 2172109, 2264419: 2 h 35 min, 2 h 24 min, 2 h 27 min), no restarts; the first two on `class_cse57669240fall2026`, the last on `class_cse59827694spring2026` after a day in the queue ([sol.md](sol.md)); scored on the 5090 Nov 23. Knowledge 68.5 replace, 70.4 append, against the untrained 7B's 69.6 / 70.9 under the 8B (scored the same night; the 69.2 / 70.0 and 58.8 / 47.4 in this row's bars are its 4B-retriever scores): inside the CI, training changed nothing ("Runs 14 and 36"). Claimed Nov 18, 2026; submitted Nov 21, 2026 (job ids in docs/sol.md "The 7B run"). Ready: the 7B weights are in the shared copy (job 1918914). Tested on Hector's account from a second clone on the branch, all on `class_cse57669240fall2026`: with 8.9 GiB of the weights on the first card the second ran out of memory at the first step (jobs 1922148 and 2070661); with 12.4 GiB (`[15GiB, 24GiB]`, job 2084091) and with 11.5 GiB (job 2084092) three steps at the real settings ran, 69 s a step, peaks 70.5 / 67.2 and 67.4 / 70.2 GiB of the two 79 GiB cards, 19 min from job start to the first step. 300 steps are 5.8 h plus six dev evals: one 8 h job or two. A dev eval and a resume from a checkpoint passed in job 2149727 (64 dev questions in 5.3 min, so 21 min for the 256; 729 tensors resumed; the job reached its 64 GB of RAM, hence 96 GB). One 8 h job would not have finished the run (5.8 h of steps, 2.1 h of dev evals, 19 min to the first step), so it is cut at checkpoints into three jobs of 100 steps (`MMRQR_STEPS_PER_JOB`, `02_train.py --stop-after`), each about 3 h under a 4 h limit: two such jobs are the class QOS's 960 GPU-minutes, so both seeds train side by side. The LoRA fallback: smoke job 1918915, two steps in job 1920771 (52 s each, peak near 49 GB) |
| 18 | `vgpo_trl_sol_full` | hjuvale (Sol, `vgpo-policy`) | Main TRL VGPO run on Sol; test whether visual-focus advantage shaping improves retrieval rewrites against the full-weight GRPO baseline | `sbatch scripts/vgpo_trl/sol_train.sbatch` | done Nov 1, 2026: training job 123063 (Oct 31, about 6 h), eval job 206168 (Nov 1, 22 min) after three eval submissions failed at start-up; 8B knowledge 58.4, design 25.0, BM25 knowledge 40.8 (run 7: 65.2 / 44.6 / 52.1); the row was added after the run, not claimed before it |
| 19 | `vgpo_trl_sol_seed1` | Hector (Sol, `vgpo-review`) | run 18 with seed 1, nothing else changed: is VGPO's 7-point knowledge gap to run 7 larger than the seed spread? (runs 16 and 17 moved run 3's recipe by 4 knowledge and 19 design points on a seed alone.) Also the first run of the branch with the review fixes: tests, the report step in `sol_eval.sbatch`, the tables | `sbatch scripts/vgpo_trl/sol_train.sbatch --run-name vgpo_trl_sol_seed1 --set grpo.seed=1` | done Nov 2, 2026: training job 301700 on sg018, 5 h 47 min, no restarts, submitted after the whole suite passed on the Sol login node (81 tests); eval and report job 316283 done at 12:47; 8B knowledge 60.3, design 26.5, BM25 knowledge 42.4 (run 18: 58.4 / 25.0 / 40.8; run 7: 65.2 / 44.6 / 52.1); dev reward -0.080 -> -0.018 (run 18 -0.027, run 7 -0.020) |
| 20 | `3b_full_evqa` | Sai (Sol, branch `training-data`) | run 6's recipe on the E-VQA training set (`data/evqa`, 7,000 hit-rank-sampled questions, the gold Wikipedia section as the reward's target, [training_set.md](training_set.md)): reference-document targets instead of accepted answers fix run 15's answer-committing | `sbatch -t 7:00:00 scripts/grpo/sol_train.sbatch --run-name 3b_full_evqa --set paths.train_data=data/evqa reward.length_penalty=0 grpo.mask_truncated_completions=true` | done Nov 5, 2026: 8B knowledge 60.0, design 53.5 (job 511444 on sg005, 2 h 32 min training, no restarts; eval job 519211, 24 min); claimed here after the run, not before it |
| 21 | `3b_full_evqa_seed1` | Sai (Sol, branch `training-data`) | run 20 with seed 1 | run 20's command with `--run-name 3b_full_evqa_seed1` and `grpo.seed=1` | done Nov 5, 2026: 8B knowledge 62.6, design 38.4 (job 511521 on sg012, 3 h 0 min training, no restarts; eval job 520482, 30 min); claimed here after the run |
| 22 | `3b_full_evqa_append` | Hector (Sol, branch `training-data-merge`) | run 20 (run 6's recipe on E-VQA) with the append-scored reward (`reward.score=append`, Queue row 10's idea, `configs/grpo_sol_evqa.yaml`): the reward pays only what the rewrite adds to the question, so the one-sentence-answer collapse of runs 20 and 21 should not pay; success is knowledge above the untrained 3B's append score (68.5, 8B) outside the paired CI on both seeds, and not below its replace score (64.4) ([evqa_tuning.md](evqa_tuning.md) step 2). Trained on Sol with `MMRQR_NO_EVAL=1`, scored on the 5090 in both modes against run 11 scored on the same card | `MMRQR_NO_EVAL=1 sbatch -t 7:00:00 scripts/grpo/sol_train.sbatch --config configs/grpo_sol_evqa.yaml` | done Nov 7, 2026: 8B knowledge 62.8 replace / 68.0 append, design 42.0 / 52.2, scored on the 5090 (job 673857, 2 h 53 min, no restarts) |
| 23 | `3b_full_evqa_append_seed1` | Hector (Sol, branch `training-data-merge`) | run 22 with seed 1 (two seeds per condition: runs 20 and 21 differed by 2.6 knowledge and 15 design points) | `MMRQR_NO_EVAL=1 sbatch -t 7:00:00 scripts/grpo/sol_train.sbatch --config configs/grpo_sol_evqa.yaml --run-name 3b_full_evqa_append_seed1 --set grpo.seed=1` | done Nov 7, 2026: 8B knowledge 57.3 replace / 67.1 append, design 45.2 / 63.3, scored on the 5090 (job 673858, 2 h 37 min, no restarts) |
| 24 | `3b_full_evqa_append_b04` | Hector (Sol, branch `training-data-merge`) | run 22 with the KL weight at 0.04 (`grpo.beta`, 5× run 6's 0.008; [evqa_tuning.md](evqa_tuning.md) step 3): runs 22 and 23 drifted to KL 0.4–0.6 (dev KL up to 1.45) while their rollouts shrank to 11–26 tokens; run 11, which held 68.2 in append mode, stayed at KL 0.01. A KL weight that keeps the policy near the reference should keep the question-restating rewrites and stop the drift; success is knowledge above 68.5 in append mode outside the paired CI on both seeds, and not below 64.4 in replace mode. Trained with `MMRQR_NO_EVAL=1`, scored on the 5090 | `MMRQR_NO_EVAL=1 sbatch -t 7:00:00 scripts/grpo/sol_train.sbatch --config configs/grpo_sol_evqa.yaml --run-name 3b_full_evqa_append_b04 --set grpo.beta=0.04` | done Nov 7, 2026: 8B knowledge 63.3 replace / 67.8 append, design 16.5 / 17.1, scored on the 5090 (job 681953, 3 h 02 min, no restarts) |
| 25 | `3b_full_evqa_append_b04_seed1` | Hector (Sol, branch `training-data-merge`) | run 24 with seed 1 | `MMRQR_NO_EVAL=1 sbatch -t 7:00:00 scripts/grpo/sol_train.sbatch --config configs/grpo_sol_evqa.yaml --run-name 3b_full_evqa_append_b04_seed1 --set grpo.beta=0.04 grpo.seed=1` | done Nov 7, 2026: 8B knowledge 64.7 replace / 68.1 append, design 34.4 / 30.9, scored on the 5090 (job 681954, 2 h 59 min, no restarts) |
| 26 | `3b_full_evqa_noans_b04` | Hector (Sol, branch `training-data-merge`) | run 24 with the prompt without "(3) Draft an answer." in training and evaluation (`prompt.variant=no_answer`, [evqa_tuning.md](evqa_tuning.md) step 4): runs 22–25 showed the append-scored reward pays nothing for a drafted answer and the 3B's rollouts are answers (30–84% one sentence), so the reward never turned positive; steps (1) and (2) alone, what the documents should contain, are what append mode can pay for. The KL weight 0.04 and the append-scored reward stay. Needs the `prompt.variant` code lever (trainer, report, `01_prompted_vlm.py`, `03_eval_policy.sh`) and a smoke run first; the untrained 3B is scored with the same prompt on the 5090 as the pair's own bar. Success: knowledge above 68.5 and above that bar in append mode outside the paired CI on both seeds, not below 64.4 in replace mode | `MMRQR_NO_EVAL=1 sbatch -t 7:00:00 scripts/grpo/sol_train.sbatch --config configs/grpo_sol_evqa.yaml --run-name 3b_full_evqa_noans_b04 --set grpo.beta=0.04 prompt.variant=no_answer` | done Nov 8, 2026: 8B knowledge 59.1 replace / 66.4 append, design 17.9 / 24.8, scored on the 5090 (job 695617, 3 h 04 min, no restarts; report job 711348). Submitted Nov 7, 2026 as job 695617 (`--dependency=afterok` the smoke 695616, `3b_full_evqa_noans_smoke`, passed in 5 min 37 s; the code lever is commit 63a2933). The pair's own bar, the untrained 3B with the same prompt, scored on the 5090 the same day (`results/rewrites/Qwen2.5-VL-3B-Instruct.no_answer`): knowledge 63.2 replace / 67.4 append (against 64.4 / 68.5 with the standard prompt, paired -1.2 [-3.6, +1.1] and -1.1 [-2.7, +0.4]), design 24.8 / 22.6 (+9.5 / +9.3, beyond the noise), median knowledge rewrite 119 tokens. Account check (Sandipan's caution, [sol.md](sol.md)): every job of the campaign, smokes and reports included (673803 to 695618), bills `class_cse57669240fall2026`; `sacctmgr show assoc` lists only the two class accounts, no sponsored one |
| 27 | `3b_full_evqa_noans_b04_seed1` | Hector (Sol, branch `training-data-merge`) | run 26 with seed 1 | `MMRQR_NO_EVAL=1 sbatch -t 7:00:00 scripts/grpo/sol_train.sbatch --config configs/grpo_sol_evqa.yaml --run-name 3b_full_evqa_noans_b04_seed1 --set grpo.beta=0.04 prompt.variant=no_answer grpo.seed=1` | done Nov 8, 2026: 8B knowledge 55.6 replace / 67.1 append, design 23.3 / 30.9, scored on the 5090 (job 695618, 2 h 50 min, no restarts; report job 732917); submitted Nov 7, 2026 (`--dependency=afterok` the smoke 695616), every job on `class_cse57669240fall2026` |
| 28 | `3b_full_evqa_titlesec_b04` | Hector (Sol, branch `training-data-merge`) | run 24 with the reward's target changed from the gold Wikipedia section to the article's title followed by the section (`data.target=title_section`, [evqa_tuning.md](evqa_tuning.md) step 5): the gold id names the article (`WikiWeb_<title>_<n>`), so the reward pays for naming the entity in the image as well as for the section's content. Passed its offline check first ("Reward checks (Nov 8, 2026)" below): it orders the ten E-VQA policies by MRMR knowledge (append) better than the section target (Spearman +0.152 against +0.115), agrees with E-VQA's own retrieval per query as well as the section does (mean rho 0.278 against 0.280), and pays the title oracle ten times the gold-answer oracle (+0.187 against +0.019; the section target 5.7 times). The title alone failed (Spearman -0.079). KL weight 0.04 and the append-scored reward stay. Success: knowledge above 68.5 in append mode outside the paired CI on both seeds, not below 64.4 in replace mode; scored on the 5090 | `MMRQR_NO_EVAL=1 sbatch -t 7:00:00 scripts/grpo/sol_train.sbatch --config configs/grpo_sol_evqa.yaml --run-name 3b_full_evqa_titlesec_b04 --set grpo.beta=0.04 data.target=title_section` | done Nov 9, 2026: 8B knowledge 63.7 replace / 68.4 append, design 26.6 / 23.4, scored on the 5090 (job 757971, 2 h 57 min, no restarts; report rendered on the 5090). Submitted Nov 8, 2026, ~16:20 MST as job 757971 (`--dependency=afterok` the smoke 757970, `3b_full_evqa_titlesec_smoke`, 45 min limit; the first run of a non-section target), `MMRQR_NO_EVAL=1`, `--account=class_cse57669240fall2026` (checked in `squeue`); hehernan's fairshare on the account 0.17 |
| 29 | `3b_full_evqa_titlesec_b04_seed1` | Hector (Sol, branch `training-data-merge`) | run 28 with seed 1 | `MMRQR_NO_EVAL=1 sbatch -t 7:00:00 scripts/grpo/sol_train.sbatch --config configs/grpo_sol_evqa.yaml --run-name 3b_full_evqa_titlesec_b04_seed1 --set grpo.beta=0.04 data.target=title_section grpo.seed=1` | done Nov 9, 2026: 8B knowledge 65.2 replace / 68.4 append, design 29.5 / 29.2, scored on the 5090 (job 757972, 2 h 59 min, no restarts; report rendered on the 5090); submitted Nov 8, 2026 as job 757972 (afterok the smoke 757970), `MMRQR_NO_EVAL=1`, class account |
| 30 | `3b_full_evqa_titlesec_b04_s600` | Hector (Sol, branch `training-data-merge`) | run 28 continued from its step-300 checkpoint to 600 steps, nothing else changed (Hector, Nov 9, 2026: the cheapest untried knob, with direct evidence: the dev reward was still rising at step 300 on both seeds, +0.007 and +0.005, KL 0.03–0.05, no collapse; the LR schedule is constant, so nothing but the stop step changes). The new run dir is prepared by hand on Sol before the submit: a hard link of run 28's `checkpoints/checkpoint-300/`, copies of its `checkpoints/completions/` (the report's before/after examples) and `targets.npz`, and its `config.resolved.json`; `sol_train.sbatch` then sees the checkpoint and passes `--resume`, and `grpo.max_steps` is the one setting a resumed run may change. Needed the resume check fixed first: it read the resolved config in the wrong shape and refused every real resume, and compared `run_name` (the same commit as this row). Seed 0 is the gate for the pair (the first continuation of a finished run under a new name): seed 1 is submitted once seed 0 logs a step past 300. Success: knowledge above 68.5 in append mode outside the paired CI on both seeds, not below 64.4 in replace mode, with runs 28 and 29 as the paired base; scored on the 5090 | `MMRQR_NO_EVAL=1 sbatch -t 7:00:00 scripts/grpo/sol_train.sbatch --config configs/grpo_sol_evqa.yaml --run-name 3b_full_evqa_titlesec_b04_s600 --set grpo.beta=0.04 data.target=title_section grpo.max_steps=600` | done Nov 9, 2026 (job 818635 after two failed resumes, 810104 and 816914, see the run section; scored on the 5090): knowledge 63.2 replace / 68.1 append, inside the CI of run 28 and of the untrained bar; design 34.0 / 30.5. Not a win; see "Runs 30 and 31" |
| 31 | `3b_full_evqa_titlesec_b04_s600_seed1` | Hector (Sol, branch `training-data-merge`) | run 29 continued the same way (run 30 with seed 1); submitted after run 30 resumes cleanly. Success: knowledge above 68.5 in append mode outside the paired CI on both seeds, not below 64.4 in replace mode, with runs 28 and 29 as the paired base; scored on the 5090 | `MMRQR_NO_EVAL=1 sbatch -t 7:00:00 scripts/grpo/sol_train.sbatch --config configs/grpo_sol_evqa.yaml --run-name 3b_full_evqa_titlesec_b04_s600_seed1 --set grpo.beta=0.04 data.target=title_section grpo.seed=1 grpo.max_steps=600` | done Nov 9, 2026 (job 818636; scored on the 5090): knowledge 62.6 replace / 67.5 append, -2.6 on run 29 in replace mode outside the CI; design 34.9 / 36.0. Not a win; see "Runs 30 and 31" |
| 32 | `3b_full_evqa_floor_b04` | Hector (Sol, branch `training-data-merge`) | run 28 with a floor on rollout length in the reward (`reward.length_floor_tokens=60 reward.length_floor_penalty=0.03`, [evqa_tuning.md](evqa_tuning.md) step 8): up to 0.03 is subtracted from a rollout under 60 tokens, linearly to zero tokens. Runs 28 and 29's rewrites of 60 tokens or more beat the untrained 3B in replace mode and the shorter ones lose 5 to 13 points while the reward's correlation with length was zero; passed its offline check first ("Reward check (Nov 9, 2026)" above: per-query agreement with MRMR up on 10 of 11 E-VQA policies in replace mode, across-policy ordering +0.16 → +0.92). KL 0.04, append-scored reward and the title_section target stay; 300 steps; a smoke first (new reward term). Success: knowledge above 68.5 in append mode outside the paired CI on both seeds, not below 64.4 in replace mode, with runs 28 and 29 as the paired base; scored on the 5090 | `MMRQR_NO_EVAL=1 sbatch -t 7:00:00 scripts/grpo/sol_train.sbatch --config configs/grpo_sol_evqa.yaml --run-name 3b_full_evqa_floor_b04 --set grpo.beta=0.04 data.target=title_section reward.length_floor_tokens=60 reward.length_floor_penalty=0.03` | done Nov 9, 2026 (job 820799, 3 h 30 min, class account; scored on the 5090): knowledge 61.9 replace / 66.6 append, under the untrained bar outside the CI in both modes (-2.5 / -1.8) and -1.7 on runs 28 and 29 in append mode; design 16.4 / 25.4, the parents' design gain gone. Not a win; see "Runs 32 and 33" |
| 33 | `3b_full_evqa_floor_b04_seed1` | Hector (Sol, branch `training-data-merge`) | run 32 with seed 1. Success: knowledge above 68.5 in append mode outside the paired CI on both seeds, not below 64.4 in replace mode, with runs 28 and 29 as the paired base; scored on the 5090 | `MMRQR_NO_EVAL=1 sbatch -t 7:00:00 scripts/grpo/sol_train.sbatch --config configs/grpo_sol_evqa.yaml --run-name 3b_full_evqa_floor_b04_seed1 --set grpo.beta=0.04 data.target=title_section reward.length_floor_tokens=60 reward.length_floor_penalty=0.03 grpo.seed=1` | done Nov 9, 2026 (job 820801, 3 h 30 min, class account; scored on the 5090): knowledge 64.5 replace / 67.2 append, on the untrained floor in replace mode (+0.2), -1.2 on runs 28 and 29 in append mode; design 17.8 / 20.4. Not a win; see "Runs 32 and 33" |
| 34 | `3b_full_mix_titlesec_b04` | Hector (Sol, branch `mixed-data`) | StackExchange and E-VQA mixed in one training pool, runs 28 and 29's recipe (append-scored reward, KL 0.04, constant LR 1e-6, 300 steps, no length shaping, masked truncations; `configs/grpo_sol_mix.yaml`). Hector asked for this pair on Nov 11, 2026 and waived the offline reward check for it (the reward is unchanged, only the data is new). Each set keeps the target its best run used: StackExchange its accepted answer (`section`, run 6), E-VQA the Wikipedia title above the gold section (`title_section`, runs 28 and 29). Half the pool each (`data.sources`, share 0.5 / 0.5): the two sets concatenated are 91% StackExchange (70,548 against 7,000). The pool is all 7,000 E-VQA questions plus a fixed sample of 7,000 StackExchange questions (`data.sample_seed` 0); the trainer shuffles it with the run's seed, so the 600 questions a 300-step run draws are half and half in expectation, not exactly, and `reward/<source>_frac` logs what each run drew. Dev: the first 128 dev questions of each set. One difference from the plan: each run embeds its own reward targets (14,256 texts under the 0.6B, minutes) into `runs/grpo/<run>/targets_<source>.npz` instead of copying run 6's and run 28's caches, since run 6's cache predates the embedder tag. New code (the two-source loader, one targets cache per source, per-source reward metrics), so a smoke first. Success: knowledge above 68.5 in append mode (the untrained 3B) outside the paired CI on both seeds and not below 64.4 in replace mode; against the StackExchange-only pair (runs 6 and 11, 5090 copies: 68.0 / 66.0 replace, 68.7 / 68.2 append) a gain outside the paired CI on both seeds; noise floor 1 point. Sol trains, the 5090 scores | `MMRQR_NO_EVAL=1 sbatch -t 7:00:00 scripts/grpo/sol_train.sbatch --config configs/grpo_sol_mix.yaml` | done: smoke 1070504 passed Nov 11, 2026 (19.5 min); Sol job 1070635 ran Nov 13 (4 h 48 min, no restarts, class account) from the Sol checkout `/scratch/hehernan/CSE576-project-mixed` at 31a8382; scored on the 5090 Nov 14. Knowledge 63.4 replace, 68.0 append: not a win ("Runs 34 and 35") |
| 35 | `3b_full_mix_titlesec_b04_seed1` | Hector (Sol, branch `mixed-data`) | run 34 with seed 1 (the same pool, another draw from it). Success as row 34 | `MMRQR_NO_EVAL=1 sbatch -t 7:00:00 scripts/grpo/sol_train.sbatch --config configs/grpo_sol_mix.yaml --run-name 3b_full_mix_titlesec_b04_seed1 --set grpo.seed=1` | done: Sol job 1070636 ran Nov 13 (4 h 41 min, no restarts, class account), same checkout; scored on the 5090 Nov 14. Knowledge 64.6 replace, 67.5 append: not a win ("Runs 34 and 35") |
| 36 | `7b_full_mix_titlesec_b04_seed1` | Hector (Sol, branch `7b-hector`; taken over from Siddharth Nov 21, 2026) | row 14 with seed 1 (two seeds per condition), submitted with row 14 and trained beside it: two 4 h two-card jobs are the class QOS's 960 GPU-minutes | from the same clone: `scripts/grpo/sol_7b.sh --steps-per-job 100 --no-smoke --seed 1` | done Nov 23, 2026: jobs 2165624, 2174050, 2264420 (2 h 31 min, 2 h 11 min, 2 h 16 min), no restarts, accounts as row 14; scored on the 5090 Nov 23. Knowledge 70.4 replace, 71.1 append, inside the CI of the untrained 7B (69.6 / 70.9): not a win ("Runs 14 and 36"). Claimed Nov 18, 2026; submitted Nov 21, 2026 |
| 37 | `7b_full_lr3e-6_s600` | Hector (Sol, branch `7b-hector`) | the 7B, every weight, with the four changes Hector asked for together on Nov 24, 2026 after runs 14 and 36 left it where it started (KL 0.003, dev reward flat, 38% to 50% of the rollouts cut at the cap and masked): (1) learning rate 3e-6, three times runs 14 and 36's (not 5e-6: run 8's 3B left the reference at that rate); (2) rollouts cut at the token cap keep their gradient (`grpo.mask_truncated_completions: false`); (3) run 6's data and reward, the only recipe that put a trained 3B above its untrained level in replace mode (64.4 to 67.7 and 67.5): StackExchange alone, rewrite-scored reward under the 0.6B, KL weight 0.008, no length shaping; (4) 600 steps, every 100th checkpoint kept so step 300 can be scored beside step 600. `configs/grpo_sol_7b_full_se.yaml`; the reward targets are run 6's (`runs/grpo/targets_stackexchange_0.6B.npz`). One run with four changes cannot say which one did what: a pair that wins is taken apart after. Success: knowledge above the untrained 7B (69.6 replace, 70.9 append under the 8B) outside the paired CI on both seeds, no subset below it outside the CI; scored on the 5090 | `scripts/grpo/sol_7b.sh --config configs/grpo_sol_7b_full_se.yaml --steps-per-job 100` (a 3-step test first, then six jobs of 100 steps, two A100s, `MMRQR_NO_EVAL=1`) | done: knowledge 70.3 replace / 70.9 append against the untrained 7B's 69.6 / 70.9, inside the CI; not a win ("Runs 37 and 38"). Trained Nov 25 to 27, 2026, scored on the 5090 Nov 27. Claimed Nov 24, 2026 |
| 38 | `7b_full_lr3e-6_s600_seed1` | Hector (Sol, branch `7b-hector`) | row 37 with seed 1 (two seeds per condition), submitted with it and trained beside it. Success as row 37 | from the same clone: `scripts/grpo/sol_7b.sh --config configs/grpo_sol_7b_full_se.yaml --steps-per-job 100 --seed 1` | done: knowledge 68.9 replace / 70.2 append, inside the CI of the untrained 7B; traffic below it outside the CI in both modes; not a win ("Runs 37 and 38"). Trained Nov 25 to 27, 2026, scored on the 5090 Nov 27. Claimed Nov 24, 2026 |
| 39 | `7b_full_se_cap1024` | Siddharth (Sol, branch `7b-siddharth`) | experiment A of five (Nov 29, 2026, `configs/grpo_sol_7b_full_se_cap1024.yaml`): rows 37 and 38's recipe (the 7B, every weight, StackExchange, lr 3e-6, capped rollouts unmasked) for 300 steps with one change: the token cap of a rollout raised from 500 to 1,024, the cap the MRMR scoring uses (`grpo.max_completion_length=1024`; batch 1 with 32 accumulation steps so the longer sequence fits the two cards, still 2 questions × 16 rollouts per step). In rows 37 and 38, 64% to 82% of the rollouts were cut at 500 tokens: the reward read rewrites that stop mid-sentence and the 7B has never been trained on complete ones; run 6's 3B wrote about 200 tokens and was never cut. Memory and seconds per step are read from the 3-step test; jobs of 50 steps. Success: knowledge above the untrained 7B (69.6 replace / 70.9 append) outside the paired CI on both seeds, no subset below it outside the CI; scored on the 5090 | from your own branch off `7b-hector`: `scripts/grpo/sol_7b.sh --exp A --name "<your name>"` (both seeds) | done: knowledge 70.2 replace / 70.5 append against the untrained 7B's 69.6 / 70.9, inside the CI; design under the 8B +3.6 replace (inside the CI) / +6.9 append (outside it); not a win ("Runs 39 and 40"). Trained Dec 3 to 6, 2026 (jobs 3094462, 3098897, 3123831, 3133292, 3140203, 3167536), scored on the 5090 Dec 7 |
| 40 | `7b_full_se_cap1024_seed1` | Siddharth (Sol, branch `7b-siddharth`) | row 39 with seed 1 (two seeds per condition), submitted by the same command. Success as row 39 | from your own branch off `7b-hector`: `scripts/grpo/sol_7b.sh --exp A --name "<your name>"` (both seeds) | done: knowledge 68.8 replace / 70.1 append, inside the CI of the untrained 7B; design +8.5 replace / +8.3 append under the 8B, outside the CI; not a win ("Runs 39 and 40"). Trained Dec 3 to 7, 2026 (jobs 3094466, 3102501, 3127739, 3137123, 3162543, 3212528), scored on the 5090 Dec 7 |
| 41 | `7b_full_se_len300` | Hector (Sol, branch `7b-hector`) | experiment B of five (Nov 29, 2026, `configs/grpo_sol_7b_full_se_len300.yaml`): rows 37 and 38's recipe (the 7B, every weight, StackExchange, lr 3e-6, capped rollouts unmasked) for 300 steps with one change: a length penalty of up to 0.05 on the tokens a rollout writes past 300 (`reward.length_penalty=0.05 reward.length_free_tokens=300`, run 7's penalty from 300 tokens instead of 128): the same problem as experiment A from the other side, the policy is paid to finish inside the 500-token cap. Success: knowledge above the untrained 7B (69.6 replace / 70.9 append) outside the paired CI on both seeds, no subset below it outside the CI; scored on the 5090 | from your own branch off `7b-hector`: `scripts/grpo/sol_7b.sh --exp B --name "<your name>"` (both seeds) | done: knowledge 68.4 replace / 69.4 append against the untrained 7B's 69.6 / 70.9, below it outside the CI in append mode; not a win ("Runs 41 and 42"). Trained Nov 29 to Dec 2, 2026 (jobs 2703618, 2709239, 2887108), scored on the 5090 Dec 3. Claimed Nov 29, 2026 |
| 42 | `7b_full_se_len300_seed1` | Hector (Sol, branch `7b-hector`) | row 41 with seed 1 (two seeds per condition), submitted by the same command. Success as row 41 | from your own branch off `7b-hector`: `scripts/grpo/sol_7b.sh --exp B --name "<your name>"` (both seeds) | done: knowledge 70.4 replace / 70.8 append, inside the CI of the untrained 7B; not a win ("Runs 41 and 42"). Trained Nov 30 to Dec 3, 2026 (jobs 2703619, 2758314, 2887153), scored on the 5090 Dec 3. Claimed Nov 29, 2026 |
| 43 | `7b_full_se_append` | open (experiment C) | experiment C of five (Nov 29, 2026, `configs/grpo_sol_7b_full_se_append.yaml`): rows 37 and 38's recipe (the 7B, every weight, StackExchange, lr 3e-6, capped rollouts unmasked) for 300 steps with one change: the append-scored reward (`reward.score=append`): the reward measures the question with the rewrite appended, the mode the bar is measured in; never trained on StackExchange (row 10 is open). On E-VQA at this KL weight the 3B collapsed to one-sentence answers (runs 22 and 23): watch the rollout length. Success: knowledge above the untrained 7B (69.6 replace / 70.9 append) outside the paired CI on both seeds, no subset below it outside the CI; scored on the 5090 | from your own branch off `7b-hector`: `scripts/grpo/sol_7b.sh --exp C --name "<your name>"` (both seeds) | dropped Dec 6, 2026 (Hector): six 7B runs of 300 steps cannot finish before the Dec 9 report under the class QOS (two running jobs per user), and experiment B (rows 41, 42) already left the trained 7B at the untrained 7B's level |
| 44 | `7b_full_se_append_seed1` | open (experiment C) | row 43 with seed 1 (two seeds per condition), submitted by the same command. Success as row 43 | from your own branch off `7b-hector`: `scripts/grpo/sol_7b.sh --exp C --name "<your name>"` (both seeds) | dropped Dec 6, 2026 (Hector): six 7B runs of 300 steps cannot finish before the Dec 9 report under the class QOS (two running jobs per user), and experiment B (rows 41, 42) already left the trained 7B at the untrained 7B's level |
| 45 | `7b_full_se_b04` | open (experiment D) | experiment D of five (Nov 29, 2026, `configs/grpo_sol_7b_full_se_b04.yaml`): rows 37 and 38's recipe (the 7B, every weight, StackExchange, lr 3e-6, capped rollouts unmasked) for 300 steps with one change: the KL weight raised from 0.008 to 0.04 (`grpo.beta=0.04`): in rows 37 and 38 the KL rose to 0.1 with single steps above 1, the train reward fell (-0.048 to -0.057) and seed 1 lost 5 to 6 on traffic; 0.04 stopped the drift of the 3B on E-VQA (runs 24 and 25). Success: knowledge above the untrained 7B (69.6 replace / 70.9 append) outside the paired CI on both seeds, no subset below it outside the CI; scored on the 5090 | from your own branch off `7b-hector`: `scripts/grpo/sol_7b.sh --exp D --name "<your name>"` (both seeds) | dropped Dec 6, 2026 (Hector): six 7B runs of 300 steps cannot finish before the Dec 9 report under the class QOS (two running jobs per user), and experiment B (rows 41, 42) already left the trained 7B at the untrained 7B's level |
| 46 | `7b_full_se_b04_seed1` | open (experiment D) | row 45 with seed 1 (two seeds per condition), submitted by the same command. Success as row 45 | from your own branch off `7b-hector`: `scripts/grpo/sol_7b.sh --exp D --name "<your name>"` (both seeds) | dropped Dec 6, 2026 (Hector): six 7B runs of 300 steps cannot finish before the Dec 9 report under the class QOS (two running jobs per user), and experiment B (rows 41, 42) already left the trained 7B at the untrained 7B's level |
| 47 | `7b_full_se_append_b04` | open (experiment E) | experiment E of five (Nov 29, 2026, `configs/grpo_sol_7b_full_se_append_b04.yaml`): rows 37 and 38's recipe (the 7B, every weight, StackExchange, lr 3e-6, capped rollouts unmasked) for 300 steps with one change: the append-scored reward with the KL weight at 0.04 (`reward.score=append grpo.beta=0.04`): runs 14 and 36's reward and KL at the learning rate that moves the 7B; experiment C with the guard against the collapse, and with C, D and rows 37 and 38 the 2 × 2 of reward and KL weight. Success: knowledge above the untrained 7B (69.6 replace / 70.9 append) outside the paired CI on both seeds, no subset below it outside the CI; scored on the 5090 | from your own branch off `7b-hector`: `scripts/grpo/sol_7b.sh --exp E --name "<your name>"` (both seeds) | dropped Dec 6, 2026 (Hector): six 7B runs of 300 steps cannot finish before the Dec 9 report under the class QOS (two running jobs per user), and experiment B (rows 41, 42) already left the trained 7B at the untrained 7B's level |
| 48 | `7b_full_se_append_b04_seed1` | open (experiment E) | row 47 with seed 1 (two seeds per condition), submitted by the same command. Success as row 47 | from your own branch off `7b-hector`: `scripts/grpo/sol_7b.sh --exp E --name "<your name>"` (both seeds) | dropped Dec 6, 2026 (Hector): six 7B runs of 300 steps cannot finish before the Dec 9 report under the class QOS (two running jobs per user), and experiment B (rows 41, 42) already left the trained 7B at the untrained 7B's level |

## Runs 39 and 40 (Dec 3 to 7, 2026, Sol, Siddharth, branch `7b-siddharth`): experiment A, runs 37 and 38's recipe for 300 steps with the rollout cap raised from 500 to 1,024 tokens, two seeds; the rollouts now finish (6% to 14% cut at the cap against 64% to 82%) and knowledge stayed on the untrained 7B; design rose under the 8B on both seeds, not under the 4B; the theorem gain of the 500-token runs is gone

Queue rows 39 and 40: `configs/grpo_sol_7b_full_se_cap1024.yaml`, experiment A of the five in [sol.md](sol.md) "Five 7B
experiments". Runs 37 and 38's recipe (Qwen2.5-VL-7B, every weight in fp32 over two A100s, StackExchange alone,
rewrite-scored reward under the 0.6B, KL weight 0.008, learning rate 3e-6, capped rollouts unmasked, 16 rollouts, 2
questions a step) for 300 steps with one change: `grpo.max_completion_length=1024`, the cap the MRMR scoring uses, at
batch 1 × accumulation 32 so the longer sequences fit the two cards. Trained by Siddharth on his class allowance: six
jobs of 50 steps per seed (5 h limit each), no out-of-memory error (highest peaks 73.5 GiB allocated and 78.3 reserved
of 79.3), median 80 to 85 s a step against rows 37 and 38's 94 s. The job list and the waits are in [sol.md](sol.md)
"Rows 39 and 40". `MMRQR_NO_EVAL=1`. Seed 0 merged Dec 6 at 16:44, seed 1 Dec 7 at 08:02. The merged policies (33 GB
each) were streamed Sol to the Mac to the desktop on Dec 7 with nothing stored on the Mac (sha256 equal on Sol and the
desktop) and scored on the 5090 in both modes (08:44 to 09:01 and 19:40 to 19:55 MST; GPU at most 73°C). Siddharth's
merged weights were written mode 600; Hector's read access needed `chmod -R g+rX runs/grpo/7b_full_se_cap1024*/merged`
on Siddharth's side. The reports (`results/grpo/<run>/report.md`) were rendered on the 5090 with `--data-dir
data/stackexchange`.

### Question

Runs 37 and 38 moved the 7B, and 64% to 82% of their rollouts were cut at the 500-token cap: the reward read rewrites
that stop mid-sentence. If the policy trains on complete rollouts under the scoring cap, does the trained 7B pass the
untrained 7B (69.6 replace / 70.9 append on knowledge under the 8B)? Success as the Queue row set it: knowledge above the
untrained 7B outside the paired CI on both seeds, no subset below it outside the CI.

### Training (checkpoint-300 `trainer_state.json`)

| | run 39 (seed 0) | run 40 (seed 1) |
|---|---|---|
| train reward (no penalty in this recipe), steps 1–50 → 101–150 → 251–300 | -0.048 → -0.039 → -0.049 | -0.048 → -0.052 → -0.043 |
| KL, median of the same blocks | 0.004 → 0.022 → 0.037 | 0.009 → 0.030 → 0.048 |
| steps with KL above 0.1, per block of 100 steps | 7, 6, 4 | 1, 7, 3 |
| steps with KL above 1 (largest) | 9 (7.7 × 10^14 at step 114) | 7 (1.4 × 10^24 at step 186) |
| gradient norm, median of steps 1–50 → 101–150 → 251–300 | 0.08 → 0.25 → 0.19 | 0.23 → 0.29 → 0.25 |
| mean rollout length (tokens), same blocks | 670 → 661 → 709 | 634 → 733 → 707 |
| rollouts cut at the token cap (1,024), same blocks | 7% → 10% → 13% | 6% → 14% → 13% |
| seconds a step, median of the same blocks | 80 → 79 → 84 | 81 → 80 → 85 |
| dev reward at steps 50, 100, …, 300 | -0.054, -0.051, -0.043, -0.042, -0.045, -0.040 | -0.050, -0.042, -0.036, -0.033, -0.041, -0.046 |
| dev rewrite length (tokens) and share cut at the cap, same steps | 668 5%, 625 4%, 598 3%, 735 12%, 570 1%, 759 14% | 648 4%, 575 3%, 759 17%, 792 23%, 719 10%, 629 4% |
| dev KL, same steps | 0.023, 34.0, 0.030, 712, 0.096, 1.15 | 12,379,938, 0.031, 0.038, 9.37, inf, 0.059 |

The cap did what it was raised for: the StackExchange rollouts average 634 to 733 tokens and 6% to 14% of them reach
the cap, against 444 to 470 tokens with 64% to 82% cut in runs 37 and 38. The reward did not follow: the train reward
ends where it starts on both seeds, and the dev reward ends at -0.040 and -0.046 against runs 37 and 38's -0.039 and
-0.050 at step 300 (rows 37 and 38 scored cut rewrites, so the two are not the same rollouts). The KL spikes on
single steps as in runs 37, 38, 41 and 42, here to overflow (one dev eval of seed 1 is `inf`), with the step after each
back at the level before it; no stop condition of [sol.md](sol.md) was met (never 20 steps in a row above 1).

### Result (MRMR nDCG@10 × 100, 8B retriever, all rows scored on the 5090)

Replace mode (the paper's setting):

| run | knowledge | theorem | negation | design | traffic | BM25 knowledge | 4B knowledge |
|---|---|---|---|---|---|---|---|
| 39 7B cap 1,024, seed 0 | 70.2 | 51.0 | 8.3 | 58.8 | 54.8 | 61.4 | 69.3 |
| 40 7B cap 1,024, seed 1 | 68.8 | 51.7 | 8.8 | 63.7 | 51.3 | 61.6 | 67.9 |
| untrained 7B | 69.6 | 51.4 | 9.4 | 55.2 | 54.4 | 61.4 | 69.2 |
| 37 7B four changes, seed 0 | 70.3 | 52.4 | 10.1 | 55.7 | 54.2 | 60.8 | 68.5 |
| 38 7B four changes, seed 1 | 68.9 | 51.6 | 8.4 | 49.4 | 48.5 | 60.9 | 68.0 |
| 41 7B length penalty, seed 0 | 68.4 | 51.5 | 8.5 | 48.2 | 51.9 | 59.4 | 67.7 |
| 42 7B length penalty, seed 1 | 70.4 | 51.4 | 8.0 | 53.4 | 53.1 | 60.0 | 69.2 |
| untrained 3B | 64.4 | 49.8 | 5.3 | 15.2 | 50.1 | 52.6 | 64.1 |

Append mode (original query + rewrite):

| run | knowledge | theorem | negation | design | traffic | BM25 knowledge |
|---|---|---|---|---|---|---|
| 39 7B cap 1,024, seed 0 | 70.5 | 48.5 | 9.0 | **52.2** | 56.0 | 60.4 |
| 40 7B cap 1,024, seed 1 | 70.1 | 49.4 | 9.3 | **53.6** | 54.0 | 59.9 |
| untrained 7B | 70.9 | 49.0 | 10.7 | 45.3 | 56.2 | 60.8 |
| 37 7B four changes, seed 0 | 70.9 | 50.7 | 10.8 | 49.6 | 57.2 | 60.7 |
| 38 7B four changes, seed 1 | 70.2 | 50.8 | 10.5 | 43.0 | 51.3 | 60.0 |
| 41 7B length penalty, seed 0 | 69.4 | 50.6 | 9.5 | 43.2 | 53.1 | 58.5 |
| 42 7B length penalty, seed 1 | 70.8 | 51.4 | 10.6 | 46.7 | 53.9 | 58.4 |
| untrained 3B | 68.5 | 48.2 | 11.1 | 13.3 | 53.8 | 54.2 |

Paired differences (per-query bootstrap, 4,000 resamples, 95% CI, `scripts/eval/compare_runs.py`; the JSONs are
`results/grpo/7b_full_se_cap1024/compare_vs_{untrained7b,untrained3b,37_38,41_42}_{replace,append}.json` and
`compare_vs_untrained7b_replace_4b.json`, in git). Against the untrained 7B:

| subset, mode | 39 − untrained 7B | 40 − untrained 7B | seed noise 40 − 39 |
|---|---|---|---|
| knowledge, replace | +0.6 [-1.1, +2.3] | -0.8 [-2.5, +0.9] | -1.4 [-3.1, +0.4] |
| knowledge, append | -0.4 [-1.8, +1.1] | -0.8 [-2.2, +0.7] | -0.4 [-1.9, +1.0] |
| knowledge, replace, 4B | +0.1 [-1.6, +1.7] | -1.2 [-3.0, +0.6] | -1.3 [-3.0, +0.4] |
| theorem, replace | -0.4 [-1.8, +0.9] | +0.2 [-1.2, +1.8] | +0.7 [-0.8, +2.1] |
| theorem, append | -0.6 [-1.6, +0.5] | +0.4 [-0.8, +1.5] | +1.0 [-0.3, +2.2] |
| negation, replace | -1.2 [-3.4, +0.9] | -0.6 [-3.0, +1.7] | +0.6 [-1.5, +2.6] |
| negation, append | -1.6 [-3.5, +0.2] | -1.4 [-3.0, +0.1] | +0.3 [-1.4, +2.0] |
| design, replace | +3.6 [-3.1, +10.3] | **+8.5** [+1.8, +15.0] | +4.9 [-1.2, +10.6] |
| design, append | **+6.9** [+0.6, +13.4] | **+8.3** [+1.7, +15.4] | +1.4 [-4.6, +7.5] |
| design, replace, 4B | +1.0 [-5.8, +7.3] | +2.2 [-3.3, +7.7] | +1.2 [-3.9, +6.8] |
| traffic, replace | +0.4 [-3.8, +4.7] | -3.1 [-8.0, +1.2] | -3.5 [-9.1, +1.8] |
| traffic, append | -0.1 [-4.2, +3.9] | -2.2 [-6.3, +1.5] | -2.0 [-7.3, +3.0] |

Knowledge and theorem against the untrained 3B and the two other pairs on this recipe:

| subset, mode | 39 − untrained 3B | 40 − untrained 3B | 39, 40 − 37, 38 (four pairs) | 39, 40 − 41, 42 (four pairs) |
|---|---|---|---|---|
| knowledge, replace | **+5.8** [+3.6, +8.1] | **+4.5** [+2.2, +6.7] | -1.5 to +1.3, all inside the CI | -1.6 to +1.7; 39 − 41 **+1.7** [+0.1, +3.5] |
| knowledge, append | **+2.1** [+0.4, +3.7] | +1.6 [-0.0, +3.3] | -0.8 to +0.3, all inside the CI | -0.6 to +1.2, all inside the CI |
| theorem, append | +0.3 [-1.1, +1.6] | +1.3 [-0.3, +2.9] | -2.3 to -1.3; three of four **below** outside the CI | -3.0 to -1.2; three of four **below** outside the CI |

Read:
- **Not a win.** Knowledge is on the untrained 7B on both seeds in both modes (-0.8 to +0.6, every CI across zero), and
  on runs 37 and 38 in all eight pairings. The success condition is not met; its second part holds (no subset below the
  untrained 7B outside the CI; negation in append mode is the nearest, -1.6 [-3.5, +0.2] and -1.4 [-3.0, +0.1]).
- **Design rose under the 8B on both seeds** (+6.9 and +8.3 in append mode, outside the CI; +3.6 and +8.5 in replace
  mode, seed 1 outside it), the first 7B pair above the untrained 7B on design outside the CI on both seeds. Under the 4B the same rewrites score +1.0
  and +2.2, inside the CI. Design has 88 queries and a 4-point noise floor; one retriever's gain is not a result.
- **The theorem gain of the 500-token runs is gone.** Runs 37, 38, 41 and 42 rose 1.6 to 2.4 on theorem in append mode;
  runs 39 and 40 are at -0.6 and +0.4, and below runs 37, 38, 41 and 42 outside the CI in six of eight pairings. The
  theorem rewrites are the longest (median 805 / 675 tokens against the untrained 7B's 746; 27% / 21% cut at the scoring
  cap against 22%).
- **The MRMR rewrites did not get much longer.** Median tokens on knowledge 435 (seed 0) and 360 (seed 1) against the
  untrained 7B's 352 (runs 41 and 42: 289 and 227); negation 367 / 267 against 299; design 725 / 622 against 735;
  traffic 422 / 368 against 387. On 61% and 63% of the knowledge queries the nDCG@10 equals the untrained 7B's in
  replace mode (wins / losses 106 / 110 and 92 / 115 of 555).
- **Against the 68.5 bar in append mode:** seed 0 +2.1, outside the CI; seed 1 +1.6, inside it; the untrained 7B is
  +2.4 [+0.7, +4.0] above it without training.

### Next

- Four 7B pairs (runs 14 and 36, 37 and 38, 41 and 42, 39 and 40: eight trained policies) end on the untrained 7B on
  knowledge. Rollouts cut at the cap, shortened by a penalty, or complete under the scoring cap: none of the three moved
  knowledge.
- Experiments C, D and E were dropped on Dec 6, 2026; this is the last 7B pair before the final report.
- Siddharth's checkpoints and merged weights stay in his Sol clone; the copies on the desktop are under
  `runs/grpo/7b_full_se_cap1024*/` (33 GB each) and go with the rest of the desktop data after Dec 15, on Hector's word.

## Runs 41 and 42 (Nov 29 to Dec 3, 2026, Sol, Hector, branch `7b-hector`): experiment B, runs 37 and 38's recipe for 300 steps with a length penalty past 300 tokens, two seeds; the MRMR rewrites got shorter (knowledge median 289 and 227 tokens against 352) and knowledge stayed on the untrained 7B, seed 0 below it in append mode; theorem rose 1.6 and 2.4 in append mode

Queue rows 41 and 42: `configs/grpo_sol_7b_full_se_len300.yaml`, experiment B of the five in [sol.md](sol.md) "Five 7B
experiments". Runs 37 and 38's recipe (Qwen2.5-VL-7B, every weight in fp32 over two A100s, StackExchange alone,
rewrite-scored reward under the 0.6B, KL weight 0.008, learning rate 3e-6, capped rollouts unmasked, 16 rollouts, batch
2 × accumulation 16, 500-token rollout cap) for 300 steps with one change: `reward.length_penalty=0.05
reward.length_free_tokens=300`, up to 0.05 of reward charged on the tokens a rollout writes past 300. Three jobs of 100
steps per seed on the first class account, six jobs without an out-of-memory error (highest peak 78.2 GiB reserved of
79.3 on the first card). Seed 0's first job reached its step-100 save minutes before its 4 h limit; the resume fix that
followed is f2f1927. The job list and the waits (14 h to 36 h a job) are in [sol.md](sol.md) "Rows 41 and 42".
`MMRQR_NO_EVAL=1`. Seed 0 merged Dec 2 at 23:05, seed 1 Dec 3 at 01:58. The merged policies (33 GB each) were streamed
Sol to the Mac to the desktop on Dec 3 with nothing stored on the Mac (sha256 equal on Sol and the desktop) and scored
on the 5090 in both modes (07:56 to 08:10 and 09:40 to 09:54 MST). Checkpoints 100 and 200 of both runs are kept on Sol
(`runs/grpo/<run>/keep/`) and are not scored.

### Question

Runs 37 and 38 moved the 7B, and 64% to 82% of their rollouts were cut at the 500-token cap. If the policy is paid to
finish inside the cap, does the trained 7B pass the untrained 7B (69.6 replace / 70.9 append on knowledge under the 8B)?
Success as the Queue row set it: knowledge above the untrained 7B outside the paired CI on both seeds, no subset below
it outside the CI.

### Training (checkpoint-300 `trainer_state.json`)

| | run 41 (seed 0) | run 42 (seed 1) |
|---|---|---|
| train reward, penalty included, steps 1–50 → 101–150 → 251–300 | -0.086 → -0.079 → -0.090 | -0.085 → -0.090 → -0.071 |
| length penalty charged, same blocks | 0.042 → 0.043 → 0.043 | 0.040 → 0.043 → 0.034 |
| train gain before the penalty, steps 1–50 → 251–300 | -0.045 → -0.047 | -0.045 → -0.037 |
| KL, median of steps 1–50 → 101–150 → 251–300 | 0.007 → 0.036 → 0.049 | 0.017 → 0.043 → 0.083 |
| steps with KL above 0.1, per block of 100 steps | 4, 3, 3 | 1, 11, 22 |
| steps with KL above 1 (largest) | 3 (207 at step 238) | 4 (39.3 at step 270) |
| gradient norm, median of steps 1–50 → 251–300 | 0.23 → 0.33 | 0.33 → 0.35 |
| mean rollout length (tokens), steps 1–50 → 101–150 → 251–300 | 459 → 467 → 466 | 451 → 467 → 426 |
| rollouts cut at the token cap, same blocks | 70% → 72% → 76% | 65% → 73% → 49% |
| dev reward, penalty included, at steps 50, 100, …, 300 | -0.086, -0.093, -0.088, -0.088, -0.087, -0.082 | -0.079, -0.083, -0.080, -0.057, -0.066, -0.070 |
| dev gain before the penalty, same steps | -0.050, -0.050, -0.043, -0.041, -0.042, -0.041 | -0.040, -0.043, -0.038, -0.038, -0.036, -0.040 |
| dev rewrite length (tokens) and share cut at the cap, same steps | 432 54%, 467 76%, 476 82%, 483 88%, 476 82%, 455 69% | 445 57%, 455 61%, 460 69%, 354 21%, 406 38%, 412 41% |
| dev KL, same steps | 0.027, 0.040, 0.046, 0.058, 0.153, 0.150 | 0.032, 0.037, 183,416, 0.099, 0.095, 0.090 |

On the StackExchange rollouts the penalty did not shorten seed 0: 466 tokens with 76% cut at the cap in the last 50
steps, inside runs 37 and 38's range (444 to 470 tokens, 64% to 82% cut). Seed 1 shortened between steps 150 and 200
(344 tokens with 23% cut in steps 176 to 200; 354 tokens with 21% cut on the dev set at step 200) and drifted back to
386 to 429 tokens (412 with 41% cut on the dev set at step 300). The penalty took 0.034 to 0.043 of reward from the mean
rollout in every block of training. The dev gain before the penalty ended at -0.041 and -0.040, against runs 37
and 38's -0.039 and -0.050 at step 300; it rose by 0.009 on seed 0 between steps 50 and 300 and did not move on seed 1.
The KL spikes on single steps as in runs 37 and 38 (seven training steps above 1, one dev eval at 183,416), the step
after each back at the level before it; no stop condition of [sol.md](sol.md) was met.

### Result (MRMR nDCG@10 × 100, 8B retriever, all rows scored on the 5090)

Replace mode (the paper's setting):

| run | knowledge | theorem | negation | design | traffic | BM25 knowledge | 4B knowledge |
|---|---|---|---|---|---|---|---|
| 41 7B length penalty, seed 0 | 68.4 | 51.5 | 8.5 | 48.2 | 51.9 | 59.4 | 67.7 |
| 42 7B length penalty, seed 1 | 70.4 | 51.4 | 8.0 | 53.4 | 53.1 | 60.0 | 69.2 |
| untrained 7B | 69.6 | 51.4 | 9.4 | 55.2 | 54.4 | 61.4 | 69.2 |
| 37 7B four changes, seed 0 | 70.3 | 52.4 | 10.1 | 55.7 | 54.2 | 60.8 | 68.5 |
| 38 7B four changes, seed 1 | 68.9 | 51.6 | 8.4 | 49.4 | 48.5 | 60.9 | 68.0 |
| untrained 3B | 64.4 | 49.8 | 5.3 | 15.2 | 50.1 | 52.6 | 64.1 |

Append mode (original query + rewrite):

| run | knowledge | theorem | negation | design | traffic | BM25 knowledge |
|---|---|---|---|---|---|---|
| 41 7B length penalty, seed 0 | 69.4 | **50.6** | 9.5 | 43.2 | 53.1 | 58.5 |
| 42 7B length penalty, seed 1 | 70.8 | **51.4** | 10.6 | 46.7 | 53.9 | 58.4 |
| untrained 7B | 70.9 | 49.0 | 10.7 | 45.3 | 56.2 | 60.8 |
| 37 7B four changes, seed 0 | 70.9 | 50.7 | 10.8 | 49.6 | 57.2 | 60.7 |
| 38 7B four changes, seed 1 | 70.2 | 50.8 | 10.5 | 43.0 | 51.3 | 60.0 |
| untrained 3B | 68.5 | 48.2 | 11.1 | 13.3 | 53.8 | 54.2 |

Paired differences (per-query bootstrap, 4,000 resamples, 95% CI, `scripts/eval/compare_runs.py`; the JSONs are
`results/grpo/7b_full_se_len300/compare_vs_{untrained7b,untrained3b,37_38}_{replace,append}.json` and
`compare_vs_untrained7b_replace_4b.json`, in git). Against the untrained 7B:

| subset, mode | 41 − untrained 7B | 42 − untrained 7B | seed noise 42 − 41 |
|---|---|---|---|
| knowledge, replace | -1.2 [-2.8, +0.4] | +0.8 [-1.1, +2.7] | **+2.0** [+0.2, +3.7] |
| knowledge, append | **-1.5** [-2.9, -0.2] | -0.1 [-1.6, +1.4] | +1.4 [-0.1, +2.9] |
| knowledge, replace, 4B | -1.5 [-3.0, +0.1] | +0.0 [-1.7, +1.7] | +1.5 [-0.4, +3.4] |
| theorem, replace | +0.0 [-1.5, +1.6] | +0.0 [-1.4, +1.5] | -0.0 [-1.5, +1.5] |
| theorem, append | **+1.6** [+0.4, +2.9] | **+2.4** [+1.1, +3.7] | +0.8 [-0.4, +1.9] |
| negation, replace | -0.9 [-3.6, +1.6] | -1.4 [-3.6, +0.6] | -0.5 [-2.5, +1.3] |
| negation, append | -1.2 [-3.0, +0.6] | -0.1 [-1.9, +1.8] | +1.1 [-0.6, +2.8] |
| design, replace | -7.0 [-14.3, +0.6] | -1.8 [-10.3, +6.4] | +5.2 [-2.0, +12.1] |
| design, append | -2.1 [-8.4, +4.2] | +1.4 [-6.7, +9.6] | +3.5 [-3.0, +10.4] |
| design, replace, 4B | **-14.1** [-21.4, -6.9] | **-11.1** [-19.0, -4.0] | +3.0 [-3.3, +9.2] |
| traffic, replace | -2.5 [-7.1, +1.8] | -1.3 [-7.8, +4.6] | +1.2 [-6.0, +8.4] |
| traffic, append | -3.1 [-7.5, +1.2] | -2.2 [-8.1, +3.6] | +0.8 [-5.9, +7.1] |

Knowledge against the untrained 3B and runs 37 and 38:

| mode | 41 − untrained 3B | 42 − untrained 3B | 41 − 37 | 41 − 38 | 42 − 37 | 42 − 38 |
|---|---|---|---|---|---|---|
| replace | **+4.1** [+1.9, +6.3] | **+6.1** [+3.7, +8.4] | **-1.9** [-3.4, -0.4] | -0.4 [-2.0, +1.3] | +0.1 [-1.8, +1.9] | +1.6 [-0.3, +3.4] |
| append | +0.9 [-0.9, +2.6] | **+2.3** [+0.5, +4.1] | **-1.6** [-2.9, -0.2] | -0.9 [-2.3, +0.6] | -0.2 [-1.7, +1.3] | +0.5 [-1.0, +2.1] |

Read:
- **Not a win.** Seed 1 is on the untrained 7B in both modes (+0.8 replace, -0.1 append, inside the CI). Seed 0 is under
  it: -1.2 in replace mode (inside the CI) and -1.5 in append mode, outside the CI; it is also 1.9 and 1.6 under run 37
  outside the CI. The success condition is not met on either seed, and its second part (no subset below the untrained
  7B outside the CI) fails on seed 0 on knowledge itself. The two seeds differ by 2.0 in replace mode, outside the CI.
- **Theorem in append mode rose on both seeds, outside the CI** (49.0 to 50.6 and 51.4), as in runs 37 and 38 (+1.7 on
  both): four of the four trained 7B policies on this recipe. In replace mode it is +0.0 on both seeds, under the 4B
  +0.8 and +0.4, inside the CI. Against runs 37 and 38 in append mode the four pairs are -0.1 to +0.7, inside the CI:
  the penalty added nothing to it.
- **Design fell under the 4B on both seeds, outside the CI** (-14.1 and -11.1 in replace mode); under the 8B it is -7.0
  [-14.3, +0.6] and -1.8, inside the CI.
- **The MRMR rewrites got shorter, the scores did not follow.** Median tokens on knowledge 289 (seed 0) and 227 (seed 1)
  against the untrained 7B's 352 (runs 37 and 38: 364 and 303); theorem 654 / 462 against 746, with 19% / 6% cut at the
  scoring cap against 22%; negation 202 / 190 against 299; design 580 / 304 against 735; traffic 386 / 229 against 387.
  Seed 1, the shortest, is the seed on the untrained 7B. Seed 0 dropped the prompt's numbered steps in 14% of its
  knowledge rewrites (86% kept, 90% on theorem, 86% on negation; seed 1 and the untrained 7B 99% to 100%). On 58% and
  60% of the knowledge queries the nDCG@10 equals the untrained 7B's in replace mode (wins / losses 104 / 127 and
  120 / 100 of 555).
- **Against the 68.5 bar in append mode:** seed 0 +0.9 [-0.9, +2.6], inside the CI; seed 1 +2.3, outside it; the
  untrained 7B is +2.4 [+0.7, +4.0] above it without training.

### Next

- The kept checkpoints (100 and 200 of both runs, on Sol) are not scored; scoring them is Hector's call (a 33 GB pull
  and 15 min on the 5090 each).
- Three 7B pairs (runs 14 and 36, 37 and 38, 41 and 42) end on the untrained 7B on knowledge. The one difference that
  repeats is theorem in append mode: +1.6 to +2.4 on all four policies trained on runs 37 and 38's recipe.
- Hector, Dec 2, 2026: this is the last training run before the final report.

## Runs 37 and 38 (Nov 24 to 27, 2026, Sol, Hector, branch `7b-hector`): the 7B with four changes in one run (learning rate 3e-6, capped rollouts unmasked, run 6's data and reward, 600 steps), two seeds; the policy moved this time and knowledge stayed on the untrained 7B, theorem rose 1.7 in append mode on both seeds, seed 1 lost 5 to 6 on traffic

Queue rows 37 and 38: `configs/grpo_sol_7b_full_se.yaml`. Runs 14 and 36 left the 7B where it started (KL 0.003, dev
reward flat). Hector asked on Nov 24 for the four changes proposed after them in one run: (1) `grpo.learning_rate` 3e-6,
three times theirs; (2) `grpo.mask_truncated_completions: false`, so the rollouts cut at the 500-token cap keep their
gradient; (3) run 6's data and reward, StackExchange alone, rewrite-scored under the 0.6B, KL weight 0.008, no length
shaping, with run 6's reward targets (`runs/grpo/targets_stackexchange_0.6B.npz`); (4) 600 steps, every 100th checkpoint
kept. Everything else as runs 14 and 36: Qwen2.5-VL-7B, every weight in fp32 over two A100s, Adafactor at a constant
rate, 16 rollouts, batch 2 × accumulation 16. Six jobs of 100 steps per seed, 12 jobs without a restart or an
out-of-memory error (highest peak 78.1 GiB reserved of 79.3 on the first card); the job list, the waits and the use of
the second class account are in [sol.md](sol.md) "Rows 37 and 38". `MMRQR_NO_EVAL=1`. Seed 1 finished Nov 27 at 06:59,
seed 0 at 09:26. The merged policies (33 GB each) went Sol to the Mac to the desktop on Nov 27 (sha256 equal at each
hop) and were scored on the 5090 in both modes (17:50 to 18:05 and 18:40 to 18:54 MST). Checkpoints 100 to 500 of both
runs are kept on Sol (`runs/grpo/<run>/keep/`) and are not scored.

### Question

Runs 14 and 36 did not move the 7B. With a rate, a reward and a length that move it, does the trained 7B pass the
untrained 7B (69.6 replace / 70.9 append on knowledge under the 8B)? Success as the Queue row set it: knowledge above
the untrained 7B outside the paired CI on both seeds, no subset below it outside the CI.

### Training (checkpoint-600 `trainer_state.json`)

| | run 37 (seed 0) | run 38 (seed 1) |
|---|---|---|
| train reward, steps 1–50 → 251–300 → 551–600 | -0.048 → -0.049 → -0.057 | -0.046 → -0.048 → -0.051 |
| KL, median of steps 1–50 → 251–300 → 551–600 | 0.012 → 0.061 → 0.105 | 0.015 → 0.083 → 0.088 |
| steps with KL above 0.1, per block of 100 steps | 4, 3, 2, 12, 43, 62 | 1, 9, 13, 18, 10, 18 |
| steps with KL above 1 (largest) | 6 (4.6e7 at step 501) | 9 (9.1e5 at step 595) |
| gradient norm, median of steps 1–50 → 551–600 | 0.30 → 0.58 | 0.34 → 0.61 |
| mean rollout length (tokens) | 466 → 456 → 444 | 470 → 468 → 470 |
| rollouts cut at the token cap | 73% → 66% → 64% | 81% → 82% → 79% |
| dev reward at steps 50, 100, …, 300 | -0.046, -0.047, -0.045, -0.045, -0.044, -0.039 | -0.046, -0.030, -0.039, -0.052, -0.050, -0.050 |
| dev reward at steps 350, 400, …, 600 | -0.037, **-0.033**, -0.041, -0.036, -0.045, -0.036 | -0.041, -0.046, -0.036, -0.037, -0.045, -0.042 |
| dev rewrite length at step 600 (tokens), cut at the cap | 472, 77% | 455, 68% |
| dev KL at step 500 / 600 | 0.114 / 0.111 | 0.095 / 1.7e32 |

The policy moved: the KL of an ordinary step is 30 times runs 14 and 36's (0.09 to 0.11 against 0.003) and still
rising on seed 0 at step 600. The dev reward (256 StackExchange dev questions, rewrite scale) rose by 0.010 on seed 0
between step 50 and step 600, less than the spread between neighbouring evals in the second half (-0.033 to -0.045), and
by 0.004 on seed 1; the train reward did not rise. Run 6, the same recipe on the 3B at 1e-6, went from -0.056 to -0.044
in 300 steps. The KL estimate spikes on single steps and single dev evals on both seeds (15 training steps above 1, dev
KL 20,110 and 3,107 on seed 0, 96,800 and 1.7e32 on seed 1); the step after each spike is back at the level before it,
as with the one step at 12,302 in run 36. The rollouts stayed at the cap: 64% to 82% cut at 500 tokens from the first
block to the last, so unmasking them did not shorten them.

### Result (MRMR nDCG@10 × 100, 8B retriever, all rows scored on the 5090)

Replace mode (the paper's setting):

| run | knowledge | theorem | negation | design | traffic | BM25 knowledge | 4B knowledge |
|---|---|---|---|---|---|---|---|
| 37 7B four changes, seed 0 | 70.3 | 52.4 | 10.1 | 55.7 | 54.2 | 60.8 | 68.5 |
| 38 7B four changes, seed 1 | 68.9 | 51.6 | 8.4 | 49.4 | 48.5 | 60.9 | 68.0 |
| untrained 7B | 69.6 | 51.4 | 9.4 | 55.2 | 54.4 | 61.4 | 69.2 |
| 14 7B mixed, seed 0 | 68.5 | 51.8 | 8.5 | 56.1 | 52.2 | 61.1 | 68.1 |
| 36 7B mixed, seed 1 | 70.4 | 51.9 | 8.9 | 55.9 | 50.5 | 61.5 | 69.6 |
| untrained 3B | 64.4 | 49.8 | 5.3 | 15.2 | 50.1 | 52.6 | 64.1 |

Append mode (original query + rewrite):

| run | knowledge | theorem | negation | design | traffic | BM25 knowledge |
|---|---|---|---|---|---|---|
| 37 7B four changes, seed 0 | 70.9 | **50.7** | 10.8 | 49.6 | 57.2 | 60.7 |
| 38 7B four changes, seed 1 | 70.2 | **50.8** | 10.5 | 43.0 | 51.3 | 60.0 |
| untrained 7B | 70.9 | 49.0 | 10.7 | 45.3 | 56.2 | 60.8 |
| 14 7B mixed, seed 0 | 70.4 | 49.3 | 9.7 | 42.0 | 53.7 | 59.8 |
| 36 7B mixed, seed 1 | 71.1 | 49.1 | 10.9 | 43.5 | 52.4 | 59.9 |
| untrained 3B | 68.5 | 48.2 | 11.1 | 13.3 | 53.8 | 54.2 |

Paired differences (per-query bootstrap, 4,000 resamples, 95% CI, `scripts/eval/compare_runs.py`; the JSONs are
`results/grpo/7b_full_lr3e-6_s600/compare_vs_{untrained7b,untrained3b,14_36}_{replace,append}.json` and
`compare_vs_untrained7b_replace_4b.json`, in git). Against the untrained 7B:

| subset, mode | 37 − untrained 7B | 38 − untrained 7B | seed noise 38 − 37 |
|---|---|---|---|
| knowledge, replace | +0.7 [-0.9, +2.2] | -0.8 [-2.4, +0.9] | -1.4 [-3.1, +0.2] |
| knowledge, append | +0.0 [-1.4, +1.5] | -0.7 [-2.2, +0.8] | -0.7 [-2.2, +0.7] |
| knowledge, replace, 4B | -0.7 [-2.3, +0.9] | -1.2 [-2.9, +0.5] | -0.5 [-2.1, +1.3] |
| theorem, replace | +1.0 [-0.7, +2.7] | +0.2 [-1.2, +1.8] | -0.7 [-2.3, +0.7] |
| theorem, append | **+1.7** [+0.3, +3.1] | **+1.7** [+0.5, +3.1] | +0.1 [-1.3, +1.5] |
| negation, replace | +0.7 [-1.8, +3.2] | -1.0 [-3.5, +1.4] | -1.7 [-3.8, +0.2] |
| negation, append | +0.1 [-1.6, +1.9] | -0.2 [-1.8, +1.2] | -0.3 [-1.9, +1.1] |
| design, replace | +0.5 [-6.9, +7.8] | -5.8 [-13.7, +2.2] | -6.3 [-14.5, +1.9] |
| design, append | +4.3 [-2.2, +11.2] | -2.4 [-9.8, +5.1] | -6.7 [-13.7, +0.1] |
| traffic, replace | -0.3 [-5.1, +4.2] | **-6.0** [-11.3, -0.9] | **-5.7** [-11.3, -0.2] |
| traffic, append | +1.0 [-3.5, +5.7] | **-4.9** [-9.9, -0.3] | **-5.9** [-11.5, -0.7] |

Knowledge against the untrained 3B and runs 14 and 36:

| mode | 37 − untrained 3B | 38 − untrained 3B | 37 − 14 | 37 − 36 | 38 − 14 | 38 − 36 |
|---|---|---|---|---|---|---|
| replace | **+6.0** [+3.8, +8.1] | **+4.5** [+2.3, +6.7] | **+1.8** [+0.3, +3.3] | -0.1 [-1.8, +1.5] | +0.4 [-1.3, +2.0] | -1.5 [-3.2, +0.1] |
| append | **+2.4** [+0.7, +4.2] | +1.8 [-0.1, +3.5] | +0.5 [-0.9, +1.9] | -0.2 [-1.7, +1.3] | -0.1 [-1.6, +1.3] | -0.9 [-2.4, +0.6] |

Read:
- **Not a win: knowledge is the untrained 7B's.** All six knowledge differences to the untrained 7B are inside the CI,
  the two seeds on opposite sides of zero in replace mode (+0.7, -0.8). The success condition (above the untrained 7B
  outside the CI on both seeds) is not met on either seed in either mode.
- **Theorem in append mode rose 1.7 on both seeds, outside the CI** (49.0 to 50.7 and 50.8), and by 1.4 to 1.6 over runs
  14 and 36 (three of four pairs outside the CI). In replace mode theorem is +1.0 and +0.2, inside the CI; under the 4B
  +0.6 and +1.0, inside the CI. It is the one gain of the pair, 0.7 over the 1-point noise floor.
- **Seed 1 lost traffic outside the CI in both modes** (-6.0 replace, -4.9 append; -6.6 [-12.2, -1.1] under the 4B) and
  5.8 on design in replace mode (inside the CI; -7.4 [-15.0, -0.0] under the 4B). Seed 0 lost neither. The Queue row's
  second condition (no subset below the untrained 7B outside the CI) fails on seed 1.
- **The rewrites changed little.** Median tokens on knowledge 364 (seed 0) and 303 (seed 1) against the untrained 7B's
  352, all with the prompt's numbered steps, none of one sentence; theorem 756 / 712 against 746, negation 274 / 261
  against 299, design 742 / 624 against 735, traffic 368 / 371 against 387. On 61% of the knowledge queries each seed's
  nDCG@10 equals the untrained 7B's in replace mode (wins / losses 105 / 113 and 104 / 115 of 555), against 68% and 63%
  for runs 14 and 36.
- **What the four changes did, as far as one run can say.** Together they moved the policy (KL 0.1 against 0.003) and
  the MRMR score did not follow. The same recipe on the 3B (run 6 and run 11) raised knowledge from 64.4 to 67.7 and
  67.5 in replace mode; on the 7B the same data and reward at three times the rate give +0.7 and -0.8. The run cannot
  say which change did what; no pair won, so there is nothing to take apart.
- **Against the 68.5 bar in append mode:** seed 0 +2.4 outside the CI, seed 1 +1.8 [-0.1, +3.5]; the untrained 7B is
  +2.4 [+0.7, +4.0] above it without training.

### Next

- The kept checkpoints (100 to 500 of both runs, on Sol) are not scored. Seed 0's best dev reward is at step 400
  (-0.033) and seed 1's at step 100 (-0.030); the dev reward has not picked a winner in any run so far. Scoring them is
  Hector's call: each is a 33 GB pull and 15 min on the 5090.
- Two 7B pairs with different data, rewards, rates and lengths end on the untrained 7B. Across runs 6 to 38 the levers
  that moved knowledge were the model's size (untrained 3B to untrained 7B: +5.2 replace, +2.4 append) and, on the 3B
  only, run 6's recipe.

## Runs 14 and 36 (Nov 21 to 23, 2026, Sol, Hector, branch `7b-hector`): every weight of the 7B on runs 34 and 35's recipe, two seeds; the trained 7B scores what the untrained 7B scores on every subset, and the 7B, trained or not, is above the untrained 3B's 68.5 in append mode

Queue rows 14 and 36: `configs/grpo_sol_7b_full_mix.yaml`, runs 34 and 35's recipe and data (StackExchange and E-VQA
half and half, each set against its own reward target, append-scored reward under the 0.6B, KL weight 0.04, Adafactor
at a constant 1e-6, 300 steps, no length shaping) with Qwen2.5-VL-7B as the policy, every weight trained in fp32. The
weights, their gradients and the reference copy do not fit one 80 GB A100, so one process spreads the layers over two
(`policy.max_memory: [15GiB, 24GiB]`); peaks 72.3 to 74.5 GiB on the first card and 67.8 to 68.7 GiB on the second, of
79.3. The class QOS allows a user 960 GPU-minutes running, one two-card job of 8 h or two of 4 h, so for both seeds
to train side by side each run was cut at checkpoints into three jobs of 100 steps (`MMRQR_STEPS_PER_JOB=100`,
`02_train.py --stop-after`): each job stops after its checkpoint and dev eval and submits the next, which resumes from
the checkpoint (729 tensors). Seed 0: jobs 2165623, 2172109, 2264419 (2 h 35 min, 2 h 24 min, 2 h 27 min); seed 1:
2165624, 2174050, 2264420 (2 h 31 min, 2 h 11 min, 2 h 16 min); no restarts, 51 s and 49 s a step. The first two jobs
of each seed billed `class_cse57669240fall2026`; the last waited more than a day there (fair-share 0.17) and ran on
`class_cse59827694spring2026` with the professor's OK ([sol.md](sol.md) "The 7B run"). `MMRQR_NO_EVAL=1`. The merged
policies (33 GB each, fp32) were pulled to the desktop on Nov 22 to 23 (sha256 equal on both sides) and scored there
in both modes on Nov 23 (02:26 to 02:42 and 03:43 to 03:59 MST, 16 min a run); vLLM loads a float32 checkpoint as
float16, so it fits the 5090 with the usual rewrite settings (27.7 GB of the card in use while rewriting). Checkpoints 100, 200 and 300 of both runs are kept on
Sol (`runs/grpo/<run>/keep/`, `checkpoints/`) and are not scored.

The pair's own bar, the untrained 7B, had been scored under the 4B and BM25 only (Oct 1, 2026). Its Oct 1 rewrites
were scored under the 8B in both modes on Nov 23 (`results/rewrites/Qwen2.5-VL-7B-Instruct/eval-{replace,append}/`):
knowledge 69.6 replace / 70.9 append, design 55.2 / 45.3. The 69.2 / 70.0 and 58.8 / 47.4 that Queue row 14 gives as
its 8B bars are its 4B scores.

### Question

Runs 34 and 35 left the 3B on the untrained 3B. Does the larger policy on the same recipe and data pass its own
untrained level?

### Training (checkpoint-300 `trainer_state.json`)

The draw was the one runs 34 and 35 had (the same seeds and pool): StackExchange 50.3% (seed 0) and 53.7% (seed 1) of
the 600 questions.

| | run 14 (seed 0) | run 36 (seed 1) |
|---|---|---|
| train reward, steps 1–50 → 251–300 | -0.020 → -0.005 | -0.021 → -0.021 |
| KL, median of steps 1–50 → 251–300 | 0.001 → 0.003 | 0.001 → 0.004 |
| mean rollout length (tokens) | 364 → 412 | 403 → 378 |
| StackExchange rollouts (tokens) | 453 → 480 | 474 → 466 |
| E-VQA rollouts (tokens) | 305 → 323 | 300 → 304 |
| rollouts cut at the token cap | 28% → 50% | 49% → 38% |
| dev reward, step 50 → 300 | -0.015 → **-0.015** | -0.016 → **-0.014** |
| dev reward, E-VQA half | -0.008 → -0.005 | -0.008 → -0.007 |
| dev reward, StackExchange half | -0.024 → -0.027 | -0.025 → -0.023 |
| dev rewrite length at step 300, E-VQA / StackExchange (tokens) | 279 / 462 | 302 / 463 |
| dev KL at step 300 | 0.004 | 0.004 |

Nothing moved. The dev reward at the six evals stays between -0.017 and -0.012 on seed 0 and between -0.016 and -0.010
on seed 1, with no trend; the dev rewrites keep their length. KL is a tenth of what runs 34 and 35 reached (0.029 /
0.064 over the last 50 steps, dev 0.020 / 0.025). One step of seed 1 logged a KL of 12,302 (step 282, gradient norm 9.3
against a median of 0.2) and step 194 logged 0.15; the step after each is back at 0.004 or under and the dev KL at
step 300 is 0.004, so the run did not leave the reference.

### Result (MRMR nDCG@10 × 100, 8B retriever, all rows scored on the 5090)

Replace mode (the paper's setting):

| run | knowledge | theorem | negation | design | traffic | BM25 knowledge | 4B knowledge |
|---|---|---|---|---|---|---|---|
| 14 7B mixed, seed 0 | 68.5 | 51.8 | 8.5 | 56.1 | 52.2 | 61.1 | 68.1 |
| 36 7B mixed, seed 1 | **70.4** | 51.9 | 8.9 | 55.9 | 50.5 | 61.5 | 69.6 |
| untrained 7B | 69.6 | 51.4 | 9.4 | 55.2 | 54.4 | 61.4 | 69.2 |
| 34 3B mixed, seed 0 | 63.4 | 49.9 | 5.6 | 30.3 | 50.7 | 49.6 | 62.7 |
| 35 3B mixed, seed 1 | 64.6 | 49.6 | 6.6 | 28.2 | 49.8 | 52.0 | 64.3 |
| untrained 3B | 64.4 | 49.8 | 5.3 | 15.2 | 50.1 | 52.6 | 64.1 |

Append mode (original query + rewrite):

| run | knowledge | theorem | negation | design | traffic | BM25 knowledge |
|---|---|---|---|---|---|---|
| 14 7B mixed, seed 0 | 70.4 | 49.3 | 9.7 | 42.0 | 53.7 | 59.8 |
| 36 7B mixed, seed 1 | **71.1** | 49.1 | 10.9 | 43.5 | 52.4 | 59.9 |
| untrained 7B | 70.9 | 49.0 | 10.7 | 45.3 | 56.2 | 60.8 |
| 34 3B mixed, seed 0 | 68.0 | 49.4 | 10.8 | 28.3 | 51.4 | 51.8 |
| 35 3B mixed, seed 1 | 67.5 | 49.0 | 10.8 | 30.0 | 52.5 | 50.6 |
| untrained 3B | 68.5 | 48.2 | 11.1 | 13.3 | 53.8 | 54.2 |

Paired differences (per-query bootstrap, 4,000 resamples, 95% CI, `scripts/eval/compare_runs.py`; the JSONs are
`results/grpo/7b_full_mix_titlesec_b04/compare_vs_{untrained7b,untrained3b,34_35}_{replace,append}.json` and
`compare_vs_untrained7b_replace_4b.json`, in git). Against the untrained 7B:

| subset, mode | 14 − untrained 7B | 36 − untrained 7B | seed noise 36 − 14 |
|---|---|---|---|
| knowledge, replace | -1.1 [-2.5, +0.2] | +0.8 [-0.8, +2.3] | **+1.9** [+0.5, +3.4] |
| knowledge, append | -0.5 [-1.7, +0.7] | +0.2 [-1.2, +1.6] | +0.7 [-0.5, +1.9] |
| knowledge, replace, 4B | -1.0 [-2.4, +0.3] | +0.4 [-1.1, +1.9] | **+1.5** [+0.0, +2.9] |
| theorem, replace | +0.4 [-0.7, +1.5] | +0.5 [-0.9, +1.8] | +0.1 [-1.2, +1.4] |
| theorem, append | +0.3 [-0.7, +1.3] | +0.1 [-1.0, +1.2] | -0.2 [-1.3, +0.8] |
| negation, replace | -0.9 [-3.3, +1.5] | -0.5 [-2.6, +1.4] | +0.4 [-1.3, +2.2] |
| negation, append | -1.0 [-2.7, +0.6] | +0.2 [-1.3, +1.7] | +1.2 [-0.6, +3.1] |
| design, replace | +0.8 [-6.5, +7.9] | +0.7 [-6.3, +7.5] | -0.1 [-5.2, +5.1] |
| design, append | -3.3 [-9.7, +3.0] | -1.8 [-7.3, +3.8] | +1.5 [-4.0, +7.2] |
| traffic, replace | -2.2 [-7.0, +2.2] | -4.0 [-8.8, +0.5] | -1.7 [-5.9, +2.1] |
| traffic, append | -2.5 [-7.4, +2.0] | -3.8 [-9.0, +1.0] | -1.3 [-5.1, +2.2] |

Knowledge against the untrained 3B and runs 34 and 35:

| mode | 14 − untrained 3B | 36 − untrained 3B | untrained 7B − untrained 3B | 14 − 34 | 14 − 35 | 36 − 34 | 36 − 35 |
|---|---|---|---|---|---|---|---|
| replace | **+4.1** [+2.1, +6.2] | **+6.0** [+3.8, +8.3] | +5.2 | **+5.1** [+2.7, +7.5] | **+3.9** [+1.7, +6.1] | **+7.0** [+4.4, +9.6] | **+5.8** [+3.5, +8.1] |
| append | **+1.9** [+0.3, +3.5] | **+2.6** [+0.9, +4.3] | **+2.4** [+0.7, +4.0] | **+2.4** [+0.8, +4.0] | **+2.9** [+1.3, +4.5] | **+3.1** [+1.4, +4.9] | **+3.6** [+1.9, +5.3] |

Read:
- **Against its own untrained level: no change.** All 22 differences to the untrained 7B above are inside the CI.
  Knowledge moves by -1.1 and +0.8 in replace mode and -0.5 and +0.2 in append mode, the two seeds on opposite sides of
  zero; the seed-to-seed difference in replace mode (+1.9, outside its CI) is larger than either seed's distance to
  the untrained model. Traffic is 2 to 4 under the untrained 7B on both seeds in both modes, inside the CI (80
  queries).
- **The rewrites are the untrained 7B's.** Median tokens on knowledge 342 / 358 against 352, 97% / 99% with the
  prompt's numbered steps against 99%, none of one sentence; theorem 722 / 736 against 746, negation 269 / 320 against
  299, design 720 / 736 against 735, traffic 394 / 422 against 387. On 68% (seed 0) and 63% (seed 1) of the knowledge
  queries the trained policy's nDCG@10 equals the untrained 7B's in replace mode (wins / losses 82 / 96 and 109 / 96
  of 555). One difference in how the two were written: the untrained 7B's rewrites are from Oct 1, 2026, in its
  bfloat16; the trained policies ran in float16.
- **Above the 68.5 bar in append mode, by the model's size.** Both seeds are above the untrained 3B outside the CI
  (+1.9, +2.6), the first trained pair that is; the untrained 7B is +2.4 [+0.7, +4.0] above it without training.
  Against runs 34 and 35, the same recipe on the 3B, +3.9 to +7.0 in replace mode and +2.4 to +3.6 in append mode,
  all outside the CI; design +26 to +28 in replace mode and +12 to +15 in append mode.

### Why

- **The policy did not move.** KL 0.002 to 0.004 against 0.03 to 0.06 for runs 34 and 35 on the same recipe, learning
  rate and number of steps; the dev reward flat at all six evals on both seeds. The same step size on 8.3 billion
  weights changed the 7B's rewrites less than it changed the 3B's.
- **Where the 3B moved, it moved toward shorter rewrites, and the 7B's stayed long.** Runs 34 and 35 ended at 90 / 64
  tokens on E-VQA rollouts; the 7B's are 323 / 304 at the end and 305 / 300 at the start, and 38% to 50% of its
  rollouts are cut at the token cap, so a large share of what the reward scores is a truncated rewrite.
- **The reward gave no direction on the dev sets.** The E-VQA half stays at -0.005 to -0.008 and the StackExchange half
  at -0.023 to -0.027: appended to the question, the 7B's rewrite lowers the cosine to the target on both sets at
  every eval, as the 3B's did on StackExchange in runs 34 and 35.

### Next

- Nothing is queued. The 7B result is the untrained 7B: the rows to quote for a 7B rewriter are the untrained ones
  (69.6 replace / 70.9 append on knowledge under the 8B).
- Not scored: checkpoints 100 and 200 of both runs (kept on Sol, 31 GB each). With KL at 0.002 to 0.004 throughout
  they are closer to the untrained 7B than step 300 is.
- If the 7B is trained again, the lever is how far it moves, not the data: a larger learning rate or more steps, or a
  smaller KL weight (0.04 here against run 6's 0.008), each after an offline reward check ([evqa_tuning.md](evqa_tuning.md)).
- The chunked jobs (`MMRQR_STEPS_PER_JOB`, one job per run in `sol_train.sbatch`) are on branch `7b-hector`, not on
  `main`.

## Runs 34 and 35 (Nov 11 to 14, 2026, Sol, Hector, branch `mixed-data`): StackExchange and E-VQA mixed half and half on runs 28 and 29's recipe, two seeds; knowledge lands where runs 28 and 29 did, under the StackExchange-only pair in replace mode, and no run passes the untrained 3B in append mode

Hector asked for this pair on Nov 11, 2026 and waived the offline reward check for it (the reward is unchanged, only
the data is new). Queue rows 34 and 35: `configs/grpo_sol_mix.yaml`, runs 28 and 29's recipe (KL 0.04, append-scored
reward, constant LR 1e-6, 300 steps, no length shaping) on a pool of all 7,000 E-VQA questions plus a fixed sample of
7,000 of the 70,548 StackExchange questions (`data.sources`, share 0.5 / 0.5, `data.sample_seed` 0). Each set keeps
the reward target of its best run: StackExchange the accepted answer (`section`, run 6), E-VQA the Wikipedia title
above the gold section (`title_section`, runs 28 and 29). Dev: the first 128 dev questions of each set. New code (the
two-source loader, one targets cache per source, the per-source reward metrics), so a smoke first: 1070504, 19.5 min,
passed Nov 11. Jobs 1070635 (seed 0, 4 h 48 min) and 1070636 (seed 1, 4 h 41 min) ran Nov 13, `MMRQR_NO_EVAL=1`, no
restarts, both billed `class_cse57669240fall2026`, from the Sol checkout `/scratch/hehernan/CSE576-project-mixed`.
Merged policies pulled to the desktop and scored there in both modes on Nov 14 (14:18 to 14:58 MST), reports rendered
on the 5090 too.

### Question

Run 6's recipe on StackExchange gives the best knowledge score in replace mode and long rewrites; the title-target
recipe on E-VQA gives the only positive dev reward and short rewrites that name the entity. Does one policy trained on
both, half and half, keep the first and gain the second: knowledge above the untrained 3B's 68.5 in append mode, and
above runs 6 and 11?

### Training (checkpoint-300 `trainer_state.json`)

The mix held. Of the 600 questions each run drew, StackExchange was 50.3% (run 34) and 53.7% (run 35)
(`reward/stackexchange_frac`, mean over the 300 steps). Mean cosine of the captioned question to its target over the
pool 0.558.

| | run 34 (seed 0) | run 35 (seed 1) |
|---|---|---|
| train reward, steps 1–50 → 251–300 | -0.018 → -0.006 | -0.018 → -0.008 |
| KL, steps 1–50 → 251–300 | 0.011 → 0.029 | 0.002 → 0.064 |
| mean rollout length (tokens) | 167 → 191 | 250 → 115 |
| StackExchange rollouts (tokens) | 282 → 269 | 327 → 165 |
| E-VQA rollouts (tokens) | 94 → 90 | 129 → 64 |
| rollouts cut at the 500-token cap | 11% → 15% | 23% → 8% |
| dev reward, step 50 → 300 | -0.014 → **-0.003** | -0.014 → **-0.004** |
| dev reward, E-VQA half | -0.011 → +0.007 | -0.011 → +0.000 |
| dev reward, StackExchange half | -0.020 → -0.012 | -0.017 → -0.012 |
| dev rewrite length at step 300, E-VQA / StackExchange (tokens) | 70 / 215 | 77 / 201 |
| dev KL at step 300 | 0.020 | 0.025 |

The E-VQA half reaches the level runs 28 and 29 reached on E-VQA alone (+0.007 / +0.005) on one seed and zero on the
other. The StackExchange half rises by 0.005 to 0.008 and stays negative: appended to the question, the rewrite still
lowers the cosine to the accepted answer at step 300 on both seeds. The two seeds took different routes to the same
dev numbers: run 34's rollouts kept their length, run 35's halved on both sources.

### Result (MRMR nDCG@10 × 100, 8B retriever, all rows scored on the 5090)

Replace mode (the paper's setting):

| run | knowledge | theorem | negation | design | traffic | BM25 knowledge | 4B knowledge |
|---|---|---|---|---|---|---|---|
| 34 mixed, seed 0 | 63.4 | 49.9 | 5.6 | 30.3 | 50.7 | 49.6 | 62.7 |
| 35 mixed, seed 1 | 64.6 | 49.6 | 6.6 | 28.2 | 49.8 | 52.0 | 64.3 |
| 6 StackExchange only, seed 0 (5090 copy) | **68.0** | 49.4 | 7.4 | 35.7 | 51.9 | 58.6 | 68.3 |
| 11 StackExchange only, seed 1 (5090 copy) | 66.0 | 49.1 | 8.1 | 31.4 | 51.9 | 55.8 | 66.3 |
| 28 E-VQA only, title + section target, seed 0 | 63.7 | 47.2 | 8.4 | 26.6 | 50.6 | 49.8 | 62.7 |
| 29 E-VQA only, title + section target, seed 1 | 65.2 | 48.9 | 10.2 | 29.5 | 52.7 | 54.7 | 65.7 |
| untrained 3B | 64.4 | 49.8 | 5.3 | 15.2 | 50.1 | 52.6 | 64.1 |

Append mode (original query + rewrite):

| run | knowledge | theorem | negation | design | traffic | BM25 knowledge |
|---|---|---|---|---|---|---|
| 34 mixed, seed 0 | 68.0 | 49.4 | 10.8 | 28.3 | 51.4 | 51.8 |
| 35 mixed, seed 1 | 67.5 | 49.0 | 10.8 | 30.0 | 52.5 | 50.6 |
| 6 StackExchange only, seed 0 (5090 copy) | **68.7** | 49.3 | 12.1 | 32.1 | 55.3 | 56.5 |
| 11 StackExchange only, seed 1 (5090 copy) | 68.2 | 48.7 | 11.3 | 29.2 | 54.0 | 56.2 |
| 28 E-VQA only, title + section target, seed 0 | 68.4 | 47.1 | 12.0 | 23.4 | 52.0 | 51.5 |
| 29 E-VQA only, title + section target, seed 1 | 68.4 | 47.7 | 11.9 | 29.2 | 55.3 | 53.5 |
| untrained 3B | 68.5 | 48.2 | 11.1 | 13.3 | 53.8 | 54.2 |

Paired differences on knowledge (per-query bootstrap, 4,000 resamples, 95% CI, `scripts/eval/compare_runs.py`; the
JSONs are `results/grpo/3b_full_mix_titlesec_b04/compare_vs_{untrained,6_11,28_29}_{replace,append}.json`, in git):

| mode | 34 − untrained | 35 − untrained | 34 − 6 | 34 − 11 | 35 − 6 | 35 − 11 |
|---|---|---|---|---|---|---|
| replace | -0.9 [-3.1, +1.1] | +0.3 [-2.0, +2.4] | **-4.6** [-6.8, -2.4] | **-2.6** [-4.8, -0.4] | **-3.4** [-5.6, -1.2] | -1.4 [-3.6, +0.8] |
| append | -0.5 [-2.0, +1.0] | -1.0 [-2.4, +0.4] | -0.7 [-2.2, +0.8] | -0.2 [-1.8, +1.3] | -1.2 [-2.6, +0.3] | -0.7 [-2.2, +0.8] |

| mode | 34 − 28 | 34 − 29 | 35 − 28 | 35 − 29 | seed noise 35 − 34 |
|---|---|---|---|---|---|
| replace | -0.3 [-2.3, +1.6] | -1.8 [-3.9, +0.4] | +0.9 [-1.4, +3.2] | -0.6 [-2.7, +1.5] | +1.2 [-1.2, +3.4] |
| append | -0.4 [-1.8, +1.1] | -0.4 [-1.8, +1.1] | -0.9 [-2.3, +0.5] | -0.8 [-2.2, +0.5] | -0.5 [-2.1, +1.1] |

Under the 4B in replace mode the same: 62.7 / 64.3; against the untrained 3B -1.4 [-3.6, +0.7] and +0.2 [-2.2, +2.4];
against run 6's copy **-5.6** [-7.9, -3.4] and **-4.0** [-6.3, -1.9]; against run 11's copy **-3.6** [-5.8, -1.4] and
**-2.0** [-4.1, -0.0].

Other subsets, 34 and 35 in that order. Theorem against runs 28 / 29: replace **+2.7** [+1.2, +4.3] / +1.0 and
**+2.5** [+1.1, +3.9] / +0.7; append **+2.3** [+1.1, +3.5] / **+1.8** [+0.5, +3.1] and **+1.9** [+0.7, +3.1] / **+1.3**
[+0.1, +2.5]; against the untrained 3B and runs 6 and 11 inside every CI (replace +0.1 and -0.1 on the untrained 3B).
Design against the untrained 3B: replace **+15.1** [+8.0, +22.6] and **+13.0** [+6.2, +20.2], append **+15.0** [+9.1,
+21.8] and **+16.7** [+10.2, +23.4]; against runs 6 and 11 replace -5.4 / -1.1 and **-7.6** [-14.6, -0.5] / -3.2,
append inside every CI; against runs 28 and 29 inside every CI except 35 − 28 in append mode, **+6.6** [+1.0, +12.5].
Negation in replace mode against runs 28 / 29: **-2.9** [-5.5, -0.4] / **-4.6** [-7.7, -1.8] and -1.9 / **-3.6** [-6.4,
-0.9]; against run 11 **-2.6** [-5.0, -0.4] (run 34); against the untrained 3B +0.2 and +1.2; append mode inside every
CI. Traffic inside every CI in both modes against all five baselines (80 queries).

Read:
- **Knowledge: not a win.** Append mode 68.0 / 67.5 against the 68.5 bar: both seeds under it, inside the CI (-0.5,
  -1.0). Replace mode 63.4 / 64.6: on the untrained floor (64.4), inside the CI. The success rule in Queue row 34
  (above 68.5 in append mode outside the CI on both seeds; a gain on runs 6 and 11 outside the CI) is met by neither
  seed on either count.
- **Against the StackExchange-only pair the mix loses in replace mode**: -4.6, -2.6 and -3.4 outside the CI, -1.4
  inside it (run 35 on run 11); the same under the 4B on all four pairings. In append mode the four differences are
  -0.2 to -1.2, all inside the CI. BM25 knowledge is 4 to 9 under runs 6 and 11 in replace mode (49.6 / 52.0 against
  58.6 / 55.8).
- **Against the E-VQA-only pair the mix is the same policy on knowledge**: all eight differences inside the CI (-1.8
  to +0.9). On MRMR knowledge runs 34 / 35 write a median 82 / 83 tokens, 28% / 30% one sentence, 28% / 39% with the
  prompt's numbered steps; runs 28 / 29 78 / 125, 25% / 21%, 19% / 31%; runs 6 / 11 (5090 copies) 206 / 189, 0% / 4%,
  100% / 77%; the untrained 3B 185, 7%, 55%. Half the training questions being StackExchange did not keep run 6's
  rewrites on the knowledge queries.
- **The short rewrites lose, the long ones do not**, as in runs 28 and 29. Against the untrained 3B in replace mode by
  the mixed run's rewrite length, run 34: 0–25 tokens (n=126) -2.5, 25–60 (n=96) -3.8, 60–150 (n=136) -0.8, over 150
  (n=197) +1.3; run 35: (n=82) -4.1, (n=150) -4.8, (n=112) +4.2, (n=211) +3.5. Against run 6's copy: -10.7, -7.0, -1.2,
  -1.9 and -9.0, -6.4, -2.0, +0.2. 40% / 42% of the knowledge rewrites are under 60 tokens.
- **Theorem is what the StackExchange half kept.** 49.9 / 49.6 replace, the untrained level (49.8) and runs 6 and 11's
  (49.4 / 49.1), +2.5 to +2.7 on run 28 outside the CI and +1.3 to +2.3 on both of runs 28 and 29 in append mode. On
  theorem queries the mixed runs write a median 649 / 686 tokens (untrained 742), 4% / 5% one sentence.
- **Design keeps the gain of every pair that moved**: +13 to +17 on the untrained 3B in both modes, inside the CI of
  run 11 and, but for one pairing in the mix's favor, of runs 28 and 29; run 35 is 7.6 under run 6 in replace mode. Negation in replace mode falls back from
  runs 28 and 29's 8.4 / 10.2 to the untrained level (5.6 / 6.6 against 5.3).

Examples (`results/grpo/3b_full_mix_titlesec_b04{,_seed1}/examples.jsonl`, the same two dev questions of each set,
greedy, rewards on this recipe's scale). The two StackExchange questions (3D printing, under-extrusion): both runs cut
the untrained model's multi-step rewrite to its first one or two sentences ("The essential problem is that the
extrusion is not consistent."); on the first that is paid +0.005 on both runs against the untrained -0.034, on the
second +0.001 / +0.008 against +0.027. "What does this reptile eat?": run 34 names the rattlesnake and its prey in
three sentences (+0.023 against the untrained +0.019); run 35 stops after step (1), "identifying what the reptile in
the image eats" (-0.023 against +0.008). The New Museum question: run 34 answers "The museum was built in 1979."
(+0.037 against the untrained +0.140, which names the museum); run 35 keeps the untrained answer (+0.126 against
+0.134).

### Why

- **Which rewrite a query gets follows what the query looks like, and MRMR knowledge looks like E-VQA.** In training
  the policy held two styles at once: StackExchange rollouts of 165 to 269 tokens and E-VQA rollouts of 64 to 90 at the
  end, and on the dev sets 201 to 215 against 70 to 77. A knowledge query is an image with a short question, as an
  E-VQA question is; a theorem query is a long problem statement, as a StackExchange question is. On knowledge the
  mixed runs write what runs 28 and 29 wrote (median 82 / 83 tokens against 78 / 125) and score what they scored; on
  theorem they write long and score what runs 6 and 11 scored. The mix did not transfer run 6's rewrites to the
  knowledge queries; it routed them to the E-VQA style.
- **The StackExchange half never paid.** Its dev reward rose from -0.020 / -0.017 to -0.012 on both seeds and stayed
  negative: under the append-scored reward the rewrite added to a StackExchange question still lowers the cosine to the
  accepted answer. On the two StackExchange examples above the policy's change is to add less: the rewrite cut to its
  first sentences. Runs 6 and 11 trained on the rewrite-scored reward at KL 0.008 (`reward.score=rewrite`,
  `grpo.beta=0.008`), so this pair is also the first time StackExchange was trained under append scoring and KL 0.04;
  the 2.6 to 4.6 points lost to them in replace mode are the sum of the E-VQA half and those two changes, and this pair
  does not separate them.
- **The E-VQA half reproduced runs 28 and 29, short rewrites included.** Its dev reward reached +0.007 on seed 0 with
  half the E-VQA questions those runs saw, and the knowledge rewrites under 60 tokens lose 2.5 to 4.8 to the untrained
  3B as theirs did (5 to 8). The reward is still blind to length on E-VQA ("Reward check (Nov 9, 2026)"), and
  mixing in a set with long targets did not change what it pays on the E-VQA questions.

### Next

- Eighth pair trained with E-VQA in the pool (runs 20 to 35) and none above the untrained 3B's 68.5 in append mode; run
  6 on StackExchange alone remains the best full-weight run in replace mode (68.0 on the 5090, 67.7 on Sol).
- Nothing is queued. What this pair leaves open, if the data question is taken further: the StackExchange half alone
  under the append-scored reward at KL 0.04 (one pair) would separate the reward's scoring from the E-VQA half in the
  replace-mode loss (data and KL weight held as here); a mix weighted toward StackExchange (share 0.8 / 0.2) would test whether the knowledge queries
  still route to the E-VQA style. Each needs an offline reward check first ([evqa_tuning.md](evqa_tuning.md)).
- The mixed loader (`data.sources`), the per-source targets caches and the per-source reward metrics were merged to
  `main` from the branch `mixed-data` on Nov 15, 2026 (PR 7).

## Runs 32 and 33 (Nov 9, 2026, Sol, Hector, branch `training-data-merge`): a floor on rollout length on runs 28 and 29's recipe, two seeds; the rollouts stay long, the dev reward stays negative, MRMR knowledge lands on or under the untrained 3B and the design gain is gone

**The campaign.** The second of the two untried knobs Hector reopened the campaign for on Nov 9 (05:35 MST; the first
was training length, runs 30 and 31). Queue rows 32 and 33: run 28's recipe (KL 0.04, append-scored reward,
`data.target=title_section`, constant LR 1e-6, 300 steps) with `--set reward.length_floor_tokens=60
reward.length_floor_penalty=0.03`: up to 0.03 is subtracted from a rollout under 60 tokens, linearly to zero tokens
(`length_floor_penalty` in `reward.py`, [evqa_tuning.md](evqa_tuning.md) step 8; the setting and the pass rule were
written before the offline check, which it passed, "Reward check (Nov 9, 2026)" above). Smoke 811454, then jobs 820799
(seed 0, 3 h 30 min, sg036) and 820801 (seed 1, 3 h 30 min, sg025), `MMRQR_NO_EVAL=1`, no restarts, both billed
`class_cse57669240fall2026`. Merged policies pulled to the desktop and scored there in both modes (18:30 to 18:53 MST),
reports rendered on the 5090 too.

### Question

Runs 28 and 29's MRMR knowledge rewrites of 60 tokens or more beat the untrained 3B in replace mode by 1 to 4 points and
the shorter ones lose 5 to 13, while the training reward was blind to length (correlation of the gain with the token count
-0.007 / +0.005). Does charging the short rollouts keep the policy on the long side, and does the title-target gain then
reach MRMR?

### Training (checkpoint-300 `trainer_state.json`, the pulled `completions/*.parquet`)

The floor did what it was built for. The fraction of rollouts under 60 tokens (`reward/short_frac`) fell from 0.38 /
0.28 in steps 1–50 to 0.23 / 0.12 in steps 251–300 (runs 28 / 29 at the end: 55% / 62% of rollouts under 60 tokens);
mean rollout length rose from 118 / 147 to 152 / 189 tokens (28 / 29: 81 / 89); over steps 201–300 the median rollout
is 138 / 149 tokens with 22% / 18% under 60, and the sub-25-token rollouts carry a mean advantage of -0.34 / -0.26 (the
charge, visible). The penalty itself cost 0.003 / 0.002 of reward at the end.

What it did not do is let the reward rise. Train reward (penalty included) over the last 50 steps -0.016 / -0.015
against runs 28 / 29's -0.003 / -0.006; dev reward at step 300 **-0.010 / -0.007** (the penalty's share 0.003 / 0.002,
so -0.007 / -0.005 of cosine gain) against **+0.007 / +0.005**, the first E-VQA pair since runs 20 and 21 whose dev
reward never turned positive. KL stayed at 0.016 / 0.019 (28 / 29: 0.056 / 0.055): the policy moved a third as far.
Reward std 0.047 / 0.057, no group with zero reward std, 0 to 9% of rollouts cut at the 500-token cap at the end.

### Result (MRMR nDCG@10 × 100, 8B retriever, all rows scored on the 5090)

Replace mode (the paper's setting):

| run | knowledge | theorem | negation | design | traffic | BM25 knowledge | 4B knowledge |
|---|---|---|---|---|---|---|---|
| 32 length floor 60 tokens / 0.03, seed 0 | 61.9 | 49.5 | 6.4 | 16.4 | 42.0 | 49.9 | 61.9 |
| 33 length floor 60 tokens / 0.03, seed 1 | 64.5 | 48.8 | 9.6 | 17.8 | 47.1 | 54.2 | 63.3 |
| 28 title + section target, seed 0 | 63.7 | 47.2 | 8.4 | 26.6 | 50.6 | 49.8 | 62.7 |
| 29 title + section target, seed 1 | 65.2 | 48.9 | 10.2 | 29.5 | 52.7 | 54.7 | 65.7 |
| untrained 3B | 64.4 | 49.8 | 5.3 | 15.2 | 50.1 | 52.6 | 64.1 |

Append mode (original query + rewrite):

| run | knowledge | theorem | negation | design | traffic | BM25 knowledge |
|---|---|---|---|---|---|---|
| 32 length floor 60 tokens / 0.03, seed 0 | 66.6 | 48.9 | 10.7 | 25.4 | 49.0 | 53.5 |
| 33 length floor 60 tokens / 0.03, seed 1 | 67.2 | 48.4 | 11.9 | 20.4 | 49.4 | 55.0 |
| 28 title + section target, seed 0 | 68.4 | 47.1 | 12.0 | 23.4 | 52.0 | 51.5 |
| 29 title + section target, seed 1 | 68.4 | 47.7 | 11.9 | 29.2 | 55.3 | 53.5 |
| untrained 3B | **68.5** | 48.2 | 11.1 | 13.3 | 53.8 | 54.2 |

Paired differences on knowledge (per-query bootstrap, 4,000 resamples, 95% CI, `scripts/eval/compare_runs.py`; the
JSONs are `results/grpo/3b_full_evqa_floor_b04/compare_vs_{28_29,untrained}_{replace,append}.json`, in git):

| mode | 32 − 28 | 32 − 29 | 33 − 28 | 33 − 29 | 32 − untrained | 33 − untrained | seed noise 33 − 32 |
|---|---|---|---|---|---|---|---|
| replace | -1.9 [-4.3, +0.5] | **-3.4** [-5.9, -0.8] | +0.8 [-1.4, +3.0] | -0.7 [-2.7, +1.4] | **-2.5** [-4.8, -0.2] | +0.2 [-1.8, +2.2] | **+2.7** [+0.5, +4.9] |
| append | **-1.7** [-3.2, -0.3] | **-1.7** [-3.2, -0.2] | -1.2 [-2.7, +0.2] | -1.2 [-2.8, +0.3] | **-1.8** [-3.2, -0.5] | -1.3 [-2.7, +0.1] | +0.5 [-0.9, +1.9] |

Under the 4B in replace mode the same: 61.9 / 63.3, 32 − 29 **-3.9** [-6.4, -1.4], 33 − 29 **-2.4** [-4.6, -0.3], 32 −
untrained -2.2 [-4.4, +0.0], 33 − untrained -0.7 [-2.7, +1.3].

Other subsets, 32 − 28, 32 − 29, 33 − 28, 33 − 29: design replace **-10.2** [-17.5, -2.8], **-13.1** [-20.9, -5.2],
**-8.8** [-16.1, -1.5], **-11.7** [-18.4, -5.2] (against the untrained 3B +1.1 [-5.2, +7.7] and +2.5 [-4.0, +9.1]),
append +2.0 [-5.0, +8.7], -3.8 [-10.3, +2.6], -3.1 [-9.8, +3.6], **-8.9** [-15.7, -2.6] (against the untrained 3B
**+12.1** [+6.7, +17.5], **+7.1** [+1.8, +12.6]); theorem replace **+2.3** [+0.7, +4.0], +0.6, **+1.6** [+0.2, +3.1],
-0.1, append **+1.8** [+0.5, +3.0], +1.2 [-0.1, +2.5], **+1.3** [+0.2, +2.5], +0.8 (against the untrained 3B -0.2 and
-1.0 in replace mode: the floor pair is where the untrained model is, runs 28 and 29 were under it); negation replace
-2.0, **-3.8** [-6.8, -0.9], +1.2, -0.6 (against the untrained 3B +1.1 and **+4.3** [+1.2, +7.5]); traffic replace -8.5
[-17.3, +0.3], **-10.7** [-19.5, -2.2], -3.5, **-5.6** [-11.0, -0.6] (run 32 **-8.1** [-14.9, -1.7] on the untrained
3B, its R@100 73.2 against 86.0), append -3.0, **-6.2** [-12.3, -0.4], -2.7, **-5.9** [-10.4, -1.7].

Read:
- **Knowledge: not a win, and under runs 28 and 29.** Append mode 66.6 / 67.2 against 68.4 / 68.4 and the 68.5 bar:
  both seeds below both parents and below the bar, run 32 outside the CI on all three (-1.7, -1.7, -1.8), run 33 at the
  edge (-1.2, -1.2, -1.3). Replace mode 61.9 / 64.5: run 32 under the untrained floor outside the CI (-2.5) and 3.4
  under run 29; run 33 on the floor (+0.2) and inside the CI of both parents. The seed gap, 2.7 points in replace
  mode outside the CI, is the widest of the campaign's pairs that did not collapse.
- **The rewrites are the untrained model's, slightly worse.** On MRMR knowledge run 32 writes a median 176 tokens, 4%
  one sentence, 69% with the prompt's numbered steps; run 33 203, 2%, 82%; the untrained 3B 185, 7%, 55%; runs 28 / 29
  78 / 125, 25% / 21%, 19% / 31%. By rewrite length against the untrained 3B in replace mode, run 32: 0–25 tokens
  (n=17) -0.1, 25–60 (n=29) -0.9, 60–150 (n=158) **-7.1**, over 150 (n=351) -0.7; run 33: under 60 (n=16) +12.7 on 16
  queries, 60–150 (n=105) +0.6, over 150 (n=434) -0.4. The short bucket the floor was aimed at is empty (46 and 16
  queries against 195 and 148 for runs 28 / 29), and the long rewrites that remain are not better than the untrained
  model's; run 32's mid-length rewrites are 7 points worse.
- **Design: the gain is gone.** 16.4 / 17.8 replace against runs 28 / 29's 26.6 / 29.5 and the untrained 15.2; -9 to
  -13 on the parents outside the CI on all four pairings; append 25.4 / 20.4 against 23.4 / 29.2 (+12 / +7 on the
  untrained 13.3, still). Runs 24 to 29 lifted design 10 to 16 points above the untrained 3B in replace mode as a side
  effect of moving (KL 0.05–0.09); the floor pair moved a third as far and design stayed where the untrained model is.
  Run 32 is the one place it moved on design, and the wrong way: its design rewrites are a median 236 tokens against
  564 for run 28 and 567 for the untrained 3B, and its design R@100 is 70.5 against 89.8 / 90.9.
- **Theorem (confirmation only) is the pair's one gain**, +1.6 to +2.3 on run 28 outside the CI in both modes, +1.3 to
  +1.8 in append mode; against the untrained 3B it is -0.2 / -1.0: the floor pair did not lose theorem the way runs 28
  and 29 did (-2.6 / -0.9), because it did not learn to be short. Traffic and negation (run 32) lose, outside the CI on
  some pairings; design and traffic have the campaign's widest CIs.

Examples (`results/grpo/3b_full_evqa_floor_b04{,_seed1}/examples.jsonl`, the same four E-VQA dev questions, greedy,
rewards on this recipe's scale): "What does this reptile eat?": run 32 keeps the untrained model's three numbered steps
at 171 words and names the rattlesnake in step (3) (+0.065 against the untrained +0.017); run 33 the same at 139 words,
ending on what rattlesnakes eat (+0.080); the one-sentence answer runs 30 and 31 gave (+0.059) is what the floor forbids.
The New Museum questions: run 33 answers one of them with the "(1) The essential problem in the query is…" boilerplate and
is paid -0.015 for it against the untrained +0.135; run 32 keeps the untrained answer with the year (+0.133). The Semper
Museum: run 33's 80-word paragraph on the Semper Gallery and Gottfried Semper earns +0.326, the pair's largest payment.

### Why

- **The reward's only free direction was length, and the floor closed it.** The title-and-section target pays a short
  correct answer as much as a paragraph (runs 30 and 31: dev reward doubled while the rewrites shortened), so on this
  reward the policy's cheapest gain is to shorten. Charging rollouts under 60 tokens removes that gain and leaves the
  policy with nothing the reward can pay for that the 0.6B measures over a 150-token rewrite: the dev reward stays
  negative, KL stays at 0.016–0.019, and the merged policy writes what the untrained model writes. MRMR scores it as the
  untrained model, minus the drift (-1 to -3).
- **The offline check's pass was across policies, not within one.** The floored reward reordered the eleven E-VQA
  policies as MRMR does because it charges the collapsed runs (Spearman +0.16 → +0.92); within a policy its per-query
  gain was 0.02. The check said the floor would stop a collapse, and it did; it never said the floor would lift a
  non-collapsed policy, and it did not. The within-policy Spearman is the number to require of the next reward change.
- **Both of Hector's Nov 9 knobs are at a verdict.** Training length (runs 30 / 31) buys dev reward and nothing on
  MRMR; the length floor (runs 32 / 33) buys long rewrites and nothing on MRMR. Seven pairs on E-VQA (runs 20 to 33),
  none above the untrained 3B's 68.5 in append mode; the best of them, runs 28 and 29, sit on it.

### Next

- Nothing is queued. The rest of the untried list (learning rate, generations per prompt, E-VQA + StackExchange mix,
  dropped-term penalty, retrieval-rank reward) stays untried unless Hector points there; of these only the
  retrieval-rank reward (the reward the retriever itself computes, `reward.score=retrieval` against the MRMR-style corpus
  of E-VQA Wikipedia sections) addresses what every pair has shown, that cosine toward the gold section is not what the
  8B over MRMR pays for, and run 15 (the 8B as the reward on StackExchange) is the caution against it. The branch goes
  to its PR when Hector says.
- Reports: `results/grpo/3b_full_evqa_floor_b04{,_seed1}/{report.md,curves.png,examples.jsonl}`, rendered on the 5090,
  committed with this section together with the four comparison JSONs (and, from this commit on, runs 30 and 31's four,
  which the `.gitignore` had kept out of the previous commit).

## Runs 30 and 31 (Nov 9, 2026, Sol, Hector, branch `training-data-merge`): runs 28 and 29 continued from step 300 to 600, nothing else changed; the dev reward keeps rising, MRMR knowledge does not move, design rises further

**The campaign.** The first of the two untried knobs Hector reopened the campaign for on Nov 9 (05:35 MST; the other is
the length floor, runs 32 and 33). Queue rows 30 and 31: run 28's and run 29's step-300 checkpoints resumed under new
run names with `--set grpo.max_steps=600`, the only setting a resumed run may change, so steps 301 to 600 are run 28's
recipe (KL 0.04, append-scored reward, `data.target=title_section`, constant LR 1e-6) with the optimizer state restored;
nothing else differs. Jobs 818635 (seed 0, 2 h 59 min, sg032) and 818636 (seed 1, 3 h 01 min, sg027), `MMRQR_NO_EVAL=1`,
no restarts, both billed `class_cse57669240fall2026`. Two earlier attempts failed before training: job 810104 was refused
by the resume settings check over the two `reward.length_floor_*` keys the configs had gained since the checkpoint
(fixed, fd8f213), and job 816914 resumed at step 301 with **no weights loaded** (transformers 5.17's Trainer matches none
of Qwen2.5-VL's saved parameter names; KL 0.0001 where run 28 had ended at 0.05) and was cancelled after 17 minutes with
its rollout logs removed; the loader fix is 5d00fed (`patch_resume_loader`, smoked as job 818511, 825 tensors loaded),
and both real jobs logged KL 0.04–0.08 at steps 301–305. Both are in [sol.md](sol.md)'s failures table. Merged policies
pulled to the desktop and scored there in both modes (15:12 to 15:42 MST), reports rendered on the 5090 too.

### Question

The dev reward was still rising at step 300 on both seeds (run 28 +0.0068, run 29 +0.0050 at step 300) with the KL at
0.04–0.06 and no collapse. Does another 300 steps of the same recipe take append-mode knowledge above 68.5?

### Training (checkpoint-600 `trainer_state.json`)

The dev reward kept rising: run 30 +0.0068 (step 300) → +0.0161 (600, peak +0.0193 at 550); run 31 +0.0050 → +0.0183
(peak +0.0230 at 500). Train reward over the last 100 steps +0.003 / +0.008 (run 30) and +0.011 / +0.005 (run 31), the
first windows above zero on either seed. KL rose with it, to 0.10–0.15 on run 30 (0.056 in steps 251–300) and 0.08–0.10
on run 31; mean rollout length 76–93 tokens at the end, no group with zero reward std. The curve the continuation was
betting on did what it promised; MRMR below says what it bought.

### Result (MRMR nDCG@10 × 100, 8B retriever, all rows scored on the 5090)

Replace mode (the paper's setting):

| run | knowledge | theorem | negation | design | traffic | BM25 knowledge | 4B knowledge |
|---|---|---|---|---|---|---|---|
| 30 run 28 continued to 600, seed 0 | 63.2 | 46.9 | 8.0 | 34.0 | 52.1 | 52.9 | 62.2 |
| 31 run 29 continued to 600, seed 1 | 62.6 | 45.9 | 7.3 | 34.9 | 49.1 | 50.0 | 62.5 |
| 28 title + section target, seed 0 (step 300) | 63.7 | 47.2 | 8.4 | 26.6 | 50.6 | 49.8 | 62.7 |
| 29 title + section target, seed 1 (step 300) | 65.2 | 48.9 | 10.2 | 29.5 | 52.7 | 54.7 | 65.7 |
| untrained 3B | 64.4 | 49.8 | 5.3 | 15.2 | 50.1 | 52.6 | 64.1 |

Append mode (original query + rewrite):

| run | knowledge | theorem | negation | design | traffic | BM25 knowledge |
|---|---|---|---|---|---|---|
| 30 run 28 continued to 600, seed 0 | 68.1 | 47.7 | 11.0 | 30.5 | 55.1 | 51.1 |
| 31 run 29 continued to 600, seed 1 | 67.5 | 47.9 | 10.2 | 36.0 | 51.3 | 47.7 |
| 28 title + section target, seed 0 (step 300) | 68.4 | 47.1 | 12.0 | 23.4 | 52.0 | 51.5 |
| 29 title + section target, seed 1 (step 300) | 68.4 | 47.7 | 11.9 | 29.2 | 55.3 | 53.5 |
| untrained 3B | **68.5** | 48.2 | 11.1 | 13.3 | 53.8 | 54.2 |

Paired differences on knowledge (per-query bootstrap, 4,000 resamples, 95% CI, `scripts/eval/compare_runs.py`; the
JSONs are `results/grpo/3b_full_evqa_titlesec_b04_s600/compare_vs_{28_29,untrained}_{replace,append}.json`):

| mode | 30 − 28 | 31 − 29 | 30 − untrained | 31 − untrained | seed noise 31 − 30 |
|---|---|---|---|---|---|
| replace | -0.5 [-2.8, +1.9] | **-2.6** [-4.6, -0.6] | -1.1 [-3.6, +1.3] | -1.8 [-3.9, +0.4] | -0.6 [-2.9, +1.7] |
| append | -0.3 [-1.7, +1.2] | -0.9 [-2.3, +0.4] | -0.4 [-1.9, +1.2] | -1.0 [-2.6, +0.4] | -0.6 [-2.0, +0.7] |

Other subsets, 30 − 28 then 31 − 29: design replace +7.4 [-1.7, +16.2], +5.4 [-2.8, +13.7], append **+7.1** [+0.3,
+14.1], **+6.8** [+0.5, +12.8] (against the untrained 3B: replace **+18.7** [+9.9, +27.8], **+19.6** [+12.3, +27.6],
append **+17.2** [+11.8, +23.3], **+22.7** [+16.3, +29.6]); theorem replace -0.3 [-1.8, +1.3], **-3.0** [-4.6, -1.4],
append +0.6 [-0.6, +1.9], +0.2 [-1.0, +1.5]; negation replace -0.4 [-2.8, +2.0], **-2.8** [-5.2, -0.8], append -1.1
[-2.9, +0.6], -1.7 [-3.7, +0.1]; traffic inside the (wide) CI everywhere.

Read:
- **Knowledge: not a win; training length is not the lever.** Append mode 68.1 / 67.5 against 68.4 / 68.4 at step 300
  and the 68.5 bar: inside the CI on both seeds against both, and both seeds moved down. Replace mode 63.2 / 62.6: run 30
  inside the CI of run 28 and of the untrained floor, run 31 **-2.6** on run 29 outside the CI and under the floor's
  point estimate on both seeds (-1.1, -1.8, inside the CI). Under the 4B the same, 62.2 / 62.5 against 62.7 / 65.7. The
  most-trained E-VQA policies are not the best ones.
- **The dev reward and MRMR parted ways.** Steps 301–600 more than doubled the dev reward on both seeds (+0.007 →
  +0.016, +0.005 → +0.018) and lowered or held every MRMR knowledge number. This is the run 15 pattern (the 8B as reward:
  dev reward up, MRMR down) on the other axis: the reward keeps finding cosine toward the title-and-section target that
  the 8B retriever over the MRMR corpus does not pay for. The dev reward does not pick a winner; this pair is the
  cleanest case of it on E-VQA.
- **The policy keeps shortening, and the short rewrites cost.** On MRMR knowledge run 30 writes a median 107 tokens, 31%
  one sentence, 52% with the prompt's numbered steps (run 28: 78, 25%, 19%); run 31 a median **53** tokens, 35%, **10%**
  (run 29: 125, 21%, 31%; the untrained 3B 185, 7%, 55%). By rewrite length against the untrained 3B in replace mode,
  run 30: 0–25 tokens (n=146) **-11.9**, 25–60 (n=70) +7.3, 60–150 (n=128) +1.1, over 150 (n=211) +2.2; run 31: 0–25
  (n=161) -2.8, 25–60 (n=143) -1.0, 60–150 (n=162) -2.8, over 150 (n=89) +0.7. Run 30 is the pair of run 28: a quarter
  of its rewrites are under 25 tokens and lose 12 points, the rest are above the untrained model by 1 to 7. Run 31
  drifted to short answers on 56% of the questions and lost everywhere but the long tail. The length floor of runs 32
  and 33 is aimed at exactly this bucket.
- **Design** 34.0 / 34.9 replace, 30.5 / 36.0 append: the campaign's highest, +7 on runs 28 / 29 (outside the CI in append
  mode on both seeds) and +17 to +23 on the untrained 3B. Design is the one MRMR subset where the E-VQA policies keep
  improving with training; do-no-harm holds, and more.
- **Theorem and traffic (confirmation only).** Run 31 loses theorem (-3.0 on run 29) and negation (-2.8) in replace mode,
  outside the CI, as the short answers spread to those subsets; run 30 does not move. Traffic is inside the CI everywhere.

Examples (`results/grpo/3b_full_evqa_titlesec_b04_s600{,_seed1}/examples.jsonl`, the same four E-VQA dev questions,
greedy, rewards on this recipe's scale): "What does this reptile eat?": run 30 *"This reptile is a rattlesnake, and it
eats small mammals, birds, and other reptiles."* (+0.059, the pair's largest payment, one sentence); run 31 names the
rattlesnake and spends the rest on the rattle (+0.005). The New Museum questions: both policies keep the untrained
model's answer with the year changed (+0.129 and +0.128 against +0.135). The reward pays a one-sentence correct answer as
much as a paragraph; MRMR does not.

### Why

- **More steps buy more of what the reward measures, and the reward's measure stopped tracking MRMR at step 300.** The
  offline check ordered the ten E-VQA policies by MRMR knowledge over a span of two points (Spearman +0.15 under the
  plain reward); within that span, 300 more steps of climbing the dev reward moved MRMR knowledge by -0.3 to -2.6.
  The KL that doubled (0.05 → 0.10–0.15) was spent on shorter answers, not better retrieval queries.
- **The policy's length is the only thing the reward left free**, and it kept moving in the direction MRMR punishes
  (`length_penalty` is a cap, not a floor). The floor on rollout length (runs 32 and 33, in training as this is written,
  fraction of rollouts under 60 tokens 0.41 → 0.20 by step 100 on both seeds) is the direct test of whether holding the
  length lets the title-target gain reach MRMR.

### Next

- Runs 32 and 33 (`3b_full_evqa_floor_b04{,_seed1}`, jobs 820799 / 820801) finish and are scored on the 5090 the same
  way; the comparison is against runs 28 / 29 (same recipe, 300 steps, no floor) and the untrained 3B. If the floor pair
  does not beat 68.5 either, the E-VQA campaign has taken both of Hector's Nov 9 knobs to a verdict and the rest of the
  untried list (learning rate, generations per prompt, E-VQA + StackExchange mix, dropped-term penalty, retrieval-rank
  reward) stays untried unless a result points there; the branch goes to its PR.
- Reports: `results/grpo/3b_full_evqa_titlesec_b04_s600{,_seed1}/{report.md,curves.png,examples.jsonl}`, rendered on the
  5090, committed with this section together with the four comparison JSONs.

## Runs 28 and 29 (Nov 8 to 9, 2026, Sol, Hector, branch `training-data-merge`): the Wikipedia title prepended to the reward target on the KL-0.04 append-scored recipe, two seeds; the dev reward turns positive for the first time, knowledge lands on the untrained bar in both modes

**The campaign.** Step 5 of [evqa_tuning.md](evqa_tuning.md), the (b) of the "Runs 26 and 27" Next. Jobs 757971 (seed
0, 2 h 57 min, sg045) and 757972 (seed 1, 2 h 59 min, sg018), `configs/grpo_sol_evqa.yaml` with `--set grpo.beta=0.04
data.target=title_section`: run 24's recipe with the reward's positive document changed from the gold Wikipedia section
to the article's title followed by the section (`mmrqr/train/grpo/data.py` `target_text`; the code lever is commit
cc35e65, smoked as job 757970, 13 min). The target passed its offline check first ("Reward checks (Nov 8, 2026)" below).
`MMRQR_NO_EVAL=1`, no restarts. Both merged policies were pulled to the desktop and scored there in both modes (Nov 8,
23:01 to 23:20 MST, after Hector's evening hold on the GPU); the reports were rendered on the 5090 too (`04_report_run.py
--data-dir data/evqa`, commit 38b6ca3), not on Sol, by the Nov 8 rule that Sol trains and the 5090 benchmarks. The bar is
the untrained 3B, 68.5 append / 64.4 replace; the comparisons are also against run 11's 5090 copy and against runs 24 and
25, the same recipe with the section target. Theorem and traffic are reported for confirmation only: the criterion is
knowledge, with design as the do-no-harm check. Every job of the pair billed `class_cse57669240fall2026`.

### Question

The section target pays for the answer's form ([evqa_analysis.md](evqa_analysis.md) section 6, confirmed by runs 20 to
27). The gold id carries the article's title (`WikiWeb_<title>_<n>`), so a target that begins with the title pays for
naming the entity in the image, which is what retrieval on these questions needs. Does the reward turn positive, and does
append-mode knowledge rise above 68.5?

### Result (MRMR nDCG@10 × 100, 8B retriever, all rows scored on the 5090)

Replace mode (the paper's setting):

| run | knowledge | theorem | negation | design | traffic | BM25 knowledge |
|---|---|---|---|---|---|---|
| 28 title + section target, seed 0 | 63.7 | 47.2 | 8.4 | 26.6 | 50.6 | 49.8 |
| 29 title + section target, seed 1 | 65.2 | 48.9 | 10.2 | 29.5 | 52.7 | 54.7 |
| 24 KL 0.04, section target, seed 0 | 63.3 | 48.2 | 8.4 | 16.5 | 51.4 | 47.4 |
| 25 KL 0.04, section target, seed 1 | 64.7 | 48.6 | 9.6 | 34.4 | 52.6 | 52.7 |
| 11 StackExchange, seed 1 (5090 copy) | 66.0 | 49.1 | 8.1 | 31.4 | 51.9 | 55.8 |
| untrained 3B | 64.4 | 49.8 | 5.3 | 15.2 | 50.1 | 52.6 |

Under the 4B (replace, knowledge): run 28 62.7, run 29 65.7, runs 24 / 25 62.9 / 64.5, run 11's copy 66.3, the untrained
3B 64.1.

Append mode (original query + rewrite):

| run | knowledge | theorem | negation | design | traffic | BM25 knowledge |
|---|---|---|---|---|---|---|
| 28 title + section target, seed 0 | 68.4 | 47.1 | 12.0 | 23.4 | 52.0 | 51.5 |
| 29 title + section target, seed 1 | 68.4 | 47.7 | 11.9 | 29.2 | 55.3 | 53.5 |
| 24 KL 0.04, section target, seed 0 | 67.8 | 48.2 | 11.7 | 17.1 | 53.0 | 48.8 |
| 25 KL 0.04, section target, seed 1 | 68.1 | 48.3 | 11.5 | 30.9 | 56.1 | 52.6 |
| 11 StackExchange, seed 1 (5090 copy) | 68.2 | 48.7 | 11.3 | 29.2 | 54.0 | 56.2 |
| untrained 3B | **68.5** | 48.2 | 11.1 | 13.3 | 53.8 | 54.2 |

Paired differences on knowledge (per-query bootstrap, 4,000 resamples, 95% CI, `scripts/eval/compare_runs.py`):

| mode | 28 − 11 copy | 29 − 11 copy | 28 − untrained | 29 − untrained | 28 − 24 | 29 − 25 | seed noise 29 − 28 |
|---|---|---|---|---|---|---|---|
| replace | **-2.3** [-4.5, -0.1] | -0.8 [-2.8, +1.2] | -0.6 [-2.6, +1.4] | +0.9 [-1.3, +3.0] | +0.4 [-1.6, +2.4] | +0.5 [-1.3, +2.4] | +1.5 [-0.6, +3.5] |
| append | +0.1 [-1.4, +1.6] | +0.1 [-1.2, +1.6] | -0.1 [-1.5, +1.2] | -0.1 [-1.7, +1.5] | +0.6 [-0.7, +1.9] | +0.2 [-1.2, +1.7] | -0.0 [-1.4, +1.4] |

Under the 4B (replace, knowledge): run 28 **-3.6** [-5.8, -1.3] against run 11's copy and -1.3 [-3.4, +0.6] against the
untrained 3B; run 29 -0.5 [-2.5, +1.5] and +1.7 [-0.5, +3.9]; the seeds differ, **+3.0** [+0.9, +5.3].

Other subsets against run 11's copy (28, then 29): design replace -4.9 [-13.1, +3.5], -2.0 [-10.9, +6.7], append -5.8
[-13.0, +0.7], -0.0 [-6.7, +6.4]; theorem replace **-1.9** [-3.4, -0.5], -0.2 [-1.7, +1.3], append **-1.6** [-2.9, -0.4],
-1.1 [-2.4, +0.2]; traffic replace -1.4 [-6.8, +4.1], +0.8 [-3.8, +5.4], append -1.9 [-7.3, +3.1], +1.3 [-3.3, +6.1];
negation replace +0.3 [-2.8, +3.3], +2.1 [-1.1, +5.2], append +0.8 [-1.2, +2.9], +0.6 [-1.4, +2.7]. Against the
untrained 3B: design replace **+11.3** [+4.6, +18.6], **+14.2** [+6.8, +21.9], append **+10.1** [+5.1, +15.7], **+15.9**
[+10.5, +21.7]; theorem replace **-2.6** [-4.1, -1.1], -0.8 [-2.2, +0.5], append -1.0 [-2.2, +0.1], -0.5 [-1.5, +0.5];
negation replace **+3.1** [+0.6, +5.7], **+4.9** [+1.7, +8.1], append +0.9 [-0.8, +2.9], +0.8 [-0.9, +2.6]; traffic
inside the CI on both seeds in both modes. The two seeds differ outside the CI only on theorem in replace mode (+1.7
[+0.4, +3.0]); design in append mode is +5.8 [-0.1, +12.2].

Read:
- **Knowledge: not a win; the campaign's best pair.** Append mode 68.4 on both seeds: the untrained bar to within 0.1,
  inside the CI on both seeds, +0.1 on run 11's copy, +0.6 / +0.2 on runs 24 / 25. Replace mode 63.7 / 65.2: the first
  E-VQA pair inside the untrained floor's CI on both seeds (runs 24 / 25 were 63.3 / 64.7, runs 26 / 27 59.1 / 55.6);
  run 28 is still under run 11's copy (-2.3, just outside the CI), run 29 is not. Under the 4B the seeds split, 62.7 and
  65.7, with the seed difference outside the CI.
- **The gain is in the long rewrites and the short ones give it back.** By rewrite length against the untrained 3B in
  replace mode, run 28: 0–25 tokens (n=98) -0.7, 25–60 (n=97) **-7.5**, 60–150 (n=189) +0.8, over 150 (n=171) +1.8;
  run 29: 0–25 (n=107) **-4.5**, 25–60 (n=41) +1.6, 60–150 (n=155) **+3.9**, over 150 (n=252) +1.1. Against run 11's
  copy: run 28 -3.7, -8.9, -1.3, +1.2; run 29 -8.7, -0.4, +1.9, +0.8. In append mode against the untrained 3B: run 28
  -0.4, -5.1, +1.3, +1.3; run 29 -1.7, -1.3, -0.2, +0.8. Where the policy keeps writing (65% of run 28's knowledge
  rewrites and 73% of run 29's are 60 tokens or more) it is the first E-VQA policy above the untrained model in replace
  mode, by 1 to 4 points; the 35% / 27% under 60 tokens cost 4 to 9 and cancel it.
- **Shorter, not collapsed.** On MRMR knowledge run 28 writes a median 78 tokens, 25% one sentence, 19% with the
  prompt's numbered steps; run 29 125 tokens, 21%, 31% (the untrained 3B 185, 7%, 55%; run 11's copy 189, 4%, 77%;
  the collapsed runs 20 to 23 and 27, about 20 tokens). On theorem both keep the long form (712 tokens, 84% with the
  steps; the untrained 742, 96%). By category against the untrained 3B in replace mode, run 28 loses Art (-12.4) and
  Art_Theory (-7.3) and gains Geography (+3.0); run 29 gains Geography (+15.6) and Art_Theory (+5.2) and loses Art
  (-5.1): the entity-naming categories are the ones that move, in both directions, and Art down on both seeds.
- **Design** 26.6 / 29.5 replace, 23.4 / 29.2 append: 10 to 16 points above the untrained 3B, outside the CI on both
  seeds in both modes, and at run 11's copy and run 25 (wide CIs). The prompt is the standard one, so unlike runs 26 and
  27 this is the training; do-no-harm holds.
- **Theorem and traffic (confirmation only).** Run 28 loses theorem in replace mode (-1.9 against run 11's copy, -2.6
  against the untrained 3B, outside the CI) and run 29 does not (-0.2, -0.8); negation is up on both seeds against the
  untrained 3B in replace mode (+3.1, +4.9); traffic is inside the (wide) CI everywhere.

Examples (both reports rendered on the 5090; the same four E-VQA dev questions as runs 20 to 27, greedy; the rewards are
on this pair's scale, the cosine gain toward the title followed by the section; the "untrained" policy is the untrained 3B
under the standard prompt):
- "What does this reptile eat?": untrained, two numbered steps that doubt the image shows a reptile (+0.017); run 28
  *"The reptile in the image is a rattlesnake. Rattlesnakes are known to eat a variety of prey, including small mammals,
  birds, lizards, and other snakes ..."* (+0.029); run 29 names it too and spends its second half on the rattle (-0.003).
  Scored against the section alone (the first render, before commit eecc822), run 28's rewrite earned -0.027: the title
  is what turns naming the animal from a cost into a payment.
- The two New Museum questions: both policies keep the untrained model's answer with the founding year replaced by a
  year of construction (+0.113 and +0.118 against +0.135 and +0.128), and on the second question run 29 writes the bare
  *"The museum was built in 2015."* (-0.004): the short answer that pays nothing, the shape that costs on MRMR.
- "Who designed the Semper Museum?": untrained *"... the Wikipedia page on the Semper Museum, which states that the museum
  was designed by Gottfried Semper."* (+0.212); run 28 *"The museum in question is the Semper Gallery, located in Dresden,
  Germany. The Semper Gallery was designed by Gottfried Semper, a German architect and designer."* (**+0.356**), run 29
  four sentences with the dates and the square (+0.262). The gallery, the city and the architect, the entity named three
  ways, is the campaign's largest payment.

### Why

- **The title does what the check predicted.** The reward now pays for naming the entity: the appended rewrite is above
  the question's cosine to the target from step 250 on both seeds (never in runs 20 to 27 but one collapsed window), the
  Semper rewrite that names the gallery, the city and the architect earns the campaign's largest payment, and on MRMR
  the long rewrites are the first E-VQA rewrites above the untrained model. The lever works as designed.
- **It nets zero on MRMR because the policy also learned to be short.** Under a cosine-gain reward with the rewrite
  appended, a short correct sentence pays as much as a long one and costs no length, so the median rewrite fell from 185
  tokens to 78 / 125; on MRMR knowledge the rewrites under 60 tokens lose 4 to 9 points in replace mode and 1 to 5 in
  append mode, and they are a third of the set. The reward has no term that asks for the long form (the length penalty
  in `reward.py` is a cap, not a floor), and the KL weight that holds the rollout near the reference at 0.03–0.05 does
  not hold the length.
- **Five pairs, one span.** Runs 20/21 (rewrite-scored), 22/23 (append-scored), 24/25 (KL 0.04), 26/27 (no-answer
  prompt), 28/29 (title target): the best append-mode knowledge of any E-VQA run is 68.4, the untrained 3B's 68.5; every
  lever that changed the policy's behaviour moved replace mode, down (collapse) or back to the floor (this pair), and
  none moved append mode by more than the noise. The offline check ordered the ten E-VQA policies by MRMR knowledge
  correctly (Spearman +0.152) over a span of two points; that span is what E-VQA training has to offer MRMR knowledge
  under the 3B, and the title target reached its top.

### Next

- **The campaign closed here on Nov 8** (both levers taken to their check, (b) trained, (a) failed its check; the branch
  goes to a PR to `main`) and **reopened on Nov 9 on Hector's word** for the two untried knobs below, in that order: Queue
  rows 30 and 31 continue runs 28 and 29 to 600 steps; a rollout-length floor follows, after its offline reward check.
  The two untried knobs on this target: the dev reward was still rising at step 300 on both seeds (run 28 +0.007 at steps 250 and 300, run 29
  +0.003 → +0.005) with the KL at 0.03–0.05, so more steps are not ruled out by collapse; and a floor on rollout length
  (a reward term, not a cap) would address the one place the pair loses. Both are E-VQA Sol runs and by the Nov 8 rule
  need Hector's go-ahead and an offline check of the length term first.
- Reports: both rendered on the 5090 (`results/grpo/3b_full_evqa_titlesec_b04{,_seed1}/{report.md,curves.png,examples.jsonl}`),
  committed with this section; `sol_pull.sh` now also brings the checkpoint's `trainer_state.json` the renderer needs
  (commit 3ce9051).

## Reward check (Nov 9, 2026, 5090): a floor on rollout length passes; the reward's one blind spot on E-VQA was length

**The lever.** Step 8 of [evqa_tuning.md](evqa_tuning.md), the second untried knob of the "Runs 28 and 29" Next; Hector
reopened the campaign for it on Nov 9, 2026, after the training-length continuation (Queue rows 30 and 31). Up to
`reward.length_floor_penalty` is subtracted from a rollout shorter than `reward.length_floor_tokens`, linearly down to zero
tokens; an empty rollout keeps `empty_completion_reward`; the mirror image of run 3's cap penalty (`length_floor_penalty` in
`reward.py`, `reward/short_frac` logged; commit 8116058; 0 in every config). Why: on runs 28 and 29 the knowledge rewrites
of 60 tokens or more beat the untrained 3B in replace mode and the shorter ones lose 5 to 13 points, while the training
reward is blind to length. Over the logged rollouts of steps 201 to 300 the correlation of the cosine gain with the token
count is -0.007 (seed 0) and +0.005 (seed 1), the within-group correlation of the advantage with it -0.04 and -0.05; 55% and
62% of those rollouts are under 60 tokens; the within-group reward std is 0.038 and 0.037. The setting was fixed before the
check: a 60-token floor (where MRMR flips) and a 0.03 penalty (one group std, so a 20-token rollout loses two thirds of a
std against a 60-token one).

**The check** (`reward_vs_mrmr.py --embedder Qwen/Qwen3-Embedding-0.6B --score append --mode replace append
--length-floor-tokens 60 --length-floor-penalty 0.03` plus a sweep, and the same rewrite-scored; one `launch.sh` scope,
`evqa_floor_check`, 4 min; `results/reward_check/Qwen3-Embedding-0.6B.{append,rewrite}.floor.json`). The reward is paid as the
E-VQA runs are trained (the question with the rewrite appended, 0.6B, MRMR gold documents), with and without the floor, for
every scored rewriter's MRMR knowledge and design rewrites; the eleven that count are the untrained 3B (standard prompt) and
runs 20 to 29 (the 5090 copies of 20 and 21). Token counts from the policy tokenizer. The four pre-registered criteria:

| criterion | needed | result at 60 tokens / 0.03 |
|---|---|---|
| (1) knowledge, replace mode: per-query Spearman of the reward with the nDCG@10 gain rises | 8 of 11 | **10 of 11** (run 22 0.440 → 0.438 the exception); mean 0.336 → 0.357 |
| (2) knowledge, append mode: per-query Spearman not below | 6 of 11 | **8 of 11** (runs 20, 21, 23 fall by 0.004 or less); mean 0.272 → 0.277 |
| (3) across the eleven, knowledge: Spearman of mean reward vs nDCG@10 not below | both modes | **replace +0.155 → +0.918, append +0.082 → +0.809** (all 23 scored rewriters: +0.350 → +0.905, +0.561 → +0.774) |
| (4) design, replace mode: per-query Spearman not below | 6 of 11 | **10 of 11** (run 28 0.567 → 0.565); mean 0.531 → 0.538 |

**Read.** The floor's work is across policies: it charges the collapsed runs most (20, 21, 23 have 88 to 97% of their
knowledge rewrites under 60 tokens, 22 has 76%), and those are the policies MRMR ranks lowest in replace mode, so an
ordering the plain reward barely had (+0.16) becomes +0.92. Within a policy the agreement rises by 0.02, as expected: the
floor says nothing about which long rewrite is good, it only stops paying for short ones. Two caveats. The across-policy
Spearman on design dips (+0.936 → +0.882 replace, +0.827 → +0.745 append): the collapsed runs score high on design and the
floor charges them; design is do-no-harm by the per-query criterion, which passes. And the check is on rewrites policies
already produced; a trained policy could satisfy the floor with padding that the cosine gain does not pay for, which is
what the pair tests. The sweep (the eleven, knowledge): every penalty of 0.03 or more at any floor from 40 to 100 tokens
orders the policies at +0.88 to +0.95 and lifts 10 of 11 per-query rhos in replace mode; 0.01 lifts all 11 by less and
orders at +0.54 to +0.57; in append mode criterion (2) weakens at 0.05 (7 of 11) and fails at 100 tokens / 0.05 (5 of 11).
The pre-registered 60 / 0.03 is kept. The rewrite-scored pass (how runs 20 and 21 were paid) agrees: 11 of 11 up in replace
mode, 7 of 11 not below in append mode, across +0.527 → +0.964.

**Queue rows 32 and 33 claimed:** runs 28 and 29's recipe (KL 0.04, append-scored reward, `title_section` target, 300 steps)
with `reward.length_floor_tokens=60 reward.length_floor_penalty=0.03`, two seeds, runs 28 and 29 as the paired base, a
smoke first (a new reward term). What to watch in the log: `reward/short_frac` and `completions/mean_length` (the floor
should pull the median rollout above 60 tokens within the first 100 steps), `reward/length_penalty` (the mean charge; the
reward and dev reward include it, so they are not comparable to runs 28 and 29's until `short_frac` is near zero), the KL.

## Reward checks (Nov 8, 2026, 5090): the title with the section passes as the reward target, the answer part alone fails

The gate of [evqa_tuning.md](evqa_tuning.md) steps 5 and 6 (Hector's rule of Nov 8: a pair goes to Sol only for a lever
whose reward passed an offline check against MRMR). Both checks ran on the 5090 in one `launch.sh` scope (`evqa_checks`,
about 45 min), with the pass criteria written in the tuning doc before they ran. Files:
`results/reward_check/evqa_targets.json` and `results/reward_check/Qwen3-Embedding-{0.6B,8B}.{whole,draft}.json`.

**The reward target** (`scripts/eval/evqa_target_check.py`). The training reward (0.6B, append mode) paid under three
targets for the E-VQA dev rewrites (256 questions, greedy, generated for this check) of the untrained 3B with the standard
and the `no_answer` prompt and of runs 20 to 27, whose MRMR knowledge scores in append mode are known (66.4 to 68.5), plus two
oracle rewrites: the gold short answer alone (what the collapsed policies learned to say) and the article title alone.
Each rewrite is also scored on E-VQA's own retrieval (the gold section among the dev split's 50,753 passages, 8B
retriever); the original query reaches nDCG@10 25.6 there, the untrained 3B's rewrite 30.6 appended / 26.8 replacing,
the policies 25.7 to 38.9 appended (runs 22 and 25 highest), the gold-answer oracle 39.7 / 9.2 and the title oracle 69.3 /
53.7: naming the article is worth 40 points on E-VQA retrieval, a one-sentence answer nothing in replace mode.

| target | Spearman across the 10 policies, reward vs MRMR knowledge (append) | vs E-VQA append nDCG | mean per-query rho with E-VQA retrieval | title oracle gain | gold-answer oracle gain |
|---|---:|---:|---:|---:|---:|
| `section` (every run so far) | +0.115 | +0.915 | 0.280 | +0.110 | +0.019 |
| `title` | -0.079 | +0.758 | 0.224 | +0.120 | -0.027 |
| `title_section` | **+0.152** | **+0.927** | 0.278 | **+0.187** | +0.019 |

`title_section` passes the three written criteria: the across-policy ordering against MRMR is positive and above the
section's (weakly for every target, since the ten policies span two points of MRMR knowledge, inside the noise floor),
the per-query agreement with E-VQA retrieval is the section's within noise (five policies above it, five below), and the
title oracle is paid ten times the gold-answer oracle against the section's 5.7 times: the target sharpens the pay for
naming the entity without changing what the reward sees. `title` alone fails: the ordering against MRMR turns negative
and the per-query agreement drops on nine of ten policies (the title is a few tokens, so the cosine gain is noisy).
**Queue rows 28 and 29 claimed** (`data.target=title_section` on run 24's recipe, two seeds).

**The answer part** (`reward_vs_mrmr.py --rewrite-part draft`, the drafted answer after the last "(3)" of the MRMR
rewrites we already have standing in for the `<answer>` text of the think_answer format, against the whole rewrites,
under the 0.6B and the 8B, knowledge and design). Coverage is the caveat: only the rewriters that kept the three-step
format have a draft on most queries (on knowledge, runs 6, 11 and 15 and 160 of the untrained 3B's 555; the
length-shaped and the E-VQA runs have none or a handful), so the comparison is restricted to rewriters with a draft on at
least half the queries, and the across-rewriter Spearman of the raw draft tables (+0.68 to +0.98) is meaningless, inflated by
rewriters with one to six drafts.

| embedder, subset | rewriters compared | mean per-query rho, whole | draft | across-rewriter Spearman, whole | draft | untrained 3B rho, whole | draft (n) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 8B, knowledge | 3 | 0.535 | 0.459 | +1.000 | +1.000 | 0.550 | 0.369 (160) |
| 8B, design | 8 | 0.579 | 0.528 | +0.595 | +0.571 | 0.606 | 0.510 (53) |
| 0.6B, knowledge | 3 | 0.357 | 0.343 | +1.000 | +1.000 | 0.395 | 0.251 (160) |
| 0.6B, design | 8 | 0.562 | 0.540 | +0.524 | +0.500 | 0.646 | 0.580 (53) |

Fails the written criterion: the answer part's per-query agreement with MRMR is below the whole rewrite's for every
rewriter with coverage on knowledge under the 8B (by 0.05 to 0.11) and for seven of eight on design (by 0.01 to 0.13),
and for nine of eleven under the 0.6B, and the across-rewriter ordering is equal (knowledge) or slightly below (design). What the
reward would see under the think_answer format agrees with MRMR less than what it sees now. The proxy is conservative:
the drafted answer is an answer, while the think_answer prompt asks for a restated query, so a trained policy's
`<answer>` could behave differently; but by the rule the lever has no offline evidence and **Queue rows 30 and 31 are
not claimed**. The code stays on the branch (`prompt.variant think_answer`, `reward.completion_part answer`,
`--rewrite-part`) for whoever wants to run it with Hector's go-ahead.

## Runs 26 and 27 (Nov 7 to 8, 2026, Sol, Hector, branch `training-data-merge`): the prompt without "(3) Draft an answer." on the KL-0.04 append-scored recipe, two seeds; the answers stay, one seed collapses anyway, replace mode falls below the floor

**The campaign.** Step 4 of [evqa_tuning.md](evqa_tuning.md), first half. Jobs 695617 (seed 0, 3 h 04 min) and 695618
(seed 1, 2 h 50 min), `configs/grpo_sol_evqa.yaml` with `--set grpo.beta=0.04 prompt.variant=no_answer`: run 24's recipe
with the rewrite prompt reduced to BRIGHT's steps (1) and (2) (`configs/index.yaml` `rewrite.prompt_variants.no_answer`),
in training and in evaluation (`03_eval_policy.sh` reads the variant from the run's resolved config; the code lever is
commit 63a2933, smoked as job 695616). `MMRQR_NO_EVAL=1`, no restarts. Both merged policies were pulled to the desktop
and scored there in both modes; every comparison is with the 5090 copies. The pair's own bar is the untrained 3B scored
with the same prompt on the 5090 (`results/rewrites/Qwen2.5-VL-3B-Instruct.no_answer`, 63.2 replace / 67.4 append); the
campaign's bar stays the untrained 3B with the standard prompt, 68.5 append / 64.4 replace. Theorem and traffic are
reported for confirmation only: the criterion is knowledge, with design as the do-no-harm check. Every job of the pair
(training, smoke, report jobs 711348 and 732917) billed `class_cse57669240fall2026`.

### Question

Runs 22 to 25 showed the append-scored reward pays nothing for a drafted answer, and the 3B's rollouts were answers
(30 to 84% one sentence). Does a prompt that asks only for steps (1) and (2), what the relevant documents should
contain, give rollouts the reward can pay for, and does append-mode knowledge then rise above 68.5?

### Result (MRMR nDCG@10 × 100, 8B retriever, all rows scored on the 5090)

Replace mode (the paper's setting):

| run | knowledge | theorem | negation | design | traffic | BM25 knowledge |
|---|---|---|---|---|---|---|
| 26 no-answer prompt, seed 0 | 59.1 | 49.4 | 10.8 | 17.9 | 48.9 | 44.5 |
| 27 no-answer prompt, seed 1 | 55.6 | 46.9 | 4.0 | 23.3 | 47.9 | 40.1 |
| 24 KL 0.04, seed 0 | 63.3 | 48.2 | 8.4 | 16.5 | 51.4 | 47.4 |
| 25 KL 0.04, seed 1 | 64.7 | 48.6 | 9.6 | 34.4 | 52.6 | 52.7 |
| 11 StackExchange, seed 1 (5090 copy) | 66.0 | 49.1 | 8.1 | 31.4 | 51.9 | 55.8 |
| untrained 3B, no-answer prompt (the pair's bar) | 63.2 | 48.7 | 6.7 | 24.8 | 49.8 | 50.3 |
| untrained 3B | 64.4 | 49.8 | 5.3 | 15.2 | 50.1 | 52.6 |

Under the 4B (replace, knowledge): run 26 57.7, run 27 53.8, runs 24 / 25 62.9 / 64.5, run 11's copy 66.3, the pair's
bar 62.9, the untrained 3B 64.1.

Append mode (original query + rewrite):

| run | knowledge | theorem | negation | design | traffic | BM25 knowledge |
|---|---|---|---|---|---|---|
| 26 no-answer prompt, seed 0 | 66.4 | 49.5 | 12.3 | 24.8 | 50.7 | 47.8 |
| 27 no-answer prompt, seed 1 | 67.1 | 47.5 | 11.9 | 30.9 | 49.6 | 42.1 |
| 24 KL 0.04, seed 0 | 67.8 | 48.2 | 11.7 | 17.1 | 53.0 | 48.8 |
| 25 KL 0.04, seed 1 | 68.1 | 48.3 | 11.5 | 30.9 | 56.1 | 52.6 |
| 11 StackExchange, seed 1 (5090 copy) | 68.2 | 48.7 | 11.3 | 29.2 | 54.0 | 56.2 |
| untrained 3B, no-answer prompt (the pair's bar) | 67.4 | 48.0 | 11.1 | 22.6 | 51.7 | 51.4 |
| untrained 3B | **68.5** | 48.2 | 11.1 | 13.3 | 53.8 | 54.2 |

Paired differences on knowledge (per-query bootstrap, 4,000 resamples, 95% CI, `scripts/eval/compare_runs.py`; "bar" is
the untrained 3B with the no-answer prompt):

| mode | 26 − 11 copy | 27 − 11 copy | 26 − bar | 27 − bar | 26 − 24 | 27 − 25 | seed noise 27 − 26 |
|---|---|---|---|---|---|---|---|
| replace | **-6.9** [-9.5, -4.4] | **-10.4** [-13.3, -7.5] | **-4.0** [-6.3, -1.7] | **-7.6** [-10.4, -4.6] | **-4.2** [-6.6, -1.8] | **-9.1** [-11.9, -6.3] | **-3.5** [-6.2, -0.9] |
| append | **-1.9** [-3.5, -0.3] | -1.1 [-2.7, +0.4] | -1.1 [-2.4, +0.4] | -0.3 [-1.9, +1.3] | -1.4 [-2.9, +0.1] | -1.0 [-2.6, +0.5] | +0.7 [-0.6, +2.1] |

Against the untrained 3B with the standard prompt: run 26 -5.2 [-7.8, -2.8] replace and **-2.1** [-3.6, -0.6] append;
run 27 -8.8 [-11.4, -6.1] and -1.4 [-2.9, +0.1].

Other subsets against run 11's copy (26, then 27): design replace **-13.5** [-21.4, -6.0], -8.1 [-16.5, -0.4], append
-4.4 [-10.2, +1.1], +1.6 [-4.5, +7.8]; theorem replace +0.3 [-1.3, +1.8], **-2.2** [-3.9, -0.6], append +0.7 [-0.7,
+2.1], -1.3 [-2.7, +0.1]; traffic replace -3.0 [-7.7, +1.5], -4.0 [-8.4, +0.5], append -3.3 [-8.2, +1.7], -4.4 [-8.9,
+0.1]; negation replace +2.7 [+0.0, +5.4], **-4.1** [-6.9, -1.5], append +1.0 [-0.8, +2.9], +0.6 [-1.4, +2.6]. Design
against the pair's bar: run 26 -6.9 [-13.8, -0.5] replace, +2.2 [-3.0, +7.3] append; run 27 -1.4 [-8.5, +5.3], +8.3
[+2.1, +14.4]. The two seeds differ in replace mode on knowledge (-3.5), theorem (-2.5 [-4.2, -0.9]) and negation (-6.8
[-10.2, -3.6]), in append mode on theorem (-2.0 [-3.3, -0.7]) and design (+6.1 [+1.0, +11.3]).

Read:
- **Knowledge: not a win, and the first pair under the replace floor.** Append mode 66.4 / 67.1: under the pair's own
  bar (67.4, inside its CI), under run 11's copy (run 26 outside the CI, -1.9) and under the untrained 68.5 (run 26
  outside, -2.1). Replace mode 59.1 / 55.6: 5 and 9 points under the floor, outside every CI, 4 and 9 under runs 24 and
  25. Dropping the answer step cost replace mode what the KL weight had recovered.
- **The loss is the short rewrites.** By rewrite length against run 11's copy in replace mode, run 26: 0–25 tokens
  (n=42) -11.6, 25–60 (n=167) -14.9, 60–150 (n=293) -3.9, over 150 (n=53) +5.3; run 27: 0–25 (n=357, most of them)
  -14.8, 25–60 (n=130) -3.2, 60–150 (n=61) -0.3. Against the pair's own bar run 26's buckets read -17.3, -7.0, -1.2,
  -0.2: what the policy changed in the long rewrites cost nothing, what it did to the short ones cost everything. In
  append mode every bucket of both runs is within 2 points of the bar except the rewrites under 25 tokens (-7.4 for run
  26, -0.1 for run 27), which is why append mode holds.
- **The seeds disagree in replace mode (-3.5) and agree in append mode (+0.7)**, because run 27 collapsed and run 26
  did not: on MRMR knowledge run 27 writes a median 20 tokens, 79% one sentence, 4% with the numbered steps; run 26 72
  tokens, 17% one sentence, 92% with the steps (the pair's bar 119, 3%, 83%; run 11's copy 189, 4%, 77%).
- **Design** 17.9 / 23.3 replace, 24.8 / 30.9 append: at the pair's bar and run 11's copy except run 26 in replace mode
  (-13.5). The prompt alone lifts the untrained model's design from 13.3 to 22.6 in append mode (24.8 in replace), so
  the pair's design against the standard untrained 3B (+11.5 / +17.6 in append mode) is the prompt, not the training.
- **Theorem and traffic (confirmation only).** Run 26 is inside run 11's CI on both in both modes. Run 27 loses theorem
  (-2.2) and negation (-4.1) in replace mode, the collapsed runs' signature (runs 20 to 23 lost 7 to 10 on theorem);
  traffic is inside the (wide) CI on both seeds.

### What the policy learned

The reward never turned positive on either seed, and the tether held only one of them (means over 50-step windows of
the trainer log, first → last):

| run | train reward, steps 1–50 → 251–300 | dev reward, step 50 → 300 | KL at the end (train / dev) | rollout length, steps 1–50 → 251–300 |
|---|---|---|---|---|
| 26 no-answer prompt, seed 0 | -0.034 → -0.017 | -0.021 → -0.009 | 0.050 (peak 0.087 at steps 151–200) / 0.050 | 82 → 70 tokens |
| 27 no-answer prompt, seed 1 | -0.030 → -0.011 | -0.024 → **+0.002** | **0.29** (0.16 at steps 201–250) / **0.51** | 88 → 28 tokens (15 at step 300) |
| 24 KL 0.04, seed 0 | -0.028 → -0.015 | -0.019 → -0.003 | 0.092 / 0.060 | 94 → 58 tokens |
| 25 KL 0.04, seed 1 | -0.031 → -0.009 | -0.022 → +0.002 | 0.069 / 0.075 | 113 → 82 tokens |

The reward in its two parts: the question alone sits at cosine 0.54–0.55 to its gold section in every window; with the
rewrite appended, run 26 sits at 0.511 → 0.527 (0.017 under the question at the end; dev 0.534 against 0.543), run 27
at 0.529 → 0.534 (0.011 under in the last window). Run 27's last dev evaluation is the one window of the campaign where
the appended rewrite matched the question (0.544 against 0.543, reward +0.002), with 17-token rewrites and a dev KL of
0.51, between run 22's (0.30) and run 23's (1.45): the KL weight that held runs 24 and 25 near the reference let seed 1
go by step 200 (train KL 0.16 in steps 201–250, 0.29 at the end). On theorem run 26 kept the long form (465 tokens,
99% with the steps, 10% cut at the cap; run 11's copy 764, 100%, 21%).

Examples (run 26's report, rendered on Sol, job 711348; the same four E-VQA dev questions as runs 20 to 25, greedy; the
"untrained" policy here is the untrained 3B under the no-answer prompt):
- "What does this reptile eat?": untrained, two steps that name the rattlesnake (-0.039); run 26 *"(1) The essential
  problem in the query is to identify what the reptile in the image eats. (2) To answer this question, I should look
  for relevant documents that discuss the diet of the reptile in the image."* (-0.013). Less wrong by saying less: no
  term the question did not already have.
- The two New Museum questions: on the first, the untrained policy answers despite the prompt, *"The museum in the image
  is the New Museum, located at 200 1st Avenue ... founded in 1987"* (+0.124), and run 26 answers too, *"The museum in
  the image is the New Museum, which was built in 1998."* (+0.128); on the second the untrained policy answers *"built
  in 2007"* (+0.115) and run 26 writes the two steps (+0.011). The steps earn a tenth of a guessed year.
- "Who designed the Semper Museum?": untrained *"... the Wikipedia page for the Semper Museum, which states that the
  museum was designed by Gottfried Semper."* (+0.243); run 26 *"The museum in question is the Semper Gallery, located
  in Dresden, Germany ... designed by the architect Gottfried Semper."* (**+0.345**). As in runs 24 and 25, the reward's
  only large payments are correct facts.
- Run 27 (its report, Sol job 732917, `results/grpo/3b_full_evqa_noans_b04_seed1/report.md`) answers all four in one
  sentence: *"This reptile eats mice."* (+0.020), *"The museum was built in 1979."* (+0.029), *"The museum was built in
  2007."* (+0.005), *"The museum is Semper Gallery."* (+0.257). The collapsed policy of runs 20 to 23 again, under a prompt
  that never asked for an answer.

### Why

- **Removing the step did not remove the answers, because the reward is what asks for them.** Under the no-answer
  prompt the untrained 3B still answers two of the four dev questions, and the steps-only text the prompt asks for is
  text *about* the question ("look for documents that discuss the diet of the reptile") with no term the question
  lacked, so appended to the question it sits further from the gold section than the question alone: a negative reward
  in every window of both runs, as in runs 24 and 25. The payments that remain are correct facts (Semper +0.345), so
  GRPO's direction is still the short answer; the KL weight 0.04 held seed 0, which learned shorter steps, and lost seed
  1 by step 200.
- **Replace mode pays for the steps.** A rewrite about the question, or a 20-token answer, replaces the question's
  terms; run 26's 209 knowledge rewrites under 60 tokens score 12 to 15 under run 11's copy, its 53 over 150 tokens 5
  above. The prompt variant also costs the untrained model 1.2 points of replace knowledge (63.2 against 64.4).
- **Four pairs, one picture.** Runs 20/21 (the rewrite-scored reward), 22/23 (append-scored), 24/25 (KL weight), 26/27
  (prompt): no E-VQA-trained run is above the untrained 3B in append mode (the best, run 25's 68.1, is 0.4 under 68.5
  and inside the CI), and every run that moved away from the untrained model moved down. The appended rewrite's cosine
  to the gold section is below the question's in every window of every run but run 27's last. The cause named in
  [evqa_analysis.md](evqa_analysis.md) section 6 stands after every lever on the list but the `<think>` → `<answer>`
  format: the gold section is answer-bearing by construction and the reward pays the sentence's form; for a 3B that
  rarely knows the entity, the achievable gain under this reward is zero or negative.

### Next

- **The campaign pauses here for Hector's decision; no Queue row is claimed.** The list's remaining item, `<think>` →
  `<answer>` tags with only the answer part embedded, changes what the reward sees but not the target: an answer-only
  query is what runs 20 to 25's collapsed policies already produced, and those held 67 to 68 in append mode and lost 2
  to 9 in replace mode. The code lever is about half a day (tag parsing in `reward.py` and `rewrites.py`, a format
  term, a smoke) for a pair the evidence says lands where runs 22 to 27 did. The options put to Hector:
  (a) run it anyway, as the last item of the list; (b) change the target, the one untested idea with a mechanism: the
  gold id carries the Wikipedia title (`WikiWeb_<title>_<n>`), so a reward toward the title, or title plus lead
  sentence, pays for naming the entity, which is what retrieval on these questions needs, without the section's
  answer-shape incentive (a `data.target` option, re-embedded targets, a smoke; by the project's rule a reward is
  tested offline against MRMR before a run trains on it, so a day of work before the pair); (c) close the E-VQA line
  with this section as its result and return the 3B effort to the StackExchange-side levers.
- Reports: run 26's rendered on Sol (job 711348, 14 min), run 27's (job 732917) copied after the pair's commit.
- **Hector's decision (Nov 8, 2026, ~12:50 MST): both (a) and (b), then the branch merges to `main`.** Order: (b) first,
  its offline check being the gate the Nov 8 rule requires. Both code levers landed the same day with their checks and
  pass criteria written before either check runs ([evqa_tuning.md](evqa_tuning.md) steps 5 and 6: `data.target` with
  `scripts/eval/evqa_target_check.py`; `prompt.variant think_answer` plus `reward.completion_part answer` with
  `reward_vs_mrmr.py --rewrite-part draft`). Queue rows are claimed only for a lever whose check passed; the checks wait
  for the desktop.
- **Checks run Nov 8, 2026, ~15:50 MST** ("Reward checks (Nov 8, 2026)" above): (b) passes with `title_section`
  (the title alone fails), Queue rows 28 and 29 claimed; (a) fails on per-query agreement under both embedders, no
  Queue row. Runs 28 and 29 scored Nov 9, 2026 ("Runs 28 and 29" above): at the untrained 3B in append mode on both
  seeds (68.4), inside the replace floor's CI; not a win, the campaign closes.

## Runs 24 and 25 (Nov 7, 2026, Sol, Hector, branch `training-data-merge`): the KL weight at 0.04 on the append-scored reward, two seeds; the drift stops, replace mode recovers, append mode does not move

**The campaign.** Step 3 of [evqa_tuning.md](evqa_tuning.md). Jobs 681953 (seed 0, 3 h 02 min) and 681954 (seed 1,
2 h 59 min), `configs/grpo_sol_evqa.yaml` (run 22's recipe: run 6's on E-VQA with the append-scored reward) with
`--set grpo.beta=0.04`, five times run 6's 0.008; `MMRQR_NO_EVAL=1`, no restarts, no new smoke (the same job kind as
runs 22 and 23). Both merged policies were pulled to the desktop and scored there in both modes; every comparison is
with the 5090 copies (`results/grpo/<run>_5090/`), as for runs 22 and 23. Theorem and traffic are reported for
confirmation only: the criterion is knowledge, with design as the do-no-harm check.

### Question

Runs 22 and 23 drifted to KL 0.4–0.6 (dev KL up to 1.45) while their rollouts shrank to one-sentence answers, and
the one run that held the untrained append score, run 11, stayed at KL 0.01. Does a KL weight that holds the policy
near the reference stop the collapse, and does the append-scored reward then find rewrites that add to the question?

### Result (MRMR nDCG@10 × 100, 8B retriever, all rows scored on the 5090)

Replace mode (the paper's setting):

| run | knowledge | theorem | negation | design | traffic | BM25 knowledge |
|---|---|---|---|---|---|---|
| 24 KL 0.04, seed 0 | 63.3 | 48.2 | 8.4 | 16.5 | 51.4 | 47.4 |
| 25 KL 0.04, seed 1 | 64.7 | 48.6 | 9.6 | 34.4 | 52.6 | 52.7 |
| 22 KL 0.008, seed 0 | 62.8 | 42.1 | 5.6 | 42.0 | 40.3 | 48.3 |
| 23 KL 0.008, seed 1 | 57.3 | 38.8 | 2.4 | 45.2 | 34.0 | 46.4 |
| 11 StackExchange, seed 1 (5090 copy) | **66.0** | 49.1 | 8.1 | 31.4 | 51.9 | 55.8 |
| untrained 3B | 64.4 | 49.8 | 5.3 | 15.2 | 50.1 | 52.6 |

Append mode (original query + rewrite):

| run | knowledge | theorem | negation | design | traffic | BM25 knowledge |
|---|---|---|---|---|---|---|
| 24 KL 0.04, seed 0 | 67.8 | 48.2 | 11.7 | 17.1 | 53.0 | 48.8 |
| 25 KL 0.04, seed 1 | 68.1 | 48.3 | 11.5 | 30.9 | 56.1 | 52.6 |
| 22 KL 0.008, seed 0 | 68.0 | 47.5 | 10.4 | 52.2 | 49.3 | 44.4 |
| 23 KL 0.008, seed 1 | 67.1 | 48.1 | 10.4 | **63.3** | 48.9 | 43.2 |
| 11 StackExchange, seed 1 (5090 copy) | 68.2 | 48.7 | 11.3 | 29.2 | 54.0 | 56.2 |
| untrained 3B | **68.5** | 48.2 | 11.1 | 13.3 | 53.8 | 54.2 |

Paired differences on knowledge (per-query bootstrap, 4,000 resamples, 95% CI, `scripts/eval/compare_runs.py`):

| mode | 24 − 11 copy | 25 − 11 copy | 24 − 22 | 24 − 23 | 25 − 22 | 25 − 23 | seed noise 25 − 24 |
|---|---|---|---|---|---|---|---|
| replace | **-2.7** [-4.9, -0.5] | -1.3 [-3.3, +0.7] | +0.5 [-2.2, +3.1] | **+6.0** [+3.3, +8.6] | +1.8 [-0.8, +4.3] | **+7.3** [+4.6, +10.0] | +1.3 [-0.6, +3.3] |
| append | -0.4 [-2.0, +1.2] | -0.1 [-1.5, +1.3] | -0.2 [-1.6, +1.3] | +0.7 [-0.8, +2.2] | +0.2 [-1.4, +1.7] | +1.1 [-0.5, +2.6] | +0.3 [-1.1, +1.9] |

Other subsets against run 11's copy (24, then 25): design replace **-14.9** [-21.5, -8.8], +2.9 [-4.9, +10.5], append
**-12.2** [-19.3, -6.0], +1.7 [-3.8, +7.1]; theorem replace -0.9 [-2.3, +0.5], -0.5 [-2.0, +1.0], append -0.5 [-1.6,
+0.6], -0.5 [-1.8, +0.9]; traffic replace -0.6 [-4.6, +3.3], +0.6 [-4.4, +6.1], append -1.0 [-4.8, +2.8], +2.1 [-3.0,
+7.8]; negation replace +0.3, +1.5, append +0.5, +0.2 (all inside). Design against runs 22 and 23 in append mode: run
24 -35.1 [-43.6, -26.8] and -46.2 [-54.6, -37.8], run 25 -21.3 [-29.1, -13.6] and -32.4 [-40.3, -25.1]; the two seeds
differ on design by +17.8 [+10.4, +25.2] (replace) and +13.8 [+7.1, +20.7] (append), on nothing else.

Read:
- **Knowledge: not a win.** Append mode did not move: 67.8 / 68.1, inside the CI of run 11's copy (68.2) and of runs
  22 and 23, under the untrained 3B's 68.5. Replace mode recovered: 63.3 / 64.7 against 62.8 / 57.3, seed 1 at the
  untrained model's 64.4 and inside run 11's CI, seed 0 still 2.7 under run 11's copy and 1.1 under the untrained
  model. The pair is the untrained model with a little lost: in replace mode run 24's 151 knowledge rewrites under
  25 tokens score 6.7 under run 11's copy and its 99 rewrites over 150 tokens 2.1 above; in append mode every
  length bucket is within ±1.
- **The seeds agree.** 25 − 24 is inside the noise on knowledge in both modes (+1.3, +0.3) and on theorem, negation
  and traffic; they differ only on design (+17.8 / +13.8), seed-noisy in every run of the project.
- **Design's append jump of runs 22 and 23 is gone**: 17.1 / 30.9 against 52.2 / 63.3; seed 0 is back at the
  untrained level (15.2 / 13.3), seed 1 at run 11's (31.4 / 29.2). The jump was the collapse: a 16-token rewrite
  appended to the question leaves the question's terms as the query, and design is scored by terms. Held near the
  reference, the policy keeps the long design rewrites (run 24: median 484 tokens, 97% with the numbered steps; run
  11's copy 561, 100%) and with them design's usual losses.
- **Theorem and traffic (confirmation only)**: inside the CI of run 11's copy in both modes on both seeds, the first
  E-VQA runs for which that holds (runs 20–23 lost 7–10 points of theorem in replace mode). The collapse had been
  their cause too.

### What the policy learned

The tether held, the reward never turned positive (means over 50-step windows of the trainer log, first → last):

| run | train reward, steps 1–50 → 251–300 | dev reward, step 50 → 300 | KL at the end (train / dev) | rollout length, steps 1–50 → 251–300 |
|---|---|---|---|---|
| 24 KL 0.04, seed 0 | -0.028 → -0.015 | -0.019 → -0.003 | 0.092 / 0.060 | 94 → 58 tokens |
| 25 KL 0.04, seed 1 | -0.031 → -0.009 | -0.022 → **+0.002** | 0.069 (peak 0.118 at steps 201–250) / 0.075 | 113 → 82 tokens |
| 22 KL 0.008, seed 0 | -0.027 → -0.002 | -0.003 → +0.019 | 0.59 / 0.30 | 92 → 31 tokens |
| 23 KL 0.008, seed 1 | -0.024 → +0.002 | -0.012 → +0.009 | 0.44 / 1.45 | 92 → 14 tokens |
| 11 StackExchange, rewrite reward | -0.065 → -0.047 | -0.053 → -0.048 | 0.009 / – | 382 → 412 tokens |

The reward in its two parts (`reward/base_cos`, `reward/rewrite_cos` in the trainer logs): the question alone sits at
cosine 0.54–0.55 to its gold section on every E-VQA run and in every window; with the rewrite appended it sits
**below** that, all run, on both seeds: run 24 from 0.516 to 0.528 at the end (0.016 under the question), run 25
from 0.528 to 0.536 (0.009 under). Runs 22 and 23 closed the same gap to ±0.002 by writing almost nothing (the empty
rewrite, which scores exactly 0, stayed under 0.3% of rollouts in every run). Run 11 on StackExchange (rewrite
scoring) was also under its question all run (0.540 → 0.572 against 0.605 → 0.619), but closed the gap by 0.02
while its rewrites grew. Here the reward mean is negative in every 50-step window of both runs (-0.031 to -0.009,
std 0.04–0.05), so the advantage inside a group of 16 rollouts still says "the rewrite that hurt least", now with a
penalty for leaving the reference; the result is a policy that stays near the untrained one and writes somewhat
less.

On MRMR knowledge (median tokens; share one sentence; share that kept the prompt's numbered steps): run 24 **67**,
32%, 10%; run 25 **105**, 30%, 31%; runs 22 / 23 23 / 16, 58% / 84%, 0%; run 11's copy 189, 4%, 77%. On theorem
both kept the long form (642 / 750 tokens, 83% / 95% with the steps, 16% / 21% cut at the cap; run 11's copy 764,
100%, 21%).

Examples (the reports, rendered on Sol, job 694416, 26 min; E-VQA dev, greedy; the same four questions as runs 20–23;
the untrained policy writes 150 words of numbered steps on each):
- "What does this reptile eat?": run 24 *"This reptile is a rattlesnake. Rattlesnakes eat small mammals, birds, and
  reptiles."* (+0.012 against the untrained −0.001); run 25 three sentences on the same diet (−0.011). Two sentences
  now, still an answer.
- The two New Museum questions: run 24 *"built in 1993"* (+0.131) and *"built in 2007"* (+0.004), run 25 *"1979"*
  (+0.036) and *"2015"* (−0.014); the untrained policy's "founded in 1987" paragraphs earn +0.118 and +0.102. Four
  runs, eight guessed years, none agreeing: the reward pays the sentence's shape, not its fact.
- "Who designed the Semper Museum?": run 24 *"The museum in question is the Semper Gallery, located in Dresden,
  Germany. The Semper Gallery was designed by Gottfried Semper, a renowned German architect."* (**+0.368**, the
  highest reward of any example in the campaign; untrained +0.241); run 25 the same two facts in two sentences
  (+0.303). When the policy knows the fact, a short right answer is what the reward wants; the policy rarely knows it.

### Why

- **The tether did its job and nothing more.** KL 0.07–0.09 (dev 0.06–0.08) against 0.4–0.6 (dev 0.8–1.45), no
  collapse, replace mode back at the untrained level, theorem, traffic and negation unchanged. What a KL weight cannot
  do is create a positive reward: the 3B's appended rewrites lower the cosine to the gold section in every window of
  both runs, so GRPO's only direction is "hurt less", and with the reference close by "hurt less" is "stay the
  untrained model". Two pairs now agree: under the append-scored reward on E-VQA the achievable gain for this policy
  is about zero, with or without the drift.
- **What the rewrites contain is the remaining visible cause.** The examples of runs 22 and 23 and the rewrite stats
  here (30% one sentence, 10–31% kept the steps) say the policy's text is a drafted answer, the prompt's step (3). A
  guessed answer appended to the question (contradictory years, a diet) moves the embedding away from the section;
  steps (1) and (2), what the relevant documents should contain, are the part append mode could pay for. The prompt
  is also the one setting of run 6's recipe not yet changed for E-VQA ([evqa_tuning.md](evqa_tuning.md) step 4).

### Next

- **The prompt without "(3) Draft an answer.", in training and evaluation** (Queue rows 26, 27,
  `3b_full_evqa_noans_b04[_seed1]`; the KL weight 0.04 and the append-scored reward stay). It needs a small code lever
  first: a `prompt.variant` key in the GRPO config, read by the trainer, the report and `01_prompted_vlm.py`, and
  recorded in the run's resolved config so `03_eval_policy.sh` scores the policy with the prompt it trained on; then a
  smoke run. The pair's own bar is the untrained 3B scored with the same prompt in both modes on the 5090 (the
  campaign's bar, 68.5, is the untrained 3B with the standard prompt); success is knowledge above both in append mode
  outside the paired CI on both seeds, and not below 64.4 in replace mode.
- The reports for runs 24 and 25 were rendered on Sol (job 694416, 26 min; `04_report_run.py` needs the E-VQA dev set).

## Runs 22 and 23 (Nov 7, 2026, Sol, Hector, branch `training-data-merge`): the append-scored reward on E-VQA, two seeds; the collapse happens anyway, append mode holds the untrained score, design jumps

**The campaign.** [evqa_tuning.md](evqa_tuning.md) is the handover: optimize run 6's recipe for Sai's E-VQA set, with
the untrained 3B in append mode (knowledge 68.5, 8B) as the bar to beat and its replace score (64.4) as the floor.
Step 2 of its order is this pair. Jobs 673857 (seed 0, sg041, 2 h 53 min) and 673858 (seed 1, sg001, 2 h 37 min),
`configs/grpo_sol_evqa.yaml` = run 20's recipe with `reward.score=append` (the reward embeds "question + rewrite" and
pays its cosine gain over the question alone), `MMRQR_NO_EVAL=1`, no restarts, a smoke run first (job 673803).

**Scored on the 5090, not on Sol.** Both runs' merged policies were pulled to the desktop and scored there in both
modes (`03_eval_policy.sh`). The two cards decode differently: run 11 scores 67.5 / 69.3 (replace / append) on the
A100 and 66.0 / 68.2 on the 5090, more than the 1-point floor, so every comparison here is with the Sol runs'
**5090 copies** (`results/grpo/<run>_5090/`, runs 6, 11, 13, 20, 21, committed Nov 7). The untrained 3B's rows were
always scored on the 5090. Theorem and traffic are reported for confirmation only: the campaign's criterion is
knowledge, with design as the do-no-harm check.

### Question

Runs 20 and 21 learned one-sentence answers because the reward (cosine of the rewrite alone to the gold section) pays
a sentence that restates the section. Scoring the reward in append mode pays only what the rewrite *adds* to the
question, so an answer that drops the question's terms earns nothing extra and an empty rewrite scores exactly 0.
Does that stop the collapse, and does the policy then beat the untrained model where it is strongest (append, 68.5)?

### Result (MRMR nDCG@10 × 100, 8B retriever, all rows scored on the 5090)

Replace mode (the paper's setting):

| run | knowledge | theorem | negation | design | traffic | BM25 knowledge |
|---|---|---|---|---|---|---|
| 22 append reward, seed 0 | 62.8 | 42.1 | 5.6 | 42.0 | 40.3 | 48.3 |
| 23 append reward, seed 1 | 57.3 | 38.8 | 2.4 | 45.2 | 34.0 | 46.4 |
| 20 rewrite reward, seed 0 (5090 copy) | 59.7 | 46.0 | 7.7 | 54.3 | 45.8 | 46.6 |
| 21 rewrite reward, seed 1 (5090 copy) | 62.7 | 48.2 | 8.0 | 38.1 | 47.8 | 49.2 |
| 11 StackExchange, seed 1 (5090 copy) | **66.0** | 49.1 | 8.1 | 31.4 | 51.9 | 55.8 |
| untrained 3B | 64.4 | 49.8 | 5.3 | 15.2 | 50.1 | 52.6 |

Append mode (original query + rewrite):

| run | knowledge | theorem | negation | design | traffic | BM25 knowledge |
|---|---|---|---|---|---|---|
| 22 append reward, seed 0 | 68.0 | 47.5 | 10.4 | 52.2 | 49.3 | 44.4 |
| 23 append reward, seed 1 | 67.1 | 48.1 | 10.4 | **63.3** | 48.9 | 43.2 |
| 20 rewrite reward, seed 0 (5090 copy) | 66.4 | 49.3 | 11.5 | 60.3 | 49.4 | 43.1 |
| 21 rewrite reward, seed 1 (5090 copy) | 67.5 | 48.8 | 11.9 | 40.3 | 51.5 | 44.2 |
| 11 StackExchange, seed 1 (5090 copy) | 68.2 | 48.7 | 11.3 | 29.2 | 54.0 | 56.2 |
| untrained 3B | **68.5** | 48.2 | 11.1 | 13.3 | 53.8 | 54.2 |

Paired differences on knowledge (per-query bootstrap, 4,000 resamples, 95% CI, `scripts/eval/compare_runs.py`):

| mode | 22 − 11 copy | 23 − 11 copy | 22 − 20 copy | 22 − 21 copy | 23 − 20 copy | 23 − 21 copy | seed noise 23 − 22 |
|---|---|---|---|---|---|---|---|
| replace | **-3.2** [-5.7, -0.6] | **-8.7** [-11.4, -5.9] | +3.2 [+0.7, +5.9] | +0.2 [-2.2, +2.5] | -2.3 [-4.7, +0.1] | **-5.3** [-7.6, -2.9] | -5.5 [-7.9, -3.1] |
| append | -0.3 [-1.7, +1.1] | -1.2 [-2.7, +0.3] | +1.5 [+0.3, +2.8] | +0.4 [-0.9, +1.7] | +0.6 [-0.5, +1.8] | -0.5 [-1.7, +0.8] | -0.9 [-2.2, +0.3] |

Other subsets against run 11's copy (22, then 23): design replace +10.6 [+2.5, +18.7], +13.8 [+5.7, +22.4]; design
append **+23.0** [+15.6, +31.0], **+34.1** [+26.4, +42.1]; theorem replace -7.0 [-9.1, -5.0], -10.3 [-12.7, -7.9],
append -1.3 [-2.7, +0.1], -0.6 [-2.0, +0.8]; traffic replace -11.6 [-20.1, -3.5], -17.9 [-26.3, -9.9], append -4.7
[-11.0, +1.8], -5.1 [-11.1, +1.1]; negation replace -2.5 [-5.4, +0.2], -5.7 [-8.6, -3.1], append -0.9, -0.8 (inside).

Read:
- **Knowledge: not a win.** In append mode both seeds sit inside the CI of run 11's copy (68.2) and under the untrained
  3B (68.5): the policy neither helps nor hurts once the question is kept. In replace mode both are below run 11's
  copy and below the untrained model's 64.4, seed 1 by a lot (57.3); against runs 20 and 21 the sign flips with the
  seed, so the append-scored reward did not change what the policy learned in replace mode either.
- **The two seeds differ by 5.5 points in replace mode** (-5.5 [-7.9, -3.1]), more than runs 20 and 21 did (3.0):
  how far the one-sentence collapse goes is seed-dependent, and replace mode measures the collapse.
- **Design: the highest numbers of the project in append mode** (52.2 / 63.3 against run 11's 29.2 and the untrained
  3B's 13.3; the no-rewrite ceiling is 71.3), beyond the seed noise on both seeds. Mechanically: in append mode a
  short rewrite leaves the question's terms in the query, and design is decided by terms. Not a knowledge win, and
  not what the reward was meant to buy.
- Theorem and traffic (confirmation only): inside the CI in append mode, below in replace mode, as for every short
  rewriter.

### What the policy learned

The same collapse as runs 20 and 21, a little slower, with a larger drift:

| run | train reward, step 1 → 300 | dev reward, step 50 → 300 | KL at the end (train / dev) | rollout length, steps 1–50 → 251–300 |
|---|---|---|---|---|
| 22 seed 0 | -0.021 → -0.007 | -0.003 → **+0.019** | 0.59 / 0.30 | 92 → 31 tokens (min 8) |
| 23 seed 1 | -0.043 → -0.010 | -0.012 → **+0.009** | 0.44 / **1.45** | 92 → 14 tokens (min 7); one KL spike to 51.9 at steps 151–200 |
| 20 (rewrite reward) | -0.098 → -0.036 | -0.022 → +0.021 | 0.45 | 14 tokens at the end |
| 11 (StackExchange) | -0.015 → -0.079 | -0.053 → -0.048 | 0.010 | 364 tokens at the end |

(E-VQA dev rewards are on the 256 E-VQA dev questions and, for runs 22–23, in append scoring: smaller by construction.)

Examples (the reports, E-VQA dev, greedy; the same four questions as runs 20 and 21):
- "What does this reptile eat?": untrained, 150 words of numbered steps (reward −0.001); run 22 *"This reptile eats small
  mammals, birds, lizards, and snakes."* (+0.049); run 23 *"This reptile eats small mammals, birds, and other snakes."* (+0.044).
- The two New Museum questions: run 22 *"The New Art Museum was built in 2004."* and *"The New Museum was built in 2007."*;
  run 23 *"... built in 1987."* and *"... built in 2007."*: the same contradictory years runs 20 and 21 wrote, all paid
  (+0.12 to +0.16). Append scoring did not change what the reward pays for.
- "Who designed the Semper Museum?": run 23 answered *"Semper Gallery"*, two words, for +0.246, a shade above the
  untrained policy's two sentences (+0.242): under append scoring a name alone is worth as much as a sentence.

On MRMR knowledge (median tokens; share one sentence; share that kept the prompt's numbered steps): run 22 **23**,
58%, 0%; run 23 **16**, 84%, 0%; runs 20 / 21 copies 17 / 19, 91% / 86%, 0% / 1%; run 11's copy 189, 4%, 77%.
Run 22 kept longer rewrites on theorem (median 130) and design (48); run 23 collapsed everywhere (9–26 tokens).

The reward, in numbers: the per-step mean gain stayed within ±0.03 of zero all run (reward_std 0.03–0.08), the
weakest signal of any run. In append mode the empty rewrite scores 0 and most rewrites score below it (adding a
guessed sentence moves the embedding away from the section more often than toward it), so inside each group of 16
rollouts the shortest rewrites carry the positive advantage. The KL penalty at 0.008 did not hold that back: dev KL
climbed to 0.82 (seed 0, step 250) and 1.45 (seed 1, step 300), 40 to 140 times run 11's.

### Why

- **Append scoring removes the payment for an answer but does not pay for anything else.** A rewrite that adds the
  right retrieval terms would gain, but the 3B's rollouts rarely produce one, so the advantage signal is "shorter is
  safer" and the policy drifts there. The reward is right about the eval mode and wrong about what it can see.
- **The drift is the cause the eval can measure**: KL 0.4–1.5 against 0.01 for the one run that held the untrained
  score (run 11). The untrained 3B already scores 68.5 in append mode; a policy that stays near it keeps that, a
  policy that drifts to one-sentence answers keeps it in append mode (the question carries the score) and loses it in
  replace mode.

### Next

- **KL weight 0.04, two seeds (Queue rows 24, 25; [evqa_tuning.md](evqa_tuning.md) step 3)**: the one setting that
  targets the drift directly, config-only. Expected: KL held near 0.1, longer rewrites, append-mode knowledge at or
  just above the untrained 68.5; if it lands exactly at 68.5 the recipe cannot beat the untrained model on E-VQA and the
  lever moves to the prompt (step 4: drop "(3) Draft an answer." in training and evaluation, which also moves the bar).
- The reports (`results/grpo/3b_full_evqa_append{,_seed1}/report.md`) were rendered on Sol (job 681797, 15 min),
  because `04_report_run.py` reads the run's resolved config, whose `paths.train_data` is the Sol copy of E-VQA.

## Runs 11, 20 and 21 (Nov 4 to 5, 2026, Sol, Sai, branch `training-data`): the E-VQA training set against run 6, two seeds each; knowledge falls, the policy learns to answer

**Numbering** (also in the note under the first table): run 11 is Queue row 11, run 6's second seed; runs 20 and 21
are the two E-VQA seeds. Runs 16–19 (`main`, `vgpo-review`) were merged into this branch Nov 7, 2026.

**The full analysis** (per-category breakdown, loss by rewrite length, the task-line effect, threats to validity, next
experiments) is in [evqa_analysis.md](evqa_analysis.md); its numbers come from `scripts/eval/compare_runs.py`.

### Question

Run 15 concluded that StackExchange accepted answers, as the reward's target, teach the policy to commit to a short
answer, and that MRMR wants reference documents instead. So: keep run 6's recipe and change only the data, to E-VQA
from M2KR, whose target per question is the Wikipedia section the question was written from
([training_set.md](training_set.md), "E-VQA training set"). Two seeds per side,
because runs 16 and 17 showed a seed alone can move knowledge by ~4 points.

| run | data | seed | job | training | eval job |
|---|---|---|---|---|---|
| 6 `3b_full` | StackExchange | 0 | 66510556 | 4 h 40 min | 66545109 |
| 11 `3b_full_seed1` | StackExchange | 1 | 511556 | 5 h 20 min | 525239 (34 min) |
| 20 `3b_full_evqa` | E-VQA | 0 | 511444 | 2 h 32 min | 519211 (24 min) |
| 21 `3b_full_evqa_seed1` | E-VQA | 1 | 511521 | 3 h 0 min | 520482 (30 min) |

All on one A100, 300 steps, `configs/grpo_sol.yaml` with `reward.length_penalty=0 grpo.mask_truncated_completions=true`
(run 6's recipe; the Sol config gained run 3's shaping after run 6). No restarts. A smoke run of the E-VQA data came
first (Nov 4, 64 questions, 3 steps): 0 uncaptioned images, mean base cos 0.546, reward_std > 0 in every group.

### Result (MRMR nDCG@10 × 100, 8B retriever, rewrite replacing the query)

| run | knowledge | theorem | negation | design | traffic | BM25 knowledge |
|---|---|---|---|---|---|---|
| 6 StackExchange, seed 0 | **67.7** | 48.5 | 7.0 | 41.5 | 48.7 | 58.6 |
| 11 StackExchange, seed 1 | **67.5** | 47.9 | 7.9 | 32.0 | 50.9 | 57.4 |
| 20 E-VQA, seed 0 | 60.0 | 46.4 | 7.5 | 53.5 | 41.3 | 46.5 |
| 21 E-VQA, seed 1 | 62.6 | 48.7 | 7.1 | 38.4 | 50.9 | 49.2 |
| untrained 3B | 64.4 | | | 15.2 | | |
| no rewrite | 63.4 | | | 71.3 | | |

Paired differences (E-VQA − StackExchange; per-query bootstrap, 4,000 resamples, 95% CI; from the committed
per-query `metrics.json` with `scripts/eval/compare_runs.py`, seed 0):

| subset | 20 − 6 | 21 − 6 | 20 − 11 | 21 − 11 | seed noise SE (11 − 6) | seed noise E-VQA (21 − 20) |
|---|---|---|---|---|---|---|
| knowledge | **-7.7** [-10.3, -5.2] | **-5.1** [-7.4, -2.9] | **-7.5** [-10.2, -5.0] | **-4.9** [-7.4, -2.5] | -0.2 [-2.0, +1.5] | +2.6 [+0.6, +4.6] |
| theorem | -2.1 [-4.1, -0.3] | +0.2 [-1.5, +1.9] | -1.5 [-3.3, +0.3] | +0.9 [-0.8, +2.5] | -0.6 [-1.9, +0.7] | +2.4 [+0.5, +4.2] |
| design | +12.0 [+4.8, +19.4] | -3.0 [-12.0, +5.8] | +21.5 [+14.7, +28.4] | +6.4 [-2.0, +14.6] | -9.5 [-16.5, -2.4] | -15.0 [-25.0, -5.6] |
| traffic | -7.4 [-14.2, -0.6] | +2.2 [-4.6, +9.1] | -9.6 [-17.7, -1.4] | -0.1 [-5.3, +5.8] | +2.2 [-3.7, +8.1] | +9.5 [+2.0, +17.2] |

Read:
- **Knowledge: E-VQA is worse, in all four pairings, every CI below zero**, by more than either side's seed noise;
  both E-VQA runs are also below the untrained model (64.4) and below no rewrite (63.4). On the 555 knowledge
  queries, run 20 vs run 11: worse on 180, better on 113, tied on 262.
- **Theorem, traffic: no consistent difference**: the sign flips with the seed.
- **Design: decided by the seed, not the data**: each side's two seeds differ by 9.5 (SE) and 15.0 (E-VQA) points.
  No conclusion about design is possible from two seeds.
- **Run 6's recipe reproduces on knowledge** (67.7 vs 67.5, -0.2 [-2.0, +1.5]): the first trained result in the
  project to hold on a second seed (run 3's LoRA recipe did not, runs 16–17).

### What the policy learned

The E-VQA reward rose, as no StackExchange run's did, and the rewrites collapsed to one sentence:

| run | train reward, step 1 → 300 | dev reward, step 50 → 300 | final KL | rollout length at the end |
|---|---|---|---|---|
| 11 StackExchange, seed 1 | -0.015 → -0.079 | -0.053 → -0.048 | 0.010 | 364 tokens (28% cut at 500) |
| 20 E-VQA, seed 0 | -0.098 → -0.036 | -0.022 → **+0.021** | 0.45 | **14 tokens** |
| 21 E-VQA, seed 1 | -0.091 → -0.020 | -0.038 → **+0.017** | 0.40 | **11 tokens** |

(The dev rewards of runs 20–21 are on 256 E-VQA questions, run 11's on StackExchange; not comparable across data.)

Median rewrite length on MRMR (tokens; share cut at 1,024 tokens):

| run | knowledge | theorem | negation | design | traffic |
|---|---|---|---|---|---|
| 11 StackExchange, seed 1 | 189 (1%) | 746 (22%) | 97 (0%) | 554 (0%) | 180 (0%) |
| 20 E-VQA, seed 0 | **17** (0%) | 172 (7%) | 22 (0%) | 58 (0%) | 30 (0%) |
| 21 E-VQA, seed 1 | **19** (0%) | 513 (9%) | 54 (0%) | 222 (0%) | 44 (0%) |

Examples (run 20's report, E-VQA dev, greedy):
- "What does this reptile eat?": untrained, three numbered steps, 150 words; trained: *"This snake eats small mammals,
  birds, and reptiles."* (reward −0.003 → +0.103)
- two dev questions about the same museum: *"The New Museum was built in 1987."* (reward +0.29) and *"The New Museum
  was built in 2007."* (+0.27): contradictory years, both paid. The reward pays a sentence's form and closeness to the
  section, not whether the stated fact is right.

On MRMR knowledge, the two biggest losses of run 20 against run 11 (nDCG 1.00 → 0.00 each):
- Agriculture: run 11 kept the problem ("the bacterial streaming test … for diagnosing bacterial wilt … suspending a
  cut stem in water…"); run 20: *"It takes a few days to observe the effect when using the 'Bacterial streaming
  test'."*
- Art: run 20: *"This painting is based on the eighth story of 'The Divine Comedy.'"*: a confident one-line guess
  with none of the question's details.

### Why

- **On E-VQA, a reference-document target is an answer target.** Most E-VQA questions were generated by inverting a
  sentence of the gold section ("giant hogweed is phototoxic" → "Is this plant poisonous?"), so the rewrite closest to
  the section is that sentence restated: the answer. The sections are short (median 121 words), so the answer
  sentence dominates their embedding.
- **The prompt asks for it too:** BRIGHT's step "(3) Draft an answer." The policy kept step 3 and dropped steps 1–2.
- **On MRMR the one-sentence answer replaces the query** (replace mode): the question's own terms are gone and a
  guessed answer stands in for them. Knowledge, where documents are found by the question's content, falls most.
- Run 15's diagnosis ("the policy learned to commit to a short answer") holds, more strongly: the problem is a reward
  that measures closeness to an answer-bearing text, whatever the dataset calls its target.

### Next

- **Re-score runs 20 and 21 in append mode** (original query + rewrite), no training: tests whether the answer adds
  anything once the question's terms are kept. **Done Nov 6 (job 533652):** knowledge
  8B in append mode is 66.9 / 67.7 for E-VQA, 69.3 for run 11, against 68.5 for the untrained 3B in append mode and
  63.6 with no rewrite. Keeping the question recovers most of E-VQA's loss (+7.0 / +5.1); no trained run beats the
  untrained 3B in append mode beyond chance. Details: [evqa_analysis.md](evqa_analysis.md) section 9.
- **Separate thinking from the query** (`<think>` → `<answer>`, ablation 5.3) and/or **drop "Draft an answer."** (5.1).
- **A rank reward over hard negatives** (ablation 3.1): a vague "the tumor is a type of cancer" ranks badly against
  100 competing passages, which a cosine to one passage cannot see.
- **Skip InfoSeek:** same question-from-sentence construction, same expected failure.
- Image vs caption (ablation 2.1) does not depend on E-VQA and can use run 6's recipe, now shown to reproduce.

## Sixth run: `3b_full` (Oct 24 to 25, 2026, Sol), the first full-weight run, RQR's recipe without shaping

The first GRPO run on Sol: one A100 80 GB, every weight of the 3B trained (`configs/grpo_sol.yaml`: `policy.lora: null`,
fp32 master weights, Adafactor because Adam's states did not fit next to the frozen reference model, RQR's learning
rate 1e-6, KL weight 0.008), 300 steps in 4 h 40 min at 50 s a step, no restarts. By mistake this run has neither
of run 3's changes: the Sol config was written the day before run 3 and never picked up `reward.length_penalty`
nor `mask_truncated_completions: false` (a test now guards the two configs against drifting apart). So run 6 is
RQR's own recipe on full weights, and the measurement of what full-weight training alone buys. Job 66510556; eval
job 66545109; `results/grpo/3b_full/`.

**It learns slowly and never gets short.** Dev gain at steps 100 to 300: -0.055, -0.050, -0.046, -0.042, -0.044
(run 1, the LoRA at this rate, ended at -0.062 and was untrained; run 3 ended at -0.022). KL stayed under 0.015 the
whole run. Dev rollouts went from 458 tokens and 57% at the 500 cap to 385 tokens at the end; training rollouts were
at the cap 56 to 74% of the time throughout. The last 25 training steps had the best mean reward of the run, -0.044.

**On MRMR it has the best knowledge score so far and a design score halfway between the untrained 3B and run 3.**
8B: knowledge **67.7** (run 3 67.1, untrained 64.4, no rewrite 63.4), theorem 48.5 (49.4 / 49.8 / 48.2), negation
7.0 (9.8 / 5.3 / 11.1), design 41.5 (57.3 / 15.2 / 71.3), traffic 48.7 (53.3 / 50.1 / 56.9). 4B: knowledge 67.4,
theorem 44.7, negation 5.1, design 42.7, traffic 44.4. Read: knowledge is within the 1-point noise floor of run 3,
so full weights at 1e-6 match the LoRA at 2e-5 there. Design went from 15 to 42 even though the rewrites stayed
long, so part of run 3's design gain was never about length; the remaining 16 points to run 3 are what the length
shaping is worth, which run 7 (the same recipe plus run 3's shaping) measures directly. Traffic and negation are
under run 3 and within noise of the untrained model. Under BM25, knowledge is 58.6 against run 3's 54.8 and the
untrained 52.6: the long rewrites keep content terms the lexical retriever can use, the opposite of run 4's drift.
Run 3 keeps the board; run 6 holds the full-weight row.

**Re-scored on the 5090 (Oct 26, same weights, the desktop's index), the same-card reference for later runs.** 8B knowledge
68.0, theorem 49.4, negation 7.4, design 35.7, traffic 51.9; 4B 68.3 / 45.2 / 4.3 / 44.1 / 43.2; BM25 knowledge 58.6. Knowledge
and BM25 agree with Sol's numbers within 0.3; design (35.7 vs 41.5) and traffic (51.9 vs 48.7) move several points, as
they did for run 13: on the two small subsets greedy decoding diverges between the cards. `results/grpo/3b_full_5090/`
(desktop, untracked). From run 15 on, Sol runs are scored on the 5090 and compared with this row.

## Seventh run: `3b_full_len` (Oct 24 to 25, 2026, Sol), run 3's recipe on full weights: the best dev gain, worse MRMR

Run 6 plus the two things it was missing: `reward.length_penalty: 0.05` from 128 tokens and
`mask_truncated_completions: false`, at the same learning rate 1e-6. 300 steps in 5 h 45 min, no restarts. Job
66526218; eval job 66526223; `results/grpo/3b_full_len/`.

**The run 3 pattern reproduces on full weights, and overshoots.** Dev rollouts: 367, 325, 239, 93, 79, 72 tokens at
steps 50 to 300 (run 3 ended at 74 to 100); training rollouts off the cap entirely by step 250. Dev gain -0.083,
-0.077, -0.060, -0.033, -0.029, **-0.020** (the first three include the penalty), the best final dev gain of any
run that did not drift (run 3 -0.022). KL rose to 0.11 once the rewrites got short, as in run 3 (0.13).

**On MRMR it loses to run 6 everywhere that matters.** 8B: knowledge 65.2 (run 6 67.7, run 3 67.1, untrained
64.4), theorem 47.6, negation 9.6, design 44.6 (run 6 41.5, run 3 57.3), traffic 48.7. 4B: 65.2 / 43.3 / 5.2 /
42.1 / 46.0. BM25 knowledge 52.1 (run 6 58.6, run 3 54.8, untrained 52.6). Read: the same recipe that gave run 3
its design 57 at ~100-token rewrites gives 72-token rewrites here and only 44.6 on design, while knowledge drops 2.5
points under run 6 and BM25 knowledge falls to the untrained level: the shorter restatements drop content terms,
run 4's failure mode arriving through length instead of through long training. The dev reward again preferred the
worse policy (-0.020 against run 6's -0.044). Two conclusions: on full weights the length penalty needs a higher
floor than 128 tokens or a smaller weight, and the comparison baseline on Sol stays run 6. Run 8 (the same recipe
at 5e-6) will tell whether the rate changes the picture; the natural next variant is run 7 with
`length_free_tokens` at 200 or `length_penalty` at 0.02.

## Eighth run: `3b_full_len_lr5e-6` (Oct 25, 2026, Sol), five times the rate: the policy learns to repeat the question

Run 7 with `grpo.learning_rate=5e-6`. 300 steps in 4 h 51 min (after a first job that crashed at step 1 on a
string learning rate, `--set` now parses `5e-6` as a float). Job 66560142; scored on the desktop with
`scripts/grpo/sol_pull.sh` + `03_eval_policy.sh` while Sol's queue was slow; `results/grpo/3b_full_len_lr5e-6/`.

**Everything run 7 did in 300 steps happens in 80, then the leash breaks.** Dev rollouts: 85, 82, 85, 62, 70, 68
tokens at steps 50 to 300; dev gain -0.033, -0.009, -0.001, -0.006, -0.006, **-0.000**, the highest dev reward of
the project (run 4 -0.010). KL 0.16 at step 80, 0.42 at step 130, a spike to a window mean of 14 around step 225,
0.46 at the end; the reward std halved to 0.05. The rollouts converged on one style: a two-sentence restatement of
the question.

**On MRMR that style is the no-rewrite query in disguise.** 8B: knowledge 62.2 (untrained 64.4, no rewrite 63.6),
theorem 47.7, negation 8.9, **design 63.4** (the highest of any trained rewriter; run 3 57.3, no rewrite 71.7),
traffic 50.0. 4B: 61.5 / 43.4 / 6.4 / 62.2 / 42.4. BM25 knowledge 45.9, the lowest of any run (untrained 52.6).
Read: a rewrite that repeats the question keeps design's specifics, so design climbs toward the original query's
71.7, and adds none of the answer terms knowledge needs, so knowledge falls to the no-rewrite level and below the
untrained model. Run 8 is the "repeat the question" end of the bracket whose other end is run 6 (385-token drafted
answers: knowledge 67.7, design 41.5); run 3's ~100 tokens sat between them with the best of both. Not a winner by
the board's rule (knowledge first), but the clearest statement yet of what the length axis trades: answer terms
against question terms. The fix has to pay for both at once, which is the retrieval reward (row 13), and the cheap
check is run 9 (the penalty's free zone at 200 tokens).

## Ninth run: `3b_full_len200` (Oct 25, 2026, Sol), run 3's length reached on purpose, run 3's scores not reached

Run 6's recipe with `reward.length_free_tokens: 200` (penalty 0.05 from 200 tokens to the cap), lr 1e-6. 300 steps in
5 h 41 min (each of the six dev evaluations takes 13 min, a quarter of the run). Job 66585425; eval job 66603027;
`results/grpo/3b_full_len200/`.

**The length landed where we aimed.** Dev rollouts 343, 297, 304, 208, 149, **104** tokens at steps 50 to 300; the
descent slowed to 15 tokens per 25 steps below the floor instead of run 7's 70, and ended in run 3's zone (74 to
100). Dev gain -0.079, -0.071, -0.063, -0.052, -0.041, **-0.028** (the first three include the penalty), against run
3's -0.022. KL 0.10 at the end, run 3's 0.13. By every training-side measure this is run 3 on full weights.

**On MRMR it is not.** 8B: knowledge 64.7 (run 6 67.7, run 3 67.1, untrained 64.4), theorem 48.6, negation 8.1,
design 52.0 (run 6 41.5, run 7 44.6, run 3 57.3), traffic 45.9 (the lowest of any run). 4B: 65.1 / 43.7 / 5.6 /
48.4 / 43.3. BM25 knowledge 53.0 (run 6 58.6, run 3 54.8, untrained 52.6). Read: design recovered half of the gap
to run 3, and knowledge gave back the three points full-weight training had won. Across runs 7, 8 and 9 every
full-weight run that shortened its rewrites lost knowledge, at 72, 65 and 104 tokens alike, while run 3's LoRA kept
knowledge and design together at ~100 tokens. Length was never the mechanism. The LoRA's limited capacity kept the
drafted-answer content while trimming words; the full model, told to be shorter, drops the answer terms the
knowledge queries need. Run 6 keeps the full-weight row of the board. The next lever is the reward, not the length:
run 13 (the retrieval reward, same shaping as this run) pays for the terms that rank the answer, whatever the length.

## Nineteenth run: `vgpo_trl_sol_seed1` (Nov 2, 2026, Sol), run 18 with a second seed: VGPO's gap to run 7 holds

Run 18's configuration (`configs/vgpo_trl_sol.yaml`: run 7's full-weight recipe with VGPO's advantage shaping) with
`grpo.seed=1` and nothing else changed, submitted from the `vgpo-review` branch: training job 301700 on sg018
(5 h 47 min, no restarts), eval and report job 316283. The question was whether run 18's 7-point knowledge gap to
run 7 was the method or the draw, since runs 16 and 17 had moved run 3's recipe by 4 knowledge and 19 design points
on a seed alone.

| run | seed | dev reward | 8B knowledge | theorem | negation | design | traffic | BM25 knowledge |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 7 `3b_full_len` (GRPO) | 0 | -0.020 | 65.2 | 47.6 | 9.6 | 44.6 | 48.7 | 52.1 |
| 18 `vgpo_trl_sol_full` | 0 | -0.027 | 58.4 | 46.4 | 7.0 | 25.0 | 52.8 | 40.8 |
| 19 `vgpo_trl_sol_seed1` | 1 | -0.018 | 60.3 | 47.0 | 9.2 | 26.5 | 49.6 | 42.4 |

Reading:

- The two VGPO seeds sit 1.9 knowledge and 1.5 design points apart; both are 5 to 7 under run 7 on knowledge and 18
  to 20 under it on design, several noise floors each. The gap is the method on this recipe, not the draw.
- BM25 knowledge is 10 points under run 7 on both seeds: the rewrites carry fewer of the terms that match the gold
  documents, the signature of runs 16 and 17 (short restatements). Run 19's training completions were 44 tokens at
  step 300.
- Run 18's traffic gain (52.8 against run 7's 48.7) did not repeat (49.6, within the 4-point floor): no subset where
  VGPO helps.
- The dev reward misranks again: run 19's -0.018 is the best of the three and its MRMR the second worst.

VGPO's visual-focus weighting is not the next lever; run 7's recipe without it stays the full-weight reference.
Untested: VGPO on the LoRA recipe (the VERL path, the paper's own trainer, was removed Nov 3, 2026). Numbers in
`results/vgpo/trl/vgpo_trl_sol_seed1/` (report, curves, examples, 15 metrics files).

## Eighteenth run: `vgpo_trl_sol_full` (Oct 31 to Nov 1, 2026, Sol, Haamid), run 7's recipe with VGPO advantage shaping: below GRPO on four subsets

Haamid's run on the `vgpo-policy` branch. The 300-step Sol full-fine-tune configuration completed as job 123063
(Sol's job numbers restarted from a low count at the end of October; the GRPO runs above are 667xxxxx). It
uses the Qwen2.5-VL-3B policy, fp32 master weights, Adafactor, learning rate 1e-6, KL coefficient 0.008, the
Qwen3-Embedding-0.6B rewrite-gain reward, and the same length shaping as GRPO run 7 (`3b_full_len`). VGPO adds
intra- and inter-trajectory visual-focus advantage weighting with gated late-tail compensation. This is the
intended controlled comparison: the reward and retrieval evaluation stay fixed while the advantage treatment
changes.

| method | run | train status | 8B knowledge nDCG@10 | 8B design nDCG@10 |
|---|---|---|---:|---:|
| GRPO | `3b_full_len` | complete | 65.2 | 44.6 |
| VGPO (TRL) | `vgpo_trl_sol_full` | training and evaluation complete (eval job 206168) | 58.4 | 25.0 |

The evaluation completed as Slurm job 206168 and produced 15 metrics files (five subsets x three retrievers).
Under the 8B retriever, VGPO is lower than matched GRPO on knowledge (58.4 vs 65.2), theorem (46.4 vs 47.6),
negation (7.0 vs 9.6), and design (25.0 vs 44.6), but higher on traffic (52.8 vs 48.7). The design difference
exceeds the observed 4-point noise floor; the other subset differences should be interpreted against their smaller
noise floors. Since this is one training seed, call it a negative result for this run/configuration rather than a
general verdict on VGPO. Full nDCG@10 and Recall@100 are in `docs/results.md` and `results/vgpo/trl/vgpo_trl_sol_full/`.

## Seventeenth run: `3b_len_seed1` (Oct 29, 2026, 5090), run 3's recipe with a second seed on run 3's own card: between runs 16 and 3, closer to 16

Run 16 left one question open: did run 3's recipe fail to reproduce because of the A100, or was run 3 itself a lucky
draw? This run removes the card from the question. Same 5090, same `configs/grpo.yaml` with `grpo.beta=0.008
grpo.max_steps=300` set back (byte-identical to run 3's file at 84af5bd apart from the seed), same 70,548 questions
and cached targets; only `grpo.seed=1` (run 3: 0). 3 h 34 min, no restarts, whisper-server (4 GB) resident throughout
(peak 24.5 GB of 32). Scored on the 5090 at 09:10, `results/grpo/3b_len_seed1/`.

**The dev curve is run 3's, then run 16's.** Dev reward at steps 50 to 300: -0.090, -0.070, -0.040, -0.028, -0.021,
**-0.008** (run 3: -0.084, -0.071, -0.044, -0.026, -0.020, -0.023; run 16: ..., -0.019, -0.008). Within 0.006 of run 3
at every evaluation up to step 250, then the same last step as run 16. Dev rewrite length 229, 232, 115, 103, 100, 79
tokens (run 3: 341, 283, 165, 81, 74, 101); KL 0.32 at the end (run 16 0.31, run 3 1.7).

**MRMR (8B, replace)** with run 3 / run 16 / untrained alongside:

| | knowledge | theorem | negation | design | traffic |
|---|---:|---:|---:|---:|---:|
| run 3 `3b_len` (seed 0, 5090) | **67.1** | 49.4 | 9.8 | **57.3** | 53.3 |
| run 16 `3b_len_sol` (seed 0, A100) | 62.4 | 48.3 | 9.8 | 31.3 | 52.5 |
| run 17 `3b_len_seed1` (seed 1, 5090) | 63.5 | 47.9 | 10.1 | 37.9 | 50.8 |
| untrained 3B | 64.4 | 49.8 | 5.3 | 15.2 | 50.1 |

4B: knowledge 64.1 (run 3 67.4), design 37.0 (52.8). BM25: knowledge 50.8 (run 3 54.8, run 16 44.3, untrained 52.6),
design 31.0 (24.8). Knowledge is within the 1-point floor of the untrained model; design keeps 23 of the 42 points run 3
recovered over untrained; negation's gain over untrained (5 points) holds in all three runs.

**Read: run 3 is the high draw.** MRMR rewrites average 63 tokens on knowledge, 72 on design, 52 on traffic (run 3:
95 / 106 / 67; run 16: 44 / 63 / 47), measured with the policy's tokenizer. On the History query run 17 describes the
graph line by line (peaks, lows, which line is which) and stops; run 3 describes it and then drafts what the documents
should discuss ("historical events, political changes, economic conditions"); run 16 states the question in one
sentence. Of three runs of one recipe, one drafted answer content and two did not, and the one that did is the only
one above the untrained model on knowledge. With the card held fixed the spread is still 3.6 knowledge points and
19 design points, so the A100 is not the explanation for run 16; the seed alone moves the result that far.

What changes. Run 3's row stays on the board as what was measured, but the recipe's expected result is nearer
63-64 / 31-38 than 67 / 57, and a claim that GRPO with this reward beats the untrained 3B on knowledge does not hold
across seeds. No recipe has yet beaten the untrained model on knowledge on two draws; run 6 (67.7 / 41.5), the other run above
it, has only one. The dev reward again ranked the runs wrongly: runs 16 and 17 end at -0.008, run 3 at -0.023.

## Sixteenth run: `3b_len_sol` (Oct 27-28, 2026, Sol), run 3's recipe replayed on an A100: the same reward curve, half the words, and MRMR below untrained

The professor's ask: run 3 unchanged on Sol, so that the project's best run is reproduced card for card before its
recipe is changed again. `configs/grpo.yaml` (run 4's file) with `grpo.beta=0.008 grpo.max_steps=300` set back:
LoRA r=16 on the language layers, lr 2e-5, bf16, AdamW, the 0.6B reward, run 3's length penalty (0.05 from 128
tokens), seed 0, every one of the 70,548 training questions (the targets took 19 min to embed). Job 66751909 on
sg239, 5 h 48 min, no restarts (about 50 s a step plus six 8-minute evaluations; the 5090 took 3 h 28 min). Scored
on the 5090 at 04:51, `results/grpo/3b_len_sol/`, the card run 3 was scored on; Sol's own eval job 66777778
supplies the report.

**The dev curve is run 3's, then better.** Dev reward at steps 50 to 300: -0.083, -0.078, -0.051, -0.028, -0.019,
**-0.008** (run 3: -0.084, about -0.06, -0.035, -0.026, -0.020, -0.023). The first evaluation agrees to the third
decimal and the last beats run 3's best by 0.011, the best final dev reward of any length-shaped run. Dev rewrite
length at the same points: 342, 289, 167, 83, 46, 75 tokens (run 3 ended at 101); KL 0.31 at the end (run 3: 1.7).

**On MRMR it is not run 3.** 8B: knowledge **62.4** (run 3 67.1, untrained 64.4), theorem 48.3 (49.4), negation 9.8
(9.8), design **31.3** (57.3), traffic 52.5 (53.3); 4B knowledge 62.1 (67.4); BM25 knowledge **44.3** (54.8,
untrained 52.6). Every number but negation is below run 3, knowledge and BM25 are below the untrained model, and design
gives back 26 of the 42 points run 3 had recovered.

**Read: the same recipe shortened twice as far, and the drafted-answer content went with the words.** Run 16's MRMR
rewrites average 45 tokens on knowledge, 64 on design and 48 on traffic (run 3: 96 / 107 / 68), with nothing at the
cap. Run 3's rewrites state the problem and then draft what the documents should contain (the History query: the
trend, then "historical events, political changes, economic conditions"); run 16's stop after the statement ("the
query asks for the causes of the overall trend shown in the graph"). That is run 8's shape at a different learning
rate and the opposite of run 6's. The 0.6B reward preferred it (dev reward -0.008 against -0.022), MRMR did not: the
fourth time the dev reward and the benchmark disagree (runs 4, 7, 15, 16).

**Cross-check on Sol (eval job 66777778, A100, 26 min).** 8B knowledge 63.0, theorem 48.4, negation 9.3, design 29.1,
traffic 49.7; 4B knowledge 62.3; BM25 knowledge 44.3. Knowledge within 0.6 of the 5090 and BM25 identical; design and
traffic within their 4-point floor. The miss holds on both cards. Sol's eval supplies `report.md`, `curves.png` and
`examples.jsonl` in `results/grpo/3b_len_sol/`; the committed `metrics.json` files are the 5090's.

Two things follow. First, run 3's number is a trajectory, not a recipe: the same config and seed, with vLLM sampling
on a different card and driver, lands at half the length and 5 knowledge points lower, so the 67.1 / 57.3 row is
one draw of a process whose spread we now know is at least that wide. Any claim built on run 3 needs a second seed on
the same card before it is a claim. Second, the length penalty is a cliff, not a dial: 96 tokens kept the drafted
answer, 45 did not, and nothing in the reward tells the two apart. The dev reward cannot be the stopping criterion for
a length-shaped run; MRMR at each checkpoint would have to be.

## Fifteenth run: `3b_full_r8b` (Oct 26, 2026, Sol, two A100s), the retriever as the reward: the dev reward rose all run, MRMR fell

Run 6's recipe with `reward.embedder: Qwen/Qwen3-Embedding-8B`, the retriever MRMR is scored with, in place of the
0.6B; no length penalty; the 8B on the second card (`reward.device=cuda:1`); a fixed pool of 8,000 training
questions (`data.train_sample`) whose targets the 8B embedded in 10 min into the shared cache
`artifacts/reward_targets/Qwen3-Embedding-8B.npz` (mean base cos 0.644). 300 steps in 5 h 53 min at 65 s a step
(50 for run 6; the 8B pass is the difference). Job 66618217 on sg008 (a first attempt, 66617964, got one card on each of
two nodes and died at start-up); scored on the 5090 at 12:53, `results/grpo/3b_full_r8b/`; Sol's own eval job
66629178 supplies the report. Chosen after the offline reward check (section above) showed the 8B's cosine gain
tracking knowledge nDCG per query at 0.55 against the 0.6B's 0.38.

**The best-behaved training run of the project.** Dev reward -0.079, -0.065, -0.053, -0.048, -0.044, **-0.041** at
steps 50 to 300, an improvement at every eval, with rewrites of 342, 253, 244, 236, 217, 177 tokens. Training
windows from -0.097 to a best of -0.045 (last -0.069), reward std narrowing from 0.08 to 0.06, KL 0.001 to 0.06 with
one window at 0.10. No collapse, no repetition, no templates.

**On MRMR, worse than run 6 on every subset but theorem** (same card, the 5090). 8B: knowledge 65.4 (run 6 68.0,
run 3 67.1, untrained 64.4), theorem 49.2 (49.4), negation 7.4 (7.4), design **20.4** (35.7; untrained 15.2), traffic
51.1 (51.9). 4B: 65.2 / 45.0 / 4.8 / 20.6 / 46.3. BM25 knowledge 52.2 (run 6 58.6; untrained 52.6). Rewrites on
MRMR knowledge average 112 tokens (run 6: 224). Sol's own A100 scoring agrees this time on every subset: 8B 66.3 /
48.3 / 7.1 / 19.4 / 48.4, BM25 knowledge 52.7 (eval job 66629178). They are not templates: they commit to an answer ("The correct
statement about the tumor in the figure is: the tumor is a benign tumor"; "The liver appears abnormally large")
where run 6 drafts the reasoning and the candidate terms. Design falls because that commitment replaces the
question's own wording.

**Read.** The embedder was never the gap. Under the 8B, run 15's MRMR rewrites earn a lower reward gain than run 6's
(-0.014 against -0.001), the same order as their nDCG, so the reward and the metric agree on MRMR; what rose during
training was the same reward on StackExchange, whose targets are accepted answers: short, specific, one answer per
question. The policy learned to write that, and MRMR's gold documents are not that. This is the data result of the
project: closeness to an accepted answer is a different objective from retrieving an explanatory document, and no
reward embedder, length rule or rate fixes it. What would: training targets that look like the benchmark's documents
(BRIGHT's construction, the documents an answer links to, rather than the answer), or a dev set drawn from MRMR-like
corpora so that the dev reward can be trusted. Run 6 keeps the full-weight row; the teammates' runs stay on the 0.6B
recipe for now, since the 8B costs a second card and buys nothing on the benchmark.

## Thirteenth run: `3b_full_retr` (Oct 25 to 26, 2026, Sol, branch `retrieval-reward`), the ranking signal never moved and the length penalty steered

Run 6's recipe with `reward.score: retrieval` (`rank_fn: mrr`): the reward is the reciprocal rank of the accepted
answer among the accepted answers of the same StackExchange site under the 0.6B embedder, as a gain over the
original question ([retrieval_reward.md](retrieval_reward.md)), plus run 9's length shaping (penalty 0.05 from 200
free tokens), lr 1e-6. 171 site pools, median 153 answers. 300 steps in 5 h 55 min. Job 66597129; eval job
66608395 (the 5090 scored the same weights as a cross-check); `results/grpo/3b_full_retr/`. Code on PR #2, not merged.

**The ranking signal never moved.** On the dev set the rewrite's rank score was 0.535, 0.518, 0.513, 0.530, 0.516,
0.517 at steps 50 to 300, against 0.579 for the original question; top-1 rate 46, 45, 44, 45, 44, 45 percent; the
answer's mean rank 100 to 106 in pools of ~150. Dev gain -0.077, -0.084, -0.081, -0.058, -0.066, **-0.065** (the
first three include a length penalty of 0.034 to 0.016). Training windows swung between -0.17 and -0.03 with a
reward std of 0.23 to 0.29 around a mean near -0.07; the share of groups with zero reward spread rose from 5 to 14
percent. KL 0.004 to 0.047. What did move was length: 390, 314, 259, 211, 168, 152 tokens as the penalty fell from
0.034 to 0.003. The one reward term the policy could reduce reliably was the penalty, and GRPO's per-group
normalisation turned that into the gradient.

**On MRMR.** 8B: knowledge 62.8 (run 6 67.7, run 3 67.1, untrained 64.4), theorem 47.6, negation 8.0, design 31.7
(run 6 41.5, run 9 52.0, run 3 57.3), traffic 51.4. 4B: 63.1 / 43.7 / 4.5 / 28.1 / 46.8. BM25 knowledge 51.5 (run 6
58.6, untrained 52.6). The lowest design of any Sol run and knowledge under the untrained model, like run 8. The
rewrites on MRMR knowledge average 97 tokens, longer than run 9's 59 (run 6: 224), so this is not the length story
of runs 7 to 9: they read as templates ("the relevant documents would include ..., the answer would involve ...")
with the question's specific terms gone, which is why design and BM25 fell with knowledge.

**Cross-check on the 5090 (same weights, greedy decoding, the desktop's own index).** 8B knowledge 62.2, theorem 47.3,
negation 8.1, design **22.8**, traffic 48.1; 4B 62.7 / 43.5 / 4.1 / 21.1 / 46.4; BM25 knowledge 50.8. Knowledge agrees
within 0.6 and design differs by 9 points on 88 queries. Only 7 of the 88 design rewrites are identical on the two
cards; the texts share a median 119 characters and then diverge, so bf16 kernel differences between an A100 and a
5090 flip greedy decoding, and for a template-writing policy that flips the few content terms design depends on. The
no-rewrite index reproduced within 0.4 on both machines, so the index is not the cause. Design under this policy is
fragile beyond the 4-point noise floor; the board keeps Sol's 31.7 as the run's number, with this caveat.

**Read.** A reciprocal-rank reward over pools of ~150 answers is flat where the policy lives: most rewrites of a
group land far from the top (mean rank 100), so their rewards differ by noise, and the deterministic penalty wins.
Three lessons, in force for every run after this one. (1) A reward is tested offline before anything trains on it:
score the MRMR rewrites of runs 3, 6 and 9 under the candidate reward and check it orders them the way MRMR does;
the smoke run only checked that pools and ranks were sane. (2) No length penalty in a reward experiment on full
weights; it has decided the outcome of four runs now. (3) If a ranking reward is tried again it needs a denser
signal, nDCG@10 or recall@k over a small pool of hard negatives, so that most groups see a difference. Run 6 keeps
the full-weight row of the board; run 3 keeps the top.

## Smoke run (Oct 10, 2026)

3 steps x 4 rollouts x 64 tokens on 64 provisional examples: generation, reward, backward, checkpoint and merge all
ran, 15 s of training after ~50 s of model loading; rewards were negative (-0.03 to -0.3) as expected for rewrites
cut at 64 tokens, `reward/empty_frac` 0, `kl` ~0. Report: `results/grpo/3b_first_smoke/report.md`.

## First run: `3b_first` (Oct 11-12, 2026)

300 steps, 3 h 09 min of training on the 5090 (plus two crashes fixed on the way: a CUDA OOM at batch 4, now
2 x 16 accumulation with vLLM at 0.3 of the card, and a 9.7k-token prompt over the 8,192 vLLM context, now
12,288). Run report with curves and before/after dev rewrites: `results/grpo/3b_first/report.md`.

**The policy did not move.** Dev embedding gain at steps 50 to 300: -0.062, -0.065, -0.061, -0.066, -0.061,
-0.062 (rewrite cos 0.54 vs the caption baseline's 0.605); KL stayed near 0.001 for the whole run. On MRMR the
merged policy lands within the noise floor of the untrained 3B on every subset (63.9 vs 64.1 on
knowledge with 4B, replace). Read: learning rate 1e-6 is RQR's full-fine-tuning rate; a rank-16 LoRA needs
something like 1e-5 to 1e-4 to change the policy in 300 steps. What the run did establish: the loop (vLLM
colocate, reward cache, checkpoint resume, merge, eval) works end to end with the committed config.

## Second run: `3b_lr2e-5` (Oct 12, 2026), the learning rate was the blocker

Identical to `3b_first` except `grpo.learning_rate: 2.0e-5` (same seed). 300 steps, 3 h 48 min, no restarts.
Report: `results/grpo/3b_lr2e-5/report.md`.

**The policy learns.** Dev embedding gain -0.051, -0.053, -0.050, -0.049, -0.050, **-0.045** at steps 50 to 300
(first run: flat -0.062 to -0.066); final rewrite cos 0.561 vs the caption baseline 0.608. Around step 50 the
rollouts raced to the 500-token cap (84% clipped, so most got no gradient); by step 300 they were back to 226 tokens
with 3% clipped, so the length pressure resolved itself, but it is the first thing to shape in the reward. KL peaked
at 0.03.

**On MRMR it beats the untrained 3B on knowledge under every retriever, by 1.5 to 3.6 points.** With the 8B
index: 66.6 vs 64.4 untrained (no-rewrite 63.4, first run 63.4). With 4B: 65.6 vs 64.1. BM25 56.2 vs 52.6. Design
recovers from 19.7 to 28.6 (8B) but rewriting still loses 40 points there
against the original query, and negation, theorem and traffic are within noise. The rewrites still score *below* the captioned query on the dev
reward (gain is negative), so the policy is learning to write a better query than it did untrained, not yet a better
query than no rewrite at all; design is where that shows.

## Third run: `3b_len` (Oct 13, 2026), length shaping fixes design

`configs/grpo.yaml` as committed: the second run plus `reward.length_penalty: 0.05` (subtracted linearly from 128
tokens to the 500-token cap) and `mask_truncated_completions: false`. Same seed and learning rate. 300 steps,
3 h 28 min, no restarts. Report: `results/grpo/3b_len/report.md`.

**The policy learns to write short queries and the reward keeps improving.** Dev gain with the penalty removed:
-0.054, -0.049, -0.035, -0.025, -0.019, **-0.022** at steps 50 to 300 (second run: -0.051 to -0.045), while dev
rollouts went from 341 tokens and 36% clipped to 74 to 100 tokens and none clipped. The step-50 spike of the second
run did not happen (47% clipped at worst, against 84%). The rewrites at the end are one-paragraph restatements of the
question's problem, the BRIGHT "draft an answer" step dropped; the policy kept shortening below the 128-token free
zone on its own, so the penalty paid at the end was 0.001. The cost is KL: with truncated rollouts unmasked it rose
to 0.13 by step 200 and stayed there (second run 0.02), with single-step peaks to 0.4.

**On MRMR it is the first rewriter that does not collapse design, and it beats the second run on every subset in
the 8B index.** 8B: knowledge 67.1 (second run 66.6, untrained 64.4, no rewrite 63.4),
design **57.3** (28.6 / 15.2 / 71.3), traffic 53.3 (50.6 / 50.1 / 56.9), negation 9.8 (8.2 / 5.3 / 11.1), theorem
49.4 (49.6 / 49.8 / 48.2). With 4B: knowledge 67.4 vs 64.1 untrained, design 52.8 vs 21.9 (the untrained 7B 58.8,
no rewrite 61.9). BM25 knowledge 54.8
(56.2 / 52.6 / 35.4). The MRMR rewrites average 96 tokens on knowledge and 107 on design, all finished (no cap
hits). Read: the untrained 3B's 500-token drafted answers drowned the design query's own terms, and the short
restatement keeps them; the trained 3B now sits 2 points under the untrained 7B on knowledge with 4B (67.4 vs 69.2)
and 6 under it on design (52.8 vs 58.8). Design still loses 14 points to the original query under 8B, so the reward
has further to go there.

## Fourth run: `3b_len600` (Oct 13 to 14, 2026), the best dev reward and the worst MRMR since the first run

`configs/grpo.yaml` as committed: the third run with `max_steps: 600` and `beta: 0.02` (KL weight up from 0.008).
Same seed, data order, reward and learning rate, so the dev points up to step 300 compare one to one with the third
run. 7 h 20 min, no restarts. Report: `results/grpo/3b_len600/report.md`.

**A higher KL weight delays the length collapse by 150 steps, then the same thing happens.** Dev gain with the
penalty removed, steps 50 to 600: -0.058, -0.051, -0.047, -0.045, -0.042, -0.042, -0.032, -0.015, -0.012, -0.012,
**-0.008, -0.010**. At step 300 the run sat at -0.042 with 202-token rollouts and KL 0.026, where the third run had
-0.022, 101 tokens and KL 0.20; between steps 300 and 400 the rollouts halved to about 100 tokens, KL rose to 0.19
and the gain jumped two and a half points. So beta 0.02 does not cap the drift, it postpones it, and the second half
of the run then went a point past the third run's best dev number. The gain is still negative: the rewrite alone
still embeds a little farther from the accepted answer than the captioned question does.

**On MRMR it loses to the third run on nearly every cell, and on knowledge it is back at the no-rewrite number.**
8B: knowledge 63.7 (third run 67.1, untrained 64.4, no rewrite 63.4), design 37.3 (57.3), traffic 49.2
(53.3), theorem 48.8 (49.4), negation 10.5 (9.8). With 4B: knowledge 64.2 (67.4), design 39.9 (52.8). BM25
knowledge **47.0** (54.8, untrained 52.6). The
rewrites are shorter again (67 words on knowledge against 77, 75 on design against 91) and three of 555 knowledge
rewrites loop to the 500-token cap repeating "the essential problem in the query is to identify the essential
problem" (none did in the third run). Side by side on the same query, the third run's rewrite restates the problem
and keeps a two-sentence answer draft that carries content terms ("downy mildew is a fungal disease", "likely a
desert climate"); the fourth run's rewrite restates the problem twice ("the user is asking about ... the user wants
to know ...") and adds nothing. BM25 shows what that costs: 8 points of lexical overlap with the gold documents gone.

**Read: past a point the dev reward and MRMR disagree, and the disagreement is the reward's fault.** The 0.6B
embedder on StackExchange keeps paying for a paraphrase of the question that is closer to the accepted answer than
the caption query, and the policy finds that a content-free restatement does that best. The 8B retriever on MRMR,
and BM25 above all, want the terms a drafted answer brings. The third run stopped while it still kept the draft; the
fourth trained long enough to drop it. For the full run on Sol this means the reward needs a term that rewards
retrieval rather than embedding proximity (the append-scored reward, or a retrieval reward against the
StackExchange answer pool), and that MRMR, not the dev reward, has to pick the checkpoint. The beta change by
itself cannot be separated from the extra steps here: only the step-500, 550 and 600 checkpoints were kept
(`save_total_limit: 3`), so the step-300 policy of this run was never scored on MRMR.
