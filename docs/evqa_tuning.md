# Tuning the GRPO pipeline for the E-VQA training set (handover, Nov 6, 2026)

For whoever picks up the E-VQA line next (Hector, or a Claude session in his clone). The pipeline's training
settings were tuned on StackExchange (runs 1–17). Run on E-VQA unchanged (runs 20, 21), they produced a policy that
answers in one sentence. This page lists every setting that was tuned for StackExchange, what E-VQA showed about it,
what to try, and how to test it. Read it with:

- [evqa_analysis.md](evqa_analysis.md): what happened and why (sections 1, 4, 5, 9 are the essentials);
- [grpo_runs.md](grpo_runs.md), "Runs 11, 20 and 21": the run log;
- [training_set.md](training_set.md), "E-VQA training set": how the data was built;
- `CLAUDE.md`: the rules (launch, tests, run tables, commits) still apply.

## 0. Getting the data and the code

- **Code:** branch `training-data` (Sai's). It has not been merged with `main` (runs 16–17) or `vgpo-review`
  (runs 18–19); merging is a team decision, so check with Sai before merging it into anything.
- **Data on Sol:** `/scratch/vmanda12/CSE576-project/data/evqa` (7,000 train / 256 dev, images, ranks), readable by
  hehernan, hjuvale, sjain330 and ppatra1 through ACLs (`scripts/grpo/sol_share.sh`). The E-VQA image captions are in
  Sai's caption cache, `/scratch/vmanda12/CSE576-project/artifacts/captions/Qwen2-VL-2B-Instruct/captions.jsonl`
  (the shared cache in Hector's copy does not have them yet).
- **Using it from another clone on Sol:** either link both into the clone before sourcing `sol_env.sh`
  ```bash
  ln -s /scratch/vmanda12/CSE576-project/data/evqa data/evqa
  mkdir -p artifacts && ln -s /scratch/vmanda12/CSE576-project/artifacts/captions artifacts/captions
  ```
  or, better, copy the set and merge the captions into the shared copy once ([sol.md](sol.md), "Adding a new training
  set to the shared copy"); `sol_env.sh` then links `data/evqa` into every clone.
- **On the desktop:** the data is not there. Build it (`scripts/train/03_build_evqa.py pool`, the captioner, then
  `sample`; ~1 h of downloads plus captioning, see [training_set.md](training_set.md)) or copy `data/evqa` from Sol
  through the laptop as `sol_pack.sh` does for StackExchange (`sol_pack.sh` itself is StackExchange-only).

## 1. What is established (do not re-derive)

| fact | evidence |
|---|---|
| run 6's recipe on E-VQA lowers MRMR knowledge in replace mode: 60.0 / 62.6 vs 67.7 / 67.5 on StackExchange | evqa_analysis §3, all four seed pairings, CIs below 0 |
| the policy learns one-sentence answers (11–14 tokens) under the knowledge task line | evqa_analysis §4–5 |
| the E-VQA dev reward rises (+0.02) while MRMR falls: the reward is optimized, the target is not | evqa_analysis §5 |
| keeping the question (append mode) recovers most of it: 66.9 / 67.7 | evqa_analysis §9 |
| **in append mode no trained run beats the untrained 3B (68.5)** | evqa_analysis §9 |
| run 6's recipe reproduces on knowledge across seeds (67.7 / 67.5) | evqa_analysis §3 |

**The bar for any E-VQA (or StackExchange) run on knowledge is 68.5: the untrained 3B in append mode, 8B retriever,
beaten outside the paired CI.** Replace-mode numbers alone are not enough to call a run better or worse.

## 2. Settings tuned for StackExchange, and what to do on E-VQA

All in `configs/grpo_sol.yaml` (Sol) unless noted; override per run with `--set key=value`, and keep a new
recipe in its own file (`configs/grpo_sol_evqa.yaml`) rather than editing the shared one: the drift test
(`tests/test_grpo.py`) keeps `grpo_sol.yaml` equal to `grpo.yaml` outside a short list.

| setting | value | why it was set (StackExchange) | what E-VQA showed | try | priority |
|---|---|---|---|---|---|
| `reward.score` | `rewrite` | the proposal's reward: the rewrite alone | pays the policy to *replace* the question with an answer | **`append`**: only what the rewrite adds to the question is paid (Queue row 10, already implemented in `reward.py`) | **1** |
| `grpo.beta` (KL weight) | 0.008 | RQR's value; StackExchange runs stayed close to the reference (KL ~0.01) | KL reached 0.40–0.45: the policy drifted far from the untrained model, whose append rewrites already score 68.5 | 0.02–0.04 to hold it near the reference; watch that the dev reward still moves | 2 |
| prompt step "(3) Draft an answer." | in `configs/index.yaml` `rewrite.prompt_template` | BRIGHT's published prompt | the policy kept step 3 and dropped steps 1–2 | a training **and** evaluation variant without step 3 (the template is shared by training and evaluation: change both, or the policy is scored on a prompt it never saw) | 2 |
| `reward.length_penalty`, `length_free_tokens` | 0.05 from 128 tokens (0 in runs 6, 11, 20, 21 via `--set`) | StackExchange rollouts raced to the 500-token cap (run 2: 84% clipped) | the opposite problem: rollouts collapse to 11–14 tokens | keep at 0; if anything, a *minimum*-length or dropped-term penalty (Queue row 12, needs `reward.py`) | 3 |
| `grpo.max_completion_length` | 500 | StackExchange rewrites hit it (28% clipped in run 11) | never reached on E-VQA (0% clipped) | can stay; lowering it saves memory, not time | 4 |
| `grpo.max_steps` | 300 (600 questions) | a 5–6 h StackExchange run on one A100 | E-VQA runs took 2.5–3 h (short rollouts); 300 steps see 600 of the 7,000 questions | 600–1,000 steps fit the 7 h job limit, but more steps on a hackable reward can make MRMR worse (runs 4, 15): only with checkpoints compared on held-out data | 3 |
| `data.max_dev`, `eval_steps` | 256, every 50 steps | the StackExchange dev reward | the E-VQA dev reward rose while MRMR fell: it cannot pick checkpoints | pick checkpoints on held-out MRMR or MM-BRIGHT, not on the dev reward (project review issue 1) | 2 |
| `reward.max_length` | 2048 tokens | accepted answers up to 6,000 characters | gold sections are a median 121 words (90th percentile 332) | can stay; 512 would embed targets faster (they take ~1 min anyway) | 4 |
| `prompt.task` | the knowledge task line | StackExchange questions are "help answer the question" | the collapse is strongest under this line; other task lines kept longer rewrites | keep (E-VQA is knowledge-type); note it when comparing subsets | 4 |
| `data.max_images` | 4 | StackExchange posts have 1–4 images | E-VQA has one | irrelevant | — |
| hit-rank bins (`configs/index.yaml` `evqa_data.bins`) | 500/1,000/1,000/2,500/2,000 | WikiSeeker's E-VQA counts, sized for 7,000 | the 6–10 bin was the binding one (1,001 available) | for more steps or a bigger set, raise `pool_train` (and the bins) before `sample`; captions are cached, only new images cost time | 4 |
| evaluation (`scripts/grpo/03_eval_policy.sh`) | scores replace and append under the 8B, replace under the 4B (since Nov 7, 2026; before: replace only) | the paper's setting; append was archived (`docs/append_mode.md`) | the conclusions about E-VQA need append mode | done: every new run's `sol_eval.sbatch` writes `eval-append/` too and `write_status.py` shows the `(append)` rows in `docs/results.md`; older runs without `eval-append/` can be re-scored with `eval_stage2.py --rewrites results/grpo/<run>/rewrites/merged --rewrite-mode append --embedder Qwen/Qwen3-Embedding-8B --batch-size 4` | done |

## 3. Places that still say "StackExchange" (cosmetic, low priority)

- `mmrqr/train/grpo/data.py` and `reward.py` docstrings call the target "the accepted answer"; on E-VQA it is the
  gold Wikipedia section (same field, `answer.text`).
- `mmrqr/train/grpo/report.py`: the curve title "cosine to the accepted answer".
- `mmrqr/train/grpo/run.py`: the "no training examples" message points to the StackExchange builder only.
- `scripts/grpo/sol_check.sh` checks `data/stackexchange` only; `scripts/grpo/sol_pack.sh` moves StackExchange only.

None of these changes what runs; fix them in passing, with the tests (`uv run pytest`).

## 4. Suggested order

1. **Score both modes for every run.** Done Nov 7, 2026: `03_eval_policy.sh` (and so `sol_eval.sbatch`) scores append
   mode with the 8B and BM25, `write_status.py` renders the `(append)` rows next to the untrained 3B's (68.5) in
   `docs/results.md`, and `compare_runs.py --mode append` gives the paired CIs.
2. **`reward.score=append`, two seeds**, run 6's recipe, on E-VQA (runs 22 and 23, `configs/grpo_sol_evqa.yaml`;
   the StackExchange control, Queue row 10, is still open). Success: beat 68.5 on knowledge in append mode outside
   the paired CI, on both seeds. **Done Nov 7, 2026, not a win:** knowledge 68.0 / 67.1 in append mode (inside the CI of
   the untrained 3B and of run 11), 62.8 / 57.3 in replace mode; the rollouts collapsed to 14–31 tokens anyway and the
   KL reached 0.4–1.5 (`grpo_runs.md`, "Runs 22 and 23"). Append-mode design rose to 52.2 / 63.3.
   ```bash
   sbatch -t 7:00:00 scripts/grpo/sol_train.sbatch --run-name 3b_full_evqa_append \
     --set paths.train_data=data/evqa reward.score=append reward.length_penalty=0 grpo.mask_truncated_completions=true
   ```
   (`grpo.seed=1` for the second seed; drop `paths.train_data` for StackExchange.)
3. **KL weight** (0.02–0.04) on the better of the two, if the policy still drifts far. It did: runs 24 and 25
   (`grpo.beta=0.04` on run 22's config, Queue rows 24, 25). **Done Nov 7, 2026, not a win:** the drift stopped (KL
   0.07–0.09, rollouts 58–82 tokens at the end against 14–31), replace mode came back to 63.3 / 64.7, append mode
   stayed at 67.8 / 68.1 (inside the CI of the untrained 68.5 and of run 11); the reward never turned positive, the
   appended rewrites lower the cosine to the gold section all run (`grpo_runs.md`, "Runs 24 and 25").
4. **Prompt without "Draft an answer."** in training and evaluation, then `<think>` → `<answer>`
   (`review/ablations.md` 5.1, 5.3). Next: runs 26 and 27 (`prompt.variant=no_answer` with `grpo.beta=0.04` and the
   append-scored reward, Queue rows 26, 27). The template is shared by training and evaluation, so the variant is a
   config key the trainer records in the run's resolved config and `03_eval_policy.sh` reads back; the untrained 3B
   is scored with the same prompt on the 5090 as the pair's own bar (68.5 stays the campaign's). That bar, measured Nov 7,
   2026: knowledge 63.2 replace / 67.4 append, inside the CI of the standard prompt's 64.4 / 68.5; design 24.8 / 22.6, up
   9 points on both. Dropping step 3 alone does not change the untrained knowledge score.
   **Done Nov 8, 2026, not a win** (runs 26 and 27, `grpo_runs.md` "Runs 26 and 27"): knowledge 59.1 / 55.6 in replace
   mode, the first pair below the 64.4 floor on both seeds (outside every CI); 66.4 / 67.1 in append mode, under the pair's
   own bar (67.4) and the campaign's (68.5), run 26 outside run 11's CI. The untrained 3B answers under this prompt too; the
   steps-only rewrites are text about the question with no term it lacked, so the appended rewrite still sits below the
   question's cosine to the gold section; seed 1 collapsed to 20-token answers despite the KL weight (dev KL 0.51). The
   `<think>` → `<answer>` half is not started: the Next of that section says why, and what was put to Hector. Hector chose
   (Nov 8, 2026) to run both remaining levers and then merge the branch to `main`: steps 5 and 6 below, in that order.
5. **The reward target: the Wikipedia title** (`data.target title` or `title_section`; the (b) of the "Runs 26 and 27"
   Next in `grpo_runs.md`). The one lever on the list that changes what the reward pays for rather than what it sees:
   every E-VQA gold id names the article (`WikiWeb_<title>_<n>`), so a reward toward the title pays for naming the
   entity in the image, which is what retrieval on these questions needs, and not for the section's answer-shaped
   sentences, which runs 20 to 27 learned to imitate. Code (Nov 8, 2026): `target_text` in `mmrqr/train/grpo/data.py`,
   the `data.target` key in every GRPO config (`--set data.target=title`), the targets cache tagged with the target so a
   shared `reward.targets_cache` of section vectors is refused by a title run. **Gate first** (Hector's rule of Nov 8,
   2026: a pair goes to Sol only for a lever that passed an offline reward check, and every check and benchmark runs on
   the 5090): `scripts/eval/evqa_target_check.py` pays the training reward (0.6B, append mode) under section, title and
   title_section for the E-VQA dev rewrites of the untrained 3B and of runs 20 to 27, whose MRMR verdicts are known,
   plus two oracle rewrites (the gold short answer alone, what the collapsed policies learned to say; the title alone),
   and measures E-VQA's own retrieval for each (the gold section among the dev split's ~50k passages, 8B retriever, both
   modes). Pass, decided before the check runs: the candidate target orders the nine policies by MRMR knowledge nDCG@10
   (append) better than the section target does (Spearman across policies positive and higher), its per-query agreement
   with E-VQA retrieval is not below the section's, and it pays the title oracle more than the gold-answer oracle. Then
   Queue rows 28 and 29: `--set data.target=<winner>` on run 24's config (KL 0.04, append reward), two seeds, class
   account. Needs `data/evqa/{dev.jsonl,images/}` and the E-VQA captions on the desktop (copied from Sol through the
   laptop, as `sol_pull.sh` does for policies; the report renderer needs the same files). **Checked Nov 8, 2026 (5090,
   `results/reward_check/evqa_targets.json`; `grpo_runs.md` "Reward checks (Nov 8, 2026)"): `title_section` passes** (Spearman
   across the ten policies vs MRMR knowledge +0.152 against the section's +0.115, per-query agreement with E-VQA retrieval
   0.278 against 0.280, title oracle +0.187 against gold-answer oracle +0.019); `title` alone fails (-0.079). Queue rows 28
   and 29: `3b_full_evqa_titlesec_b04` and `_seed1`, `--set grpo.beta=0.04 data.target=title_section`.
   **Done Nov 9, 2026, not a win** (runs 28 and 29, `grpo_runs.md` "Runs 28 and 29"): knowledge 68.4 / 68.4 in append mode
   against the untrained 68.5 (-0.1 on both seeds, inside the CI), 63.7 / 65.2 in replace mode (inside the 64.4 floor's CI on
   both seeds, the first E-VQA pair that is). The dev reward turned positive for the first time, the rewrites of 60 tokens or
   more beat the untrained 3B by 1 to 4 points in replace mode and the shorter ones lose 5 to 8, so the lever works as
   designed and nets zero. With step 6 failing its check, the list is exhausted; the campaign closes with the branch's PR.
   **Reopened Nov 9, 2026** on Hector's word for two untried knobs: training length first (Queue rows 30 and 31 continue
   both runs from their step-300 checkpoint to 600 steps, `grpo_runs.md`), then the rollout-length floor (step 8).
   **Runs 30 and 31 done Nov 9, 2026, not a win** (the continuations to 600 steps) scored on the 5090: knowledge 63.2 / 62.6 replace, 68.1 / 67.5 append, inside the CI of runs 28 / 29 and of the bar (run 31 -2.6 on run 29 in replace mode, outside the CI) while the dev reward more than doubled (+0.016 / +0.018) and design rose to 34.0 / 34.9: training length is not the lever, and the dev reward and MRMR knowledge part ways past step 300 (`docs/grpo_runs.md`, "Runs 30 and 31").
6. **`<think>` → `<answer>`** (`prompt.variant think_answer` with `reward.completion_part answer`; review/ablations.md
   5.3). The reasoning stays out of the query: the reward embeds only the `<answer>` text, a completion without a closed
   pair earns `empty_completion_reward` (the format penalty; `reward/empty_frac` counts them), and the scorer uses the
   same part (`eval_stage2.py --rewrite-part answer`, which `03_eval_policy.sh` reads from the run's resolved config; a
   tagless rewrite falls back to the original query). Code Nov 8, 2026: `mmrqr/common/answer_tags.py`, the variant in
   `configs/index.yaml`, the `reward.completion_part` key in every GRPO config. Gate: `reward_vs_mrmr.py --rewrite-part
   draft` on the MRMR knowledge and design rewrites we already have (the drafted answer after "(3)" stands in for the
   `<answer>` part) against `--rewrite-part whole`, under the 0.6B and the 8B. Pass: per-query Spearman with MRMR nDCG
   and the across-run ordering not below the whole rewrite's. Then a smoke (the 3B was not trained on these tags: watch
   `reward/empty_frac` in the first steps) and Queue rows 30 and 31, two seeds, on run 24's config; the untrained 3B is
   scored with the same prompt and part on the 5090 as the pair's own bar. **Checked Nov 8, 2026 (5090,
   `results/reward_check/Qwen3-Embedding-{0.6B,8B}.{whole,draft}.json`): fails.** The draft part's per-query Spearman with
   MRMR nDCG is below the whole rewrite's for every rewriter with a draft on most knowledge queries under the 8B (0.459
   against 0.535 over runs 6, 11, 15; the untrained 3B 0.369 against 0.550 on its 160 drafted queries), for seven of eight
   on design, and for nine of eleven under the 0.6B; the across-run ordering is equal or slightly below. No Queue row; the code stays on the branch
   and the lever can be run on Hector's go-ahead despite the check (the proxy is an answer, the format asks for a query).
7. Compare every run with `scripts/eval/compare_runs.py` (`--mode replace` and `--mode append`), and record it in
   `grpo_runs.md` (section, board, queue) and the README rows, as for runs 11, 20, 21.
8. **A floor on rollout length** (`reward.length_floor_tokens`, `reward.length_floor_penalty`; the second untried knob of
   the "Runs 28 and 29" Next; Hector, Nov 9, 2026, after the training-length continuation of rows 30 and 31). Up to
   `length_floor_penalty` is subtracted from a rollout shorter than `length_floor_tokens`, linearly down to zero tokens; an
   empty rollout keeps `empty_completion_reward`. The mirror image of run 3's cap penalty, in `reward.py`
   (`length_floor_penalty`, Nov 9, 2026), 0 in every config. Evidence: on runs 28 and 29 the MRMR knowledge rewrites of 60
   tokens or more beat the untrained 3B in replace mode and the shorter ones lose 5 to 13 points, while the training reward
   is blind to length: over the logged rollouts of steps 201 to 300 the correlation of the cosine gain with the token count
   is -0.007 / +0.005 and the within-group correlation of the advantage with it -0.04 / -0.05, with 55% / 62% of those
   rollouts under 60 tokens and a within-group reward std of 0.038 / 0.037 (seed 0 / seed 1). Setting, decided before the
   check: floor 60 tokens (where MRMR flips), penalty 0.03 (about one group std: a 20-token rollout loses two thirds of a
   std against a 60-token one). **Gate** (`reward_vs_mrmr.py --embedder Qwen/Qwen3-Embedding-0.6B --score append --mode
   replace append --length-floor-tokens 60 --length-floor-penalty 0.03` on the MRMR knowledge and design rewrites we
   already have; the rewriters that count are the untrained 3B with the standard prompt and runs 20 to 29, the eleven
   policies whose recipe this is; the token count from the policy tokenizer). Pass, written before it runs: (1) on
   knowledge in replace mode the per-query Spearman between the floored reward and the nDCG@10 gain is above the plain
   reward's for at least 8 of the 11; (2) in append mode it is not below for at least 6 of 11; (3) the across-rewriter
   Spearman on knowledge is not below the plain reward's in either mode; (4) on design in replace mode the per-query
   Spearman is not below for at least 6 of 11. A sweep (floors 40 to 100 tokens, penalties 0.01 to 0.05) is reported for
   information only: if the pre-registered pair fails and another passes, that is post hoc and Hector decides. Then a smoke
   and Queue rows 32 and 33 on runs 28 and 29's recipe (KL 0.04, append reward, `title_section` target, 300 steps), two
   seeds, runs 28 and 29 as the paired base. **Checked Nov 9, 2026 (5090, `results/reward_check/Qwen3-Embedding-0.6B.append.floor.json`;
   `grpo_runs.md` "Reward check (Nov 9, 2026)"): passes all four** (replace-mode per-query agreement up on 10 of 11, append-mode
   not below on 8 of 11, across-policy ordering on knowledge +0.155 → +0.918 replace and +0.082 → +0.809 append, design
   replace not below on 10 of 11). The gain is across policies (the floor charges the collapsed runs, which MRMR ranks lowest
   in replace mode); within a policy it is 0.02. Queue rows 32 and 33: `3b_full_evqa_floor_b04` and `_seed1`.
   **Done Nov 9, 2026, not a win** (runs 32 and 33, `grpo_runs.md` "Runs 32 and 33"): the floor held the rollouts long (22% / 18% under 60 tokens at the end against 55% / 62% for runs 28 / 29; the MRMR knowledge rewrites a median 176 / 203 tokens, the untrained model's 185) but the dev reward never turned positive (-0.010 / -0.007 at step 300, KL 0.016 / 0.019) and knowledge landed under runs 28 / 29 and the bar in append mode (66.6 / 67.2; run 32 outside the CI on both) and on or under the untrained 3B in replace mode (61.9 / 64.5); design fell back to the untrained 15.2 (16.4 / 17.8). With the short direction closed, this reward has nothing left to pay for that MRMR rewards: the policy stays where the untrained model is. The offline check's pass was across policies (it charges the collapsed runs); the within-policy per-query Spearman, 0.02, was the honest forecast and is what the next reward change has to move. Both of Hector's Nov 9 knobs are at a verdict; the rest of the untried list stays untried unless he points there.

## 5. Constraints

- Two seeds per condition; seed noise on knowledge is up to ~2.6 points, on design 10–20.
- The CSE 576 Sol account's fairshare was 0.41 on Nov 5 after runs 11, 20, 21: expect queue waits. Jobs on the class
  QoS are capped at 960 GPU-minutes running per user (two 7 h jobs at once).
- Never write into another person's scratch or the shared copy except as its owner; the data above is shared
  read-only.
- Since Nov 8, 2026 (Hector): Sol is for training only. MRMR scoring, untrained bars, reward checks and report rendering
  run on the 5090 (`scripts/launch.sh`), no `sol_eval.sbatch`. No further E-VQA training with the current recipe; a pair
  goes to Sol only for a lever that passed its offline reward check (steps 5 and 6), after its Queue rows are committed.
