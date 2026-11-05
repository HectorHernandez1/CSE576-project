# Why training on E-VQA made MRMR knowledge worse (runs 11, 20, 21; Nov 5, 2026)

The run log is in [grpo_runs.md](grpo_runs.md) ("Runs 11, 20 and 21"); the training set in
[training_set.md](training_set.md) ("E-VQA training set"); the plan that motivated it in `review/suggestion.md`.
This page is the analysis: what changed, how sure we are, and why.

Every number below comes from

```bash
uv run python scripts/eval/compare_runs.py --base 3b_full 3b_full_seed1 --treat 3b_full_evqa 3b_full_evqa_seed1 \
    --rewrites-root <folder with the runs' rewrites/merged/*.jsonl>
```

The per-query metrics are committed under `results/grpo/<run>/`; the rewrites are not (`.gitignore`), so the
rewrite-level numbers need the runs' `rewrites/` folders copied from Sol (`/scratch/vmanda12/CSE576-project/results/grpo/`).

**Run numbers:** a run's number is its row in the Queue table of `grpo_runs.md`. Run 6 (`3b_full`) and run 11
(`3b_full_seed1`) are run 6's recipe on StackExchange at seeds 0 and 1; runs 20 (`3b_full_evqa`) and 21
(`3b_full_evqa_seed1`) are the same recipe on E-VQA at seeds 0 and 1. Runs 16–19 are on other branches.

## 1. Summary

- **The data swap failed on its own terms.** Run 6's recipe trained on E-VQA scores **60.0 and 62.6** nDCG@10 on
  MRMR knowledge (8B retriever) against **67.7 and 67.5** on StackExchange: worse in all four seed pairings, every
  95% CI below zero, by more than either recipe's seed noise; also below the untrained 3B (64.4) and below not
  rewriting (63.4).
- **Mechanism: the policy learned to answer, not to search.** 87–91% of its MRMR knowledge rewrites are one sentence
  (median 17–19 tokens) and none keep the prompt's numbered steps; StackExchange's are 189 tokens, 4% one sentence,
  77% with the steps. In replace mode the one-sentence answer is the whole query, so the question's own terms are
  lost. The knowledge loss sits almost entirely in the queries the policy answered in under 25 tokens.
- **Why the reward paid for it:** E-VQA questions were generated from a sentence of their gold section, so the
  rewrite closest to the section is that sentence restated, the answer. The prompt's "(3) Draft an answer." points
  the same way. The reward rose (dev −0.022 → +0.021) while MRMR fell: the proxy was optimized, the target was not.
- **The other subsets give no consistent verdict:** theorem, traffic and design flip sign with the seed.
- **A by-product:** run 6's recipe reproduces on knowledge (67.7 vs 67.5, −0.2 [−2.0, +1.5]).

## 2. Setup (what was held fixed)

| | runs 6, 11 (StackExchange) | runs 20, 21 (E-VQA) |
|---|---|---|
| training data | 70,548 StackExchange questions with images | 7,000 E-VQA questions, hit-rank sampled from a 20k pool |
| reward target | the accepted answer | the gold Wikipedia section |
| everything else | Qwen2.5-VL-3B, all weights, lr 1e-6, Adafactor, KL 0.008, 16 rollouts, 500 tokens, no length penalty, 300 steps, cosine gain under Qwen3-Embedding-0.6B, BRIGHT's prompt with the knowledge task line | same |
| evaluation | MRMR, all five subsets, rewrite replacing the query, Qwen3-Embedding-8B (also 4B, BM25) | same |

One A100 each, no restarts. A 300-step run sees 600 questions, so neither side saw most of its data.

## 3. How sure: paired differences against seed noise

Per-query nDCG@10 differences, E-VQA run minus StackExchange run, mean over queries with a 4,000-resample bootstrap
95% CI; "seed noise" is the same statistic between a recipe's two seeds.

| subset (queries) | 20 − 6 | 20 − 11 | 21 − 6 | 21 − 11 | seed noise SE (11 − 6) | seed noise E-VQA (21 − 20) |
|---|---|---|---|---|---|---|
| knowledge (555) | **−7.7** [−10.3, −5.2] | **−7.5** [−10.2, −5.0] | **−5.1** [−7.4, −2.9] | **−4.9** [−7.4, −2.5] | −0.2 [−2.0, +1.5] | +2.6 [+0.6, +4.6] |
| theorem (512) | −2.1 [−4.1, −0.3] | −1.5 [−3.3, +0.3] | +0.2 [−1.5, +1.9] | +0.9 [−0.8, +2.5] | −0.6 [−1.9, +0.7] | +2.4 [+0.5, +4.2] |
| negation (200) | +0.5 [−1.8, +2.7] | −0.4 [−2.8, +2.0] | +0.1 [−2.0, +2.2] | −0.8 [−3.2, +1.6] | +0.9 [−1.2, +3.0] | −0.4 [−2.3, +1.4] |
| design (88) | +12.0 [+4.8, +19.4] | +21.5 [+14.7, +28.4] | −3.0 [−12.0, +5.8] | +6.4 [−2.0, +14.6] | −9.5 [−16.5, −2.4] | −15.0 [−25.0, −5.6] |
| traffic (80) | −7.4 [−14.2, −0.6] | −9.6 [−17.7, −1.4] | +2.2 [−4.6, +9.1] | −0.1 [−5.3, +5.8] | +2.2 [−3.7, +8.1] | +9.5 [+2.0, +17.2] |

- **Knowledge is the only subset where the data effect is larger than the seed effect, in all four pairings.**
  Per query (run 20 vs run 11): worse on 180, better on 113, tied on 262 of 555.
- **Design cannot be read from two seeds:** a recipe's own two seeds differ by 9.5 (StackExchange) and 15.0 (E-VQA)
  points, as much as any data effect. Traffic and theorem flip sign between the E-VQA seeds.
- The bootstrap CIs cover query sampling only; with two seeds per side, seed variance is shown, not modelled.

## 4. What the policy wrote

On MRMR (median tokens; share cut at the 1,024-token cap; share that is one sentence; share that kept the prompt's
numbered steps "(1) … (2) … (3) …"):

| subset | run 11 (StackExchange) | run 20 (E-VQA) | run 21 (E-VQA) |
|---|---|---|---|
| knowledge | 189, 1%, 4%, 77% | **17, 0%, 91%, 0%** | **19, 0%, 87%, 1%** |
| theorem | 746, 22%, 0%, 100% | 172, 7%, 31%, 32% | 513, 9%, 9%, 66% |
| negation | 97, 0%, 0%, 100% | 22, 0%, 72%, 0% | 54, 0%, 17%, 28% |
| design | 554, 0%, 0%, 100% | 58, 0%, 30%, 0% | 222, 0%, 0%, 88% |
| traffic | 180, 0%, 0%, 100% | 30, 0%, 49%, 0% | 44, 0%, 18%, 9% |

- **The collapse is strongest under the task line the policy was trained with.** Training always uses the knowledge
  task line ("retrieve relevant documents that help answer the question"); there both seeds answer in one sentence
  ~90% of the time. Under the other subsets' task lines, which training never showed, the behaviour is weaker and
  seed-dependent (run 21 keeps the steps on 66–88% of theorem and design queries). The policy learned "knowledge
  task → one-sentence answer", not a general style.
- Examples (MRMR knowledge, nDCG 1.00 for run 11 → 0.00 for run 20):
  - Agriculture. Run 11: "(1) The essential problem in the query is to determine the time it takes to observe the
    effect of the 'Bacterial streaming test' for diagnosing bacterial wilt diseases. The test involves suspending a
    cut stem in a glass of water…". Run 20: *"It takes a few days to observe the effect when using the 'Bacterial
    streaming test'."*
  - Art. Run 20: *"This painting is based on the eighth story of 'The Divine Comedy.'"*: a one-line guess with none
    of the question's details.

### Where the loss is: by rewrite length (knowledge)

nDCG@10 difference against run 11, grouped by how long the E-VQA run's rewrite was:

| E-VQA rewrite length | run 20: queries, diff | run 21: queries, diff |
|---|---|---|
| under 25 tokens | 429, **−9.6** | 388, **−6.2** |
| 25–60 | 113, −0.7 | 134, −2.7 |
| 60–150 | 12, −0.2 | 30, +1.0 |
| 150+ | 1, — | 3, — |

The loss sits in the short, one-sentence rewrites. This is correlational (the policy may write shorter rewrites on
some kinds of question), but it matches the mechanism and the examples.

### Where the loss is: by MRMR category (knowledge, mean of each pair of seeds)

| category (queries) | StackExchange | E-VQA | difference |
|---|---|---|---|
| Art (39) | 85.1 | 62.6 | **−22.5** |
| Art Theory (42) | 70.6 | 58.3 | −12.4 |
| Design (40) | 62.5 | 52.6 | −9.9 |
| Clinical Medicine (56) | 51.8 | 42.8 | −9.0 |
| History (36) | 73.6 | 65.5 | −8.1 |
| Geography (21) | 69.4 | 61.6 | −7.9 |
| Chemistry (35) | 83.6 | 76.6 | −7.0 |
| Biology (36) | 73.8 | 68.2 | −5.6 |
| Pharmacy, Psychology, Music, Agriculture, Basic Medical Science | | | −2.7 to −3.8 |
| Sociology (25), Literature (4) | | | +2.7 |
| Diagnostics and Laboratory Medicine (45) | 34.8 | 39.2 | +4.3 |

Art and Art Theory lose most: their queries ask about a specific work in an image, which is exactly where E-VQA
trained the policy to name the entity, and a wrong name ("The Divine Comedy") replaces every other clue. Categories
are small (21–56 queries), so single-category differences are indicative, not tested.

## 5. Training dynamics: the reward rose while MRMR fell

| | run 11 (StackExchange) | run 20 (E-VQA) | run 21 (E-VQA) |
|---|---|---|---|
| train reward, step 1 → 300 | −0.015 → −0.079 | −0.098 → −0.036 | −0.091 → −0.020 |
| dev reward, step 50 → 300 | −0.053 → −0.048 | −0.022 → **+0.021** | −0.038 → **+0.017** |
| KL at the end | 0.010 | 0.45 | 0.40 |
| rollout length at the end | 364 tokens | 14 | 11 |
| training time | 5 h 20 min | 2 h 32 min | 3 h 0 min |

- Run 20's rollouts shrank from ~70–160 tokens in the first steps to ~20 by step 50 and 9–16 from step 160 on
  (`results/grpo/3b_full_evqa/report.md`): the policy found the short answer early and kept it.
- The E-VQA dev reward turned positive, which no StackExchange run achieved, and the KL is 40× run 11's: the policy
  moved far from the untrained model, in the direction the reward asked, and MRMR knowledge fell. The cleanest
  reward-hacking case in the project so far (runs 4, 8, 15 were the earlier ones).
- Run 11 barely moved (KL 0.010, dev reward flat) and still scored 67.5, +3.1 over the untrained 3B. What
  StackExchange training buys on knowledge is small and mostly keeps the untrained model's long, term-rich rewrites.

## 6. Why the reward paid for answers

1. **E-VQA's gold section is answer-bearing by construction.** 92% of E-VQA's train split is "automatic" (our 7,000
   are sampled from it):
   a question-generation model inverted one statement of the section ("giant hogweed is phototoxic" → "Is this plant
   poisonous?"), with the entity name replaced by its category. The section is short (median 121 words), so that
   statement weighs heavily in its embedding, and the closest rewrite is the statement itself: the answer.
2. **The reward measures closeness to one text, with no competitors.** A one-sentence answer close to the gold
   section scores well even if equally close to many other sections. Two dev answers about the same museum, "built in
   1987" and "built in 2007", both got +0.27 to +0.29: the reward pays the sentence's form, not its correctness.
3. **The prompt asks for an answer:** BRIGHT's step "(3) Draft an answer." The policy kept step 3 and dropped 1–2.
4. **On MRMR, replace mode turns the answer into the whole query.** Knowledge documents are found through the
   question's content; a one-line (often wrong) answer carries none of it. BM25 confirms the loss of terms: knowledge
   BM25 falls from 58.6 / 57.4 (StackExchange) to 46.5 / 49.2.

So run 15's diagnosis ("the policy learned to commit to a short answer") generalizes: the problem is a reward that
measures closeness to an answer-bearing text. Calling the target a "reference document" did not help, because on
E-VQA the reference document *is* the answer's context.

## 7. Threats to validity

- **Two seeds, one recipe, 300 steps.** The knowledge result survives all four pairings; nothing else is settled.
  Longer training or another recipe (LoRA, length shaping) could behave differently.
- **Evaluation in replace mode only.** Append mode (original query + rewrite) would keep the question's terms; it is
  untested for these runs (cheap: re-score, no training).
- **No in-domain check.** We did not test whether the E-VQA policy retrieves better *on E-VQA* (it may: the dev reward
  rose). The claim is about transfer to MRMR, not about E-VQA itself.
- **Proxy embedder.** The reward uses the 0.6B; the evaluation the 8B. Run 15 showed the 8B as the reward embedder
  did not change the picture on StackExchange; not tested on E-VQA.
- **Category and length breakdowns are correlational** and categories are small.
- **The task-line effect** (strong collapse under the knowledge line only) is observed in two runs and not tested
  directly (e.g. by training with mixed task lines).

## 8. What this suggests next

| idea | what it tests | expected if the diagnosis is right | cost |
|---|---|---|---|
| re-score runs 20, 21 in **append mode** | does the answer hurt once the question's terms are kept? | knowledge recovers to ≥ no rewrite (63.4) | ~1 h eval, no training |
| `<think>` → `<answer>` with only the answer as the query (ablation 5.3) | can thinking happen without becoming the query? | longer, term-rich queries; knowledge ≥ run 6 | prompt + reward + eval change, 2 runs |
| drop "(3) Draft an answer." (ablation 5.1) | does the prompt drive the collapse? | less collapse on E-VQA | config only, 2 runs |
| rank reward over hard negatives (ablation 3.1) | does a reward with competitors stop paying vague answers? | short generic answers rank badly and get no reward | reward code + offline check, 2 runs |
| InfoSeek | — | same construction (questions from entity facts), same failure: **not worth building** | — |

Ablation numbers refer to `review/ablations.md`.
