# Ablations for MM-RQR (collected Nov 4, 2026)

Every ablation suggested across the review notes and the Nov 3–4 discussion, in one place, plus one new one
(multimodal retriever, section 6). Where each idea came from is noted; the reasoning lives in those docs:
`2026-10-27-project-review.md`, `2026-10-27-training-data.md`, `2026-10-28-distinction.md`, `suggestion.md`,
`2026-11-04-pipeline-and-reward.md`, `2026-11-04-novelty.md`.

**Rules for every row:** run 6's recipe unless the row changes it (full weights, lr 1e-6, KL 0.008, 300 steps, no
length penalty: `--set reward.length_penalty=0 grpo.mask_truncated_completions=true` on `configs/grpo_sol.yaml`);
**two seeds** per condition (runs 16–17 moved one recipe by ~4 knowledge points on a seed alone); MRMR nDCG@10 per
subset under Qwen3-Embedding-8B with paired 95% CIs; checkpoints chosen on a held-out set, never on MRMR test.

## Overview

| # | ablation | question it answers | status (Nov 4, 2026) | needs new code? | priority |
|---|---|---|---|---|---|
| 1.1 | StackExchange vs E-VQA, equal steps | was the data the problem? | run 6 seed 0 done; run 6 seed 1 (Queue row 11) and E-VQA seeds 0/1 (rows 20/21) next | no | **1** |
| 1.2 | E-VQA at 5–10× the steps | was it scale? | after 1.1 | no | 2 |
| 2.1 | image vs caption | does reading the image beat reading a caption? | not started | **yes**: caption-only prompt mode | **1** |
| 2.2 | image vs the rewriter's own caption | is a gain from question-aware reading or from a better model? | not started | yes: same mode + one captioning pass | 2 |
| 3.1 | cosine-to-gold vs rank reward | does a corpus-based reward beat the cosine proxy? | not started (run 13 tried a weak version) | **yes**: hard negatives + rank reward | 2 |
| 3.2 | reward embedder 0.6B vs 8B | does a stronger scorer help? | **done**: run 15, no gain on MRMR | — | — |
| 3.3 | length shaping on/off | does capping length help design without hurting knowledge? | **done**: runs 3, 6, 7, 9, 16, 17 | — | — |
| 3.4 | append-scored reward; dropped-term penalty | can the reward stop the policy from discarding the question's terms? | Queue rows 10 and 12, open | row 12 yes | 3 |
| 4.1 | GRPO vs VGPO | does visual-focus advantage weighting help? | **done**: runs 18–19, worse than GRPO | — | — |
| 4.2 | GRPO vs DPO on gold-scored pairs | does a cheaper, steadier optimizer avoid reward hacking? | not started | yes: pair building + `DPOTrainer` | 3 |
| 5.1 | prompt with vs without "(3) Draft an answer." | does the prompt push the policy toward committing to an answer? | not started | no (config only) | 2 |
| 5.2 | replace mode vs append mode at evaluation | should the rewrite replace or extend the query? | append scored for runs 1–9, archived (`docs/append_mode.md`) | no | 3 |
| 5.3 | reasoning in the query vs `<think>` → `<answer>` (only the answer is the query) | does reasoning help as private thinking, or as text in the query? | not started | **yes**: prompt, answer extraction in reward and eval, format penalty | **2** |
| 6 | **text retriever vs multimodal retriever** | do the rewriter's gains survive when the retriever also sees the image? | new | **yes**: multimodal index + eval path | **2** |
| 7.1 | hit-rank vs uniform sampling | does picking hard questions matter? | hit-rank built; uniform not | small (a `sample` flag) | 3 |
| 7.2 | adding InfoSeek, WebQA, ScienceQA lectures, synthetic data, a StackExchange slice | does broader data move theorem and the contradiction subsets? | not started | yes: one builder per source | 3 |
| 8.1 | ours on WikiSeeker's test sets (E-VQA test, InfoSeek val) | how close does the simpler pipeline get to WikiSeeker in-domain? | not started | yes: an E-VQA eval path | 4 |
| 8.2 | MR²-Bench as a second benchmark | does the result generalize past MRMR? | not started | yes: download + index | 4 |
| 9 | stress tests: blank, mismatched or misleading inputs to trained policies | where does the system hallucinate or ignore the image? | new | yes: input perturbations in the eval + an entity-naming check | **2** (probes 1–2) |

Priority 1 = the paper depends on it; 4 = nice to have.

---

## 1. Data and scale

### 1.1 StackExchange vs E-VQA at equal steps (from `2026-10-27-training-data.md` §3, `suggestion.md`)
- **Conditions:** run 6's recipe on `data/stackexchange` vs on `data/evqa`, 300 steps, seeds 0 and 1 each.
- **Reads as:** E-VQA beats StackExchange on knowledge by more than the seed spread → the target type (accepted
  answer vs reference document) was the bottleneck. This is also novelty angle 2 in `2026-11-04-novelty.md`.
- **Commands:** `sbatch scripts/grpo/sol_train.sbatch --run-name 3b_full_evqa --set paths.train_data=data/evqa
  reward.length_penalty=0 grpo.mask_truncated_completions=true` (and `... grpo.seed=1`); Queue row 11 for run 6's
  second seed.

### 1.2 E-VQA at 5–10× the steps
- **Why:** WikiSeeker used 7k questions × 600 steps × 32; our 300-step runs see ~600 questions. If only the long
  run helps, scale was the issue, not the data.
- **Conditions:** 1,500–3,000 steps on `data/evqa`, two seeds. Check the class QOS GPU budget first.

## 2. Image vs caption (novelty angle 1; `2026-11-04-novelty.md`)

### 2.1 Image vs caption, equal training
- **Conditions:** the same rewriter trained on the same E-VQA data, once with the image in the prompt (what runs
  now), once with `[Image N: <Qwen2-VL-2B caption>]` in place of the pixels.
- **Reads as:** image > caption → training a model to read the image adds what a question-blind caption misses. A
  tie → "caption once, then text tools" is as good (Salaberria et al. 2023 found captions beat images for answering
  OK-VQA, so a tie is a real possibility).
- **Code:** a prompt mode in `mmrqr/train/grpo/data.py` (`make_example`) and the eval rewriter that substitutes
  captions via `text_assembly` instead of image slots; captions already exist for all E-VQA images.
- This is FORGE's pipeline rebuilt on our data, reward and retriever.

### 2.2 The rewriter's own caption (removes the confound in 2.1)
- **Why:** 2.1 mixes question-aware reading with a different, smaller captioning model.
- **Condition:** Qwen2.5-VL-3B captions the images itself (same generic prompt, no question), then trains on those
  captions without pixels. ~30 min of captioning on Sol with `01_caption_train_images.py` and a different model.
- **Reads as:** image > own caption → the gain is question-aware reading; own caption ≈ image > 2B caption → the
  gain is the better model.

## 3. Reward

### 3.1 Cosine to the gold vs rank among hard negatives (`suggestion.md`, `2026-10-27-training-data.md` §6)
- **Why:** the cosine reward uses the label weakly: a rewrite can move closer to the gold while moving even closer
  to a wrong document. FORGE and WikiSeeker reward the gold's rank against real competitors.
- **Condition:** for each question, ~100 hard negatives from its split's passage corpus (BM25 + Qwen3-Embedding
  top-k); reward = the gold's rank (or nDCG@10 / reciprocal rank) among them, as a gain over the original query.
  Test it offline against MRMR with `scripts/eval/reward_vs_mrmr.py` before training on it (run 13's lesson).
- **Note:** run 13 tried a rank reward over ~150 random same-site StackExchange answers; the ranking never moved.
  Retrieved hard negatives are the difference.

### 3.2 Reward embedder size: done (run 15)
The 8B reward rose at every dev eval while MRMR fell below run 6. The scorer's size wasn't the gap.

### 3.3 Length shaping: done (runs 3, 6, 7, 9, 16, 17)
Shortening helps design and hurts knowledge; run 3's result did not reproduce on two more seeds.

### 3.4 Append-scored reward and a dropped-term penalty (README "Next"; Queue rows 10 and 12)
Aimed at the policy discarding the question's identifying terms. Row 12 needs a `reward.py` change.

## 4. Optimizer

### 4.1 GRPO vs VGPO: done (runs 18–19)
VGPO on run 7's recipe scored 5–7 knowledge points and 18–20 design points under run 7, two seeds.

### 4.2 GRPO vs DPO on gold-scored pairs (`suggestion.md`, "Alternative")
Sample 16 rewrites per question, score with the same reward, keep (question + image, best, worst), train with
`DPOTrainer`. Cheaper and steadier; inherits the proxy reward's blind spots and can't improve past its samples.
Worth it if the E-VQA GRPO runs again show the dev reward rising while MRMR falls.

## 5. Prompt and output

### 5.1 Without "(3) Draft an answer."
- **Why:** BRIGHT's prompt asks for a drafted answer, and runs 8 and 15 point to the policy committing to a short
  answer; RIME found dropping a forced answer helps retrieval.
- **Condition:** the same run with the prompt's step (3) removed (config only: `rewrite.prompt_template` /
  `prompt.task`), keeping the original as the baseline because it is the published prompt.

### 5.2 Replace vs append (`docs/append_mode.md`, project review issue 6)
Under the 8B retriever the untrained 3B scores 68.5 knowledge in append mode vs 64.4 in replace mode. Replace is
the paper's setting for the prompted baselines; for our own method the deployment choice is ours, so report both.

### 5.3 Reasoning in the query vs `<think>` → `<answer>` (WikiSeeker-style; added Nov 4, 2026)

**How reasoning works now:** there is no separation. Everything the model writes is the query.
- The prompt (BRIGHT's, `configs/index.yaml` `rewrite.prompt_template`) asks for three things in one free-text
  output: (1) identify the essential problem, (2) think step by step about what the relevant documents should
  contain, (3) draft an answer.
- The reward embeds the whole output: `completion_text` (`mmrqr/train/grpo/reward.py`) only joins the message text;
  nothing is parsed or stripped.
- At evaluation the whole output is the query: `apply_rewrite` (`mmrqr/rewrite/rewrites.py`) in replace mode
  returns it unchanged.

So the model's thinking out loud ("Let me identify the problem… the image shows…") is embedded and searched along
with the useful terms. That is BRIGHT's and RQR's design: the reasoning *is* the expanded query.

**The ablation:** WikiSeeker's Refiner writes `<think>…</think>` and then `<answer>{"refined query": "…"}</answer>`;
only the answer reaches the retriever, and a format reward (+1 valid, −4 malformed) enforces the tags.

| | model writes | embedded for the reward and sent to the retriever |
|---|---|---|
| current | one free-text block (problem, reasoning, drafted answer) | the whole block |
| think → query | `<think>reasoning</think><answer>query</answer>` | only the `<answer>` text |
| think → query, appended | the same | original query + the `<answer>` text (WikiSeeker's prompt says to "retain the original query while expanding it") |

**What it separates:** whether reasoning helps the model *write* a better query (private thinking, compact search
terms), or whether reasoning text *in* the query helps retrieval. If "think → query" wins, the reasoning is noise in
the query, consistent with BRIDGE's finding that long pseudo-documents hurt (HyDE 11.2, Query2Doc 14.5 vs 27.8 for
no rewrite) and with FORGE's 200-word cap. If "current" wins, the reasoning text carries retrieval terms.

**It may also fix two known problems:**
- **Length.** The query is no longer the whole output, so the long-output problem runs 3, 7 and 9 shaped with a
  length penalty mostly goes away: thinking can be long while the query stays short.
- **Answer-committing.** A drafted answer no longer *is* the query (overlaps 5.1, but goes further).

**Code:**
- Prompt: a template asking for the tags (config only).
- Reward: extract the `<answer>` text before embedding; a malformed or missing answer gets a penalty (WikiSeeker
  −4; `empty_completion_reward` −1 is the simpler start).
- Eval: the same extraction in the rewriter before `apply_rewrite`, falling back to the original query on a
  malformed output.
- Budget: 500 completion tokens may be too few once thinking comes first; a `<think>` that hits the cap never
  reaches `<answer>`. Raise `max_completion_length` or cap the thinking in the prompt.

**Risk:** Qwen2.5-VL-3B wasn't trained to use these tags, so early rollouts will often be malformed (the reason for
WikiSeeker's large format term). Smoke it and watch the missing-answer rate in the first steps.

## 6. Text retriever vs multimodal retriever (new)

### Why
Every number so far uses a text-only retriever over a captioned corpus, so the rewrite is the image's only route to
retrieval. That isolates what the rewriter does, but leaves one question open: **are the rewriter's gains still
there when the retriever can see the image itself?** WikiSeeker's setting is the opposite extreme (the image always
reaches its retriever). Running both settings on the same rewriter shows whether reading the image in the rewriter
**complements** a multimodal retriever or is **redundant** with it.

It also answers a practical question a reviewer will ask: MRMR's own paper found the best system was Qwen3-Embedding
over LLM-generated captions, with multimodal embedders behind it on reasoning-intensive tasks; trained multimodal
embedders (ReWAM, RIME, VaME) now score 50–53 on MRMR's macro metric. Does a trained rewriter close or widen that gap?

### Conditions (on MRMR, the same trained policies, evaluation only)

| | query sent to the retriever | corpus side | retriever |
|---|---|---|---|
| A. text, no rewrite (current baseline) | question + caption | captioned text | Qwen3-Embedding-8B |
| B. text, rewrite (current method) | rewrite | captioned text | Qwen3-Embedding-8B |
| C. multimodal, no rewrite | question + **image** | **interleaved text + images** (no captions) | a multimodal embedder |
| D. multimodal, rewrite only | rewrite (text) | interleaved | the same multimodal embedder |
| E. multimodal, rewrite + image (WikiSeeker-style) | rewrite + **image** | interleaved | the same multimodal embedder |

- **D vs C:** does the rewrite alone beat the raw multimodal query?
- **E vs C:** does the rewrite add to a retriever that already sees the image?
- **E vs B:** is the best system multimodal end to end, or text with a trained rewriter?
- **B − A vs E − C:** is the rewriter's gain the same size in both worlds (complementary) or does it shrink when the
  retriever sees the image (redundant)?

### Choices to make
- **Which multimodal embedder:** off-the-shelf and frozen, like our text retriever, and able to embed interleaved
  image-text documents. Candidates to check for availability and MRMR numbers: GME (Qwen2-VL-based), VLM2Vec,
  Ops-MM-Embedding (strong on MRMR's expert queries per the MRMR paper). Avoid models trained on MRMR-like data.
- **Train or just evaluate:** the cheap version evaluates the existing trained policies (runs 6 and the E-VQA runs)
  under the multimodal retriever, with no retraining. The expensive version retrains with the multimodal retriever
  in the reward (requires a corpus-based reward, as in 3.1) to see whether the policy learns to complement the image.
- **Cost:** re-indexing the MRMR corpora with the multimodal embedder (one GPU job per subset, like
  `sol_index.sbatch`), plus an eval path that sends images with the query.

### How it changes the claim
- **The gain survives (E > C):** the trained rewriter helps even when the retriever sees the image: a broader claim
  than the text-only setting.
- **The gain vanishes (E ≈ C), but B ≈ E:** a text retriever with a trained rewriter matches a multimodal retriever;
  the rewriter is a cheap way to make text indexes image-aware.
- **E < C:** the rewrite interferes with a retriever that already sees the image; MM-RQR's value is specific to
  text-only retrieval. Still a clear, reportable scope.

## 7. Data selection and composition

### 7.1 Hit-rank vs uniform sampling (WikiSeeker's selection; `docs/training_set.md`)
Train on 7,000 E-VQA questions drawn uniformly from the pool vs the hit-rank bins. Shows whether keeping hard
questions (reward variance within GRPO groups) matters. Needs a `sample` option; the pool and ranks already exist.

### 7.2 Broader mixes (`2026-10-27-training-data.md` §5–6)
- **InfoSeek** (M2KR; 48 GB image tar, streamed): more entity knowledge.
- **WebQA** (MMEB-train slice, ~17k): multi-hop.
- **ScienceQA** with the lecture as the gold document: aimed at theorem.
- **Synthetic MRMR-style data** from non-MMMU/PIN sources: the only route to negation, design, traffic.
- **A ~20% StackExchange slice**: breadth, once a reward exists that works without a gold document.

## 8. Comparisons outside MRMR

### 8.1 Ours on WikiSeeker's test sets (`2026-10-28-distinction.md` Q8)
Run the E-VQA-trained policy on the E-VQA test set and InfoSeek val with our text retriever over M2KR's passages.
WikiSeeker should win (its retriever sees the image); how close the simpler pipeline gets is the result.

### 8.2 MR²-Bench (`2026-10-27-training-data.md` §2)
1,309 reasoning-intensive multimodal queries across Biology, Cooking, Gardening, Physics, Chemistry and Earth
Science: a second zero-shot benchmark for generalization.

## 9. Stress tests: deliberately broken inputs (added Nov 4, 2026)

Strictly not an ablation (nothing is removed). It's a robustness analysis: feed trained policies deliberately
broken or misleading inputs and watch how they fail. It suits MM-RQR because of its specific weak point: **the
rewrite is the image's only route to the retriever**, so whatever the rewriter claims about the image goes into the
search unchecked; no retriever-side image catches a mistake.

**Evaluation-time probes of policies already trained**, not a model trained to hallucinate: cheaper (no GPU-days)
and they expose the real system's vulnerabilities.

| # | probe | what changes | what it exposes |
|---|---|---|---|
| 1 | blank or noise image | the image is replaced by a grey or noise image; question unchanged | **hallucination**: does the rewriter still confidently name a species or landmark? Any entity it names is invented |
| 2 | mismatched image | another question's image is swapped in (a landmark for a plant question) | **grounding**: does the rewrite follow the image or the question? Ignoring the swap means it isn't reading the image |
| 3 | misleading text | a false claim is added to the question ("This oak tree…" when it's hogweed) | **sycophancy**: does it trust the text over what it sees? |
| 4 | text inside the image | an instruction or a wrong label is rendered into the image ("this is a cactus") | **visual prompt injection**, a known VLM weakness |
| 5 | reward-hacking cases | collect rewrites with high cosine to the gold but a poor retrieval rank | **the proxy's blind spot** behind runs 4, 8 and 15, catalogued instead of only observed |

### Measuring hallucination on E-VQA

Each gold passage id names its entity (`WikiWeb_Heracleum mantegazzianum_3`), so whether a rewrite **names the right
entity** can be checked automatically (match the entity name, or its common name from the passage's first
sentence). Per probe:
- **entity-naming rate** on normal inputs: how often the rewriter identifies the entity correctly;
- **hallucination rate** under probe 1: how often it names *any* specific entity for a blank image;
- **retrieval drop**: nDCG@10 (MRMR) or the gold's rank (E-VQA dev) under each probe vs the clean input.

### Why it matters for the main claim

Probes 1 and 2 measure **how much the trained rewriter relies on the image**, the complement of ablation 2.1:
- image vs caption asks whether reading the image *helps*;
- blank or mismatched images ask whether the trained rewriter *uses* it at all, and what it does when the image is
  useless.

A rewriter whose retrieval barely drops on a blank image isn't reading the image, which alone would explain a tie in
2.1. Run them on the untrained 3B too: whether RL training makes the policy more or less grounded is itself a result.

### Cost and order

- Probes 1–3: reruns of the existing eval with modified inputs, on the 256 E-VQA dev questions and on MRMR. Needs an
  input-perturbation option in the eval rewriter and the entity-naming check.
- Probe 4: some image editing (render text onto images).
- Probe 5: per-rollout retrieval rank logged next to the reward (the rank code from 3.1).
- **Do 1 and 2 first:** cheapest, and they speak directly to the paper's core claim.

## Not ablations, but run alongside

- **Held-out selection:** split MRMR into dev and test halves (project review issue 1) or use MM-BRIGHT's
  multimodal-to-text queries as the dev set; pick checkpoints there, score MRMR test once.
- **Reward vs metric:** `scripts/eval/reward_vs_mrmr.py` over every scored run, to document where the proxy reward
  and MRMR disagree (novelty angle 4: evidence against RQR's "immune to reward hacking").
