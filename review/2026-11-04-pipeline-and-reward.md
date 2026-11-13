# The E-VQA pipeline, why the gold document, and where MM-RQR's reward sits in RL (Nov 4, 2026)

Related docs in `review/`: `suggestion.md` (what to train on), `SOL-build-evqa-dataset.md` (building it on Sol),
`2026-10-28-distinction.md` (WikiSeeker vs MM-RQR). The build itself is described in `docs/training_set.md`.

---

## Q1. What is the pipeline, end to end?

**A. Build the training set** (once; on Sol Nov 3–4, 2026)

1. **`pool`:** pick 20,000 train + 512 dev candidate questions from E-VQA (M2KR) and download their images.
   Done: 19,999 + 512 questions, 20,509 images, 1.9 GB, ~21 min (one image lost to an HTTP 504).
2. **Caption:** describe each image in text with the index captioner (Qwen2-VL-2B). The policy sees the image, but
   the reward needs a text version of the original query ("question + caption") as its baseline.
3. **`sample`:** rank each candidate's gold section under the reward embedder, keep ~7k weighted toward hard
   questions (WikiSeeker's bins), and write `data/evqa/train.jsonl` and `dev.jsonl`.

**B. Train the rewriter with GRPO on Sol.** Run 6's recipe (full weights, lr 1e-6, no length penalty, 300 steps),
changing only the data:

```bash
sbatch scripts/grpo/sol_train.sbatch --run-name 3b_full_evqa --set paths.train_data=data/evqa
```

For each question the policy writes 16 rewrites. Each rewrite is scored by how close it lands to the gold
Wikipedia section, and GRPO moves the policy toward the better ones. Claim the row in the Queue table of
`docs/grpo_runs.md` first.

**C. Evaluate on MRMR.** The training job submits its eval at a clean finish. The eval rewrites every MRMR query,
retrieves with the frozen Qwen3-Embedding-8B, and scores nDCG@10 per subset. This is the number that counts; the
training reward is only a proxy.

**D. Compare (the experiment).**

| run | data | MRMR knowledge |
|---|---|---|
| run 6 (done) | StackExchange | 67.7 |
| new run | E-VQA | ? |
| untrained 3B | none | 64.4 |

"The data was the problem" needs the E-VQA run to beat run 6 by more than seed noise. Runs 16 and 17 moved one
recipe by ~4 knowledge points on a seed alone, so each data source needs two seeds. Then the E-VQA run at 5–10× the
steps (scale), and the caption-only ablation (does reading the image matter).

---

## Q2. Why do we need a gold set at all?

**RL needs a score for every attempt.** GRPO samples 16 rewrites of a question, scores each, and pushes the policy
toward the higher-scoring ones. With no score there is nothing to learn from.

**The score has to say whether a rewrite helps retrieval,** and that requires knowing which document a search
*should* return. The gold section is that document. The reward (unchanged from the StackExchange runs):

```
reward = cos(rewrite, gold section) − cos(original question + caption, gold section)
```

The second term is constant per question, so under GRPO's group normalization only the first term ranks the 16
rewrites (`2026-10-27-project-review.md`, issue 6).

**The gold is a destination, not a gold rewrite.** Nobody wrote an ideal query, and we don't want one: the policy
should find whatever wording works for this frozen retriever rather than imitate a human's idea of a good query.
BRIDGE's supervised rewriter scored below its RL one (28.5 vs 29.7) for this reason.

**Why the choice of gold mattered.** On StackExchange the gold was the accepted answer, so the reward paid rewrites
for sounding like an answer, and run 15's policy learned to commit to a short answer. MRMR's gold documents are
reference passages. E-VQA's gold is an encyclopedia section, so the policy is paid for queries that look like a
search for a reference document.

**Two more jobs the gold does here:**
- **Picking training questions:** the gold's rank under the original query measures how hard each question is
  (`sample` keeps mostly hard ones, so the 16 rewrites get rewards that differ).
- **Dev monitoring:** the same reward on 256 held-out questions shows whether training is improving before the
  expensive MRMR eval.

---

## Q3. Is this like RLHF, where (query, good, bad) go into training and then GRPO optimizes against a reward model?

Close, but **MM-RQR skips the reward-modeling stage.**

**Standard RLHF has two stages:**
1. **Train a reward model** on human preference pairs (prompt, chosen, rejected). The pairs are used only here.
2. **Optimize the policy** (PPO or GRPO): the policy generates, the trained reward model scores, the policy updates.
   The policy never sees the pairs.

**MM-RQR has only stage 2.** Its "reward model" is not trained: a frozen off-the-shelf embedder plus the gold
document, combined by a fixed formula. That is closer to **RL with verifiable rewards (RLVR)**, as in math RL
("does the answer match the reference?"); ours asks "does the rewrite land near the reference document?".

| | RLHF | MM-RQR |
|---|---|---|
| what defines "good" | human preference pairs | the gold document |
| reward model | trained on those pairs | not trained: frozen embedder + cosine to the gold |
| what the policy generates | a response | a rewritten query |
| bad examples | the rejected response in each pair | none in the current reward |
| optimizer | PPO, or GRPO | GRPO (VGPO in runs 18–19) |

The gold plays the role the reward model plays in RLHF: it makes scoring possible. It is not an example the
policy imitates. Bad examples would enter with the rank reward in `suggestion.md` (the gold's rank among ~100 hard
negatives), as distractors to rank against, not as rejected responses.

The method where good and bad examples go straight into the policy is **DPO**: no reward model, the policy trains
directly on fixed (prompt, chosen, rejected) pairs.

---

## Q4. So there is "model-based RLHF" and a complementary category?

Roughly, with one naming caveat: in RL, **model-based RL** means an agent that learns a model of its environment
(planning, world models). For this distinction say **learned reward** vs **rule-based / verifiable reward**.

**Axis 1: where the reward comes from.**

| reward source | how "good" is decided | examples |
|---|---|---|
| learned reward model | a model trained on human preference pairs | classic RLHF (InstructGPT) |
| AI-judged | a strong LLM scores or compares outputs | RLAIF, Constitutional AI, LLM-as-judge rewards |
| rule-based / verifiable | a program checks against a reference | math answer matching, unit tests (RLVR; DeepSeek-R1's math and code rewards) |
| frozen-model proxy | an untrained off-the-shelf model compares the output with a reference | **MM-RQR**, RQR: cosine to the gold under a frozen embedder |

MM-RQR sits between the last two: reference-based like RLVR, but scored by a pretrained model rather than an exact
check. That is also its weak point. The embedder is only a proxy for "the retriever finds the right document", and
runs 4, 8 and 15 raised the proxy while MRMR fell (reward hacking).

**Axis 2: how the policy learns from the signal.**
- **Online RL** (PPO, GRPO, VGPO): fresh samples are generated, scored, and the policy updated. Works with any reward
  source above.
- **Offline preference learning** (DPO and relatives): no reward function; the policy trains on fixed
  (chosen, rejected) pairs.

**In one line each:** MM-RQR is online RL (GRPO) with a frozen-embedder proxy reward against a gold reference.
Classic RLHF is online RL (PPO) with a learned reward model.

---

## Q5. What exactly is the rewriter model?

**Qwen2.5-VL-3B-Instruct**: a 3-billion-parameter vision-language model from Alibaba's Qwen team. It reads images
and text and writes text. It is the "policy" GRPO trains.

**What goes in:** the question with its image(s) placed where they appear (up to ~1M pixels each,
`max_pixels: 1003520`), followed by BRIGHT's rewriting prompt (`configs/index.yaml`, `rewrite.prompt_template`):

```
Task: retrieve relevant documents that help answer the question.
(1) Identify the essential problem in the query above (text and image(s)).
(2) Think step by step to reason about what should be included in the relevant documents.
(3) Draft an answer.
```

At evaluation the task line changes per MRMR subset (theorem, negation, design, traffic); training always uses the
knowledge line.

**What comes out:** free text (up to 500 tokens in training) that **replaces** the original query. That text alone
goes to the frozen text retriever. The image never reaches the retriever.

**How it is trained:**

| | desktop (5090, `configs/grpo.yaml`) | Sol (A100, `configs/grpo_sol.yaml`) |
|---|---|---|
| what is updated | a rank-16 LoRA on the language model's layers; the vision encoder stays frozen | every parameter (full fine-tune, RQR's setup) |
| learning rate | 2e-5 | 1e-6 |
| runs | 1–4, 17 | 6–9, 13, 15, 16, 18, 19 |

The E-VQA run uses the Sol column with run 6's recipe. Since commit `cb43cba` the Sol config carries run 3's length
penalty and unmasked truncation (run 7's recipe), so run 6 is reproduced with
`--set reward.length_penalty=0 grpo.mask_truncated_completions=true`.

**Related models, not to be confused with it:**
- **Qwen2-VL-2B-Instruct**: the captioner. It writes the image descriptions (Q6) and is never trained.
- **Qwen3-Embedding-0.6B / 8B**: the frozen embedders. The 0.6B scores the reward and ranks questions in `sample`;
  the 8B is the retriever at MRMR evaluation.

**A note on step (3), "Draft an answer."** Runs 8 and 15 concluded the StackExchange reward taught the policy to
commit to a short answer, and the prompt pushes the same way. It is BRIGHT's published prompt, so it stays as the
baseline; if the E-VQA runs show the same habit, a variant without step (3) is a cheap test (RIME found dropping a
forced answer helps retrieval).

---

## Q6. What was the captioning step for, if the rewriter reads the image?

It is for everything **around** the rewriter, never the rewriter itself. The text-only parts of the pipeline can't
take an image, so wherever they need the question as text, the caption stands in for the picture:

1. **`sample` (the main reason).** Ranking each candidate's difficulty means embedding the *original* query with a
   text embedder. The query is "question + caption", e.g. `[Image 1: a tall plant with white flowers] Is this plant
   poisonous?`. Without captions the ranks would measure "how hard without the image" instead of "how hard for the
   no-rewrite baseline".
2. **The reward's baseline term**, `cos(question + caption, gold)`. It is constant per question and cancels under
   GRPO's group normalization (Q2), so it doesn't change what the policy learns, but it is computed for every
   example and makes the logged dev reward readable (negative = worse than not rewriting).
3. **Later, the caption-only ablation.** These are exactly the captions the "reads a caption" condition would feed
   the rewriter instead of pixels (`2026-11-04-novelty.md`), so that ablation needs no new captioning.

**Not used:** as the rewriter's input during training. `make_example` (`mmrqr/train/grpo/data.py`) builds the
prompt from the question and image slots only; captions appear only in `original_query`.

**The other ~129k captions in the cache** (copied from Hector's) are a separate use of the same captioner: they
turn the **MRMR** corpus documents and queries into text so the frozen text retriever can index and search them at
evaluation.

So the pipeline is text-only everywhere except one spot, the rewriter. What that spot means, and how to test
whether it matters, is in `2026-11-04-novelty.md`, "The image-vs-caption question in detail".
