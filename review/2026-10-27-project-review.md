# MM-RQR: a review of the project, as the instructor would read it

CSE 576, Team 2, Project 11. Written Oct 27, 2026, against the repo at commit `9691848`.

## Scope and method

**Read in full:**
- **Proposal:** `proposal/latex/acl_latex.tex`, `custom.bib` and the start of `proposal/README.md`.
- **Top-level notes:** `README.md` and `STATUS.md`.
- **Docs:** every file in `docs/`: `results.md`, `grpo_runs.md`, `append_mode.md`, `retrieval_reward.md`, `training_set.md`, `team.md` and `sol.md`.
- **Reports:** `reports/2026-10-26-sol-update.md`.
- **Code:**
  - training: `mmrqr/train/grpo/{reward,data,run}.py`
  - shared: `mmrqr/common/{evaluation,embedding,text_assembly,chat}.py`
  - retrieval and rewriting: `mmrqr/index/retrieval.py`, `mmrqr/rewrite/{rewrites,prompted_vlm}.py`
  - scripts: `scripts/eval/eval_stage2.py`, `scripts/grpo/03_eval_policy.sh`, and the header of `scripts/eval/reward_vs_mrmr.py`
  - configs: `configs/{index,grpo,grpo_sol}.yaml`

**Skimmed:**
- `scripts/eval/write_status.py`
- `mmrqr/train/stackexchange.py`
- the metric files under `results/`, including `results/rewrites_ablation/` from the `prompt-ablation` branch

**The course's project description.** `../Project#11.pdf`, the mentor's slides, sits outside the repo. Its
"Background Details" slide is the reading list the project is graded against.

**Papers.** `Research_papers/README.md` links all 19 papers the proposal cites. The PDFs themselves are gitignored
(`.gitignore`: `Research_papers/*.pdf`), so they exist only on the machine that downloaded them. Each paper was
fetched from its README link on arXiv and the repo's claims about it were checked:
- **Read in full (targeted questions over the whole PDF):** RQR / TongSearch-QR (2506.11603), MRMR (2510.09510),
  BRIDGE (2604.07201), BRIGHT (2407.12883), the reasoning-intensive retrieval survey (2605.00063), DeepSeekMath / GRPO
  (2402.03300).
- **Read at abstract level:** MM-BRIGHT (2601.09562), MMMU-Pro (2409.02813), ReasonEmbed (2510.08252), RaDeR
  (2505.18405), Retro* (2509.24869), Rank-R1 (2503.06034), Qwen2-VL (2409.12191), Qwen2.5-VL (2502.13923), Qwen3
  Embedding (2506.05176).
- **Not fetched:** BM25, DPR, Sentence-BERT, MTEB and RAG. These are standard background, cited only for one
  general sentence in the Introduction, which describes them correctly.
- **On the course reading list but missing from the repo:** *Frustratingly Simple Retrieval Improves Challenging,
  Reasoning-Intensive Benchmarks* (CompactDS, Lyu et al., arXiv 2507.01297) and *RAR-b: Reasoning as Retrieval
  Benchmark* (Xiao et al., arXiv 2404.06347). Both were located; neither is cited.

**Added analysis.** Paired bootstrap 95% confidence intervals of nDCG@10 differences, computed from the per-query
scores in the committed `metrics.json` files (5,000 resamples, seed 0; method in the appendix). The project had
never run a significance test.

**Not done.** The test suite (69 tests) was not run: this machine has no project environment, and vLLM does not
install on Windows.

## Verdict

- **Engineering: excellent.**
  - The pipeline is clean, resumable and configured from one file.
  - It agrees with the official MRMR evaluator to 5 decimals.
  - The gap to the paper on knowledge is explained and reproduced (69.3 vs the paper's 70.4).
  - The run notes are more careful than most published papers'.
- **Research claims: not yet defensible.**
  - All model selection happened on the test set, and no difference was tested for significance.
  - The strongest baseline is missing from the headline table.
  - The question that separates this project from BRIDGE (image vs caption) was never run.
- **Novelty: narrower than the proposal says.** The closest *method* (WikiSeeker: a 3B VLM, GRPO, a retrieval
  reward, Qwen3-Embedding) and the closest *task* (BRIDGE/FORGE on MM-BRIGHT) are different papers. MM-RQR sits in
  the gap between them. That gap is real, but it has to be stated as a four-part conjunction (see "Novelty" below).
- **The real result:** about +3 to 4 nDCG@10 on MRMR knowledge over the plain query. It is significant, but the
  untrained 7B prompted rewriter is better still. On theorem, design, traffic and negation, no trained rewriter
  beats the plain query.
- **Process:** one person wrote all 258 commits for a team of five.

## Significance check

Qwen3-Embedding-8B retriever, rewrite replacing the query, nDCG@10 × 100. Each cell is the mean paired difference
followed by its 95% CI.

| comparison | knowledge (555 q) | theorem (512 q) | design (88 q) | traffic (80 q) | negation (200 q) |
|---|---|---|---|---|---|
| run 3 − untrained 3B | **+2.8** [0.5, 5.0] | −0.4 [−2.0, 1.3] | **+42.1** [33.7, 50.4] | +3.2 [−3.5, 9.6] | **+4.5** [1.2, 7.9] |
| run 3 − no rewrite | **+3.6** [1.5, 5.7] | +1.2 [−0.3, 2.7] | **−14.4** [−20.5, −8.6] | −3.7 [−11.2, 3.9] | −1.3 [−3.8, 1.1] |
| run 6 − no rewrite | **+4.2** [2.0, 6.3] | +0.3 [−1.5, 2.0] | **−30.2** [−37.7, −22.7] | **−8.3** [−14.5, −1.9] | **−4.1** [−6.8, −1.5] |
| run 6 − run 3 | +0.6 [−1.3, 2.4] | −0.9 [−2.6, 0.8] | **−15.8** [−23.0, −8.9] | −4.6 [−11.5, 2.6] | **−2.8** [−5.6, −0.2] |
| **untrained 7B − run 3** | **+2.5** [0.4, 4.6] | **+2.0** [0.4, 3.5] | −2.1 [−8.8, 4.1] | +1.2 [−7.4, 9.8] | −0.4 [−3.4, 2.5] |
| untrained 7B − run 6 | +1.9 [0.0, 3.8] | **+2.9** [1.3, 4.4] | **+13.8** [6.9, 20.7] | +5.7 [−1.1, 12.6] | +2.4 [−0.0, 4.9] |

Bold marks a CI that excludes zero.

These intervals cover only the variation across queries. Training-seed variance and the decoding drift between
the A100 and the RTX 5090 come on top. Even so, they are already wider than the project's stated noise floor of
1 point (knowledge) and 4 points (design and traffic).

## Major issues, ranked

### 1. Every decision was made on the test set

MRMR is the only evaluation set:
- All 11 GRPO runs were scored on it.
- The leaderboard in `docs/grpo_runs.md` is ranked by MRMR knowledge and design.
- The rule "keep every 100th checkpoint" exists to pick checkpoints by MRMR.
- `scripts/eval/reward_vs_mrmr.py` chooses between reward designs using MRMR's gold documents.

So every number reported as "best" is the best of 11 picked on test labels, and is biased upward.

**Fix now:**
- Split MRMR into dev and test halves, stratified by category.
- Freeze the test half, do all selection on the dev half, and score on the test half once at the end.
- Or move development to MM-BRIGHT, which has test queries only and so works as a dev set (issue 6).

### 2. The strongest baseline is missing from the headline table

- **The 7B is the strongest rewriter.** Under the 8B retriever, the untrained Qwen2.5-VL-7B scores 69.6 knowledge, 51.4 theorem and 55.2 design (`results/rewrites_ablation/v0/`). The proposal's Table 2 shows these numbers.
- **The tables leave it out.** `scripts/eval/write_status.py` reads only `results/rewrites/`, so the README's 8B table and `docs/results.md` have no 2B or 7B row.
- **The report overclaims.** The Oct 26 Sol report calls run 6's 67.7 "the best knowledge score of the project". It isn't, and run 6 vs run 3 is a statistical tie (+0.6, CI [−1.3, 2.4]).

The 3B-vs-3B comparison is the fair one for the method, but the 7B row belongs in every table.

### 3. The statistics do not support the story the run notes tell

- **No real noise estimate.** The noise floor comes from re-running evaluation, not from training seeds. No confidence interval is reported anywhere.
- **One seed for everything.** Every run uses `seed: 0`, so every run trains on the same 600 questions in the same order.
- **Design depends on the GPU.** Design moves 6 to 9 points between the A100 and the 5090 for the same weights (run 6: 41.5 vs 35.7; run 13: 31.7 vs 22.8). Yet design, with 88 queries, is the "do no harm" selection criterion.
- **Stories, not findings.** Single-seed causal claims are presented as findings, for example "length was never the mechanism" and "the LoRA's limited capacity kept the drafted-answer content". The second-seed run (queue row 11) is still unclaimed.
- **The 1-point noise floor on knowledge is too small.** The bootstrap CI half-width on knowledge alone is about 2 points.

### 4. Training is tiny compared with the method it reproduces

- **Our runs.** Each run is 300 steps × 2 prompts = **600 questions**, under 1% of the 70,548 built. Two prompts per optimizer step also makes each gradient step very noisy.
- **RQR.** RQR trained on about 10k to 30k questions, at batch 16 per device, for 16 hours (1.5B) to 48 hours (7B), with full fine-tuning.
- **Consequence.** "The reward is wrong" and "the data is wrong" can't be separated from "it didn't train long enough". The ~20-hour training-set build is almost unused.

### 5. The core research question was never tested

The proposal's Objective 4 asks "Does reading the image outperform reading its caption?", and the proposal names
this as the difference from FORGE ("Ours reads the image itself"). `proposal/README.md` (rows B2 and line 301)
shows the comparison was dropped from the abstract on purpose: "copying FORGE's caption-only policy would remove
our difference from it."

Without that ablation there is no evidence the image input matters. It is cheap: train run 6's recipe with captions
in place of images and score it on the same retrievers.

The novelty analysis below raises the stakes. Reading the image is the only element that separates MM-RQR from its
closest-task neighbour (FORGE). So this ablation isn't one analysis among several; it defines the paper.

### 6. The reward problem and the data problem were foreseeable, and a fix already exists

- **The subtracted baseline does nothing.**
  - The reward is cos(rewrite, answer) − cos(original query, answer).
  - The second term is a constant for each question. DeepSeekMath defines the GRPO advantage as "normalized by subtracting the group average and dividing by the group standard deviation", Â = (rᵢ − mean(r)) / std(r), over the 16 rollouts of that question. The constant therefore cancels exactly, and the effective reward is just cos(rewrite, answer). (RQR's reward has the same property; it just doesn't matter there.)
  - The comments saying the policy is "rewarded only when it beats the caption" (`mmrqr/train/grpo/reward.py`, `configs/grpo.yaml`) are misleading.
  - This also explains the reward check's own observation that "the reward's sign means nothing".
- **The training targets don't match the benchmark, but that is not the whole story.**
  - Run 15 concludes that StackExchange accepted answers (short, one claim) are not like MRMR's gold documents (long, explanatory).
  - BRIGHT's own StackExchange gold documents are not accepted answers either: they are passages from the web pages linked in the answers.
  - However, RQR trained on the same kind of target (accepted answers from the same H4 dump) and still gained on BRIGHT: BM25 rose from 14.5 to 27.9 with its 7B rewriter. So "the data is the gap" is at most half the explanation. RQR's scale (issue 4) is the other half, and the project hasn't ruled it out.
  - BRIDGE says it trains FORGE with GRPO on "the MM-BRIGHT training split", with a reward computed from real retrieval (nDCG@k from LENS over the corpus).
  - **Correction (checked later on Oct 27):** the public MM-BRIGHT release (`mm-bright/MM-BRIGHT` on Hugging Face) has no training split. It holds only test queries, split per domain. BRIDGE doesn't say how many training queries it used or where they came from. So MM-BRIGHT can't be our training set.
  - It can be our **development set**. It is StackExchange-sourced and multimodal, has real gold documents, and our training set already excludes its posts. That would fix issue 1 (selection on MRMR) without new data collection.
  - Datasets that can be trained on (E-VQA, InfoSeek, M2KR, WebQA and others) are compared in `review/2026-10-27-training-data.md`.
- **Append mode was set aside too early.**
  - Under the 8B retriever, the untrained 3B in append mode scores 68.5 knowledge and 11.1 negation, against 64.4 and 5.3 in replace mode (`docs/append_mode.md`).
  - Replace is right for the prompted baselines, because it is the paper's setting. For the project's own method the deployment choice is ours, so report both.

### 7. Training and evaluation use different prompts

- **One task line in training.** Training always uses the knowledge task line ("retrieve relevant documents that help answer the question").
- **Different instructions at evaluation.** Theorem, negation, design and traffic are evaluated with task instructions the policy never saw during training.
- **Different length limits.** Evaluation allows 1,024 new tokens (`rewrite.max_new_tokens`), while training capped rewrites at 500.

So no gains should be expected on four of the five subsets. Present them as out-of-distribution transfer, not as
part of the main claim.

## The proposal

- **Two sets of baseline numbers are mixed.** The no-rewrite row in Table 2 (63.4 / 71.3 / 56.9) differs from the repo's (63.6 / 71.7 / 57.0). Figure 1's deltas are computed against the first.
- **Naming.** The abstract says "FORGE" while Related Work says BRIDGE. Use one name and say FORGE is the rewriter inside BRIDGE.
- **The reward embedder.** "The model that scores the reward is from the same family as our retriever" is listed as one of the three changes from RQR. Run 15 has since shown the choice of reward embedder makes no difference on MRMR.
- **Missing related work.**
  - Two papers on the course's own reading list (`Project#11.pdf`) are not cited: CompactDS ("Frustratingly Simple Retrieval…", 2507.01297) and RAR-b (2404.06347). RaDeR, which the proposal does cite, is evaluated on RAR-b.
  - The standard query-expansion and RL-rewriting work is missing: HyDE, Query2doc, Rewrite-Retrieve-Read and DeepRetrieval. DeepRetrieval used a retrieval-based RL reward, the idea run 13 tried.
  - The survey the proposal cites lists more query-side methods it doesn't discuss: ConvSearch-R1 (RL with a cold-start SFT stage), ThinkQE and DIVER's query expander.
- **The novelty claim does not hold as written.** See the next section.
- **Expected Contributions is vague.** "Floor-level intelligence" isn't connected to anything the project measures.
- **A finding worth writing up.** RQR states its reward is "inherently immune to reward hacking". Runs 4, 7, 8 and 15 show the dev reward rising while retrieval falls. That is a real contribution, but only after issues 1 and 3 are fixed.

The sentence-by-sentence check of the whole proposal is in `review/2026-10-27-proposal-validation.md`. It was run
against the submitted PDF (`../Team_2___Project_Proposal.pdf`), which matches `proposal/latex/acl_latex.tex` word
for word.

## Novelty: the closest method and the closest task are different papers

### What the proposal claims

The Introduction says the rewriter "has to be a small vision language model (VLM) that reads the images directly,
and it must be trained without human-written reasoning, and it must generalize to MRMR, which provides no training
data", and then: "No existing method satisfies these requirements. … the multimodal version reasons over captions
instead of images (BRIDGE)." The Method section adds: "FORGE … is the closest prior work."

Across the whole document the proposal commits to five requirements:

| | requirement | where it is stated |
|---|---|---|
| R1 | a small VLM that reads the query images directly | Abstract, Introduction, Objective 1 |
| R2 | trained without human-written reasoning (an automatic reward) | Abstract, Introduction, Objective 2 |
| R3 | no training data from the target benchmark; must transfer to MRMR | Introduction ("must generalize to MRMR") |
| R4 | writes a text query for a fixed, off-the-shelf retriever | Abstract, Objective 1, Related Work; **not** in the Introduction's list |
| R5 | the task is reasoning-intensive retrieval | title, Introduction framing |

### Prior work splits along two axes

Prior work does not line up behind one "closest" paper. It splits along two separate axes:

- **Method:** what is trained, how, and on what input.
- **Task:** what it is evaluated on.

Placed on those two axes:

| | **same task** (reasoning-intensive multimodal retrieval) | **different task** (entity-knowledge VQA, web search, image matching) |
|---|---|---|
| **same method** (a VLM reads the image, trained with GRPO, writes a text query for a retriever) | *nobody, which is MM-RQR's gap* | **WikiSeeker** (2604.05818): Qwen2.5-VL-3B, `<think>` then a refined query, GRPO with a retrieval reward, Qwen3-Embedding-0.6B in its retriever; E-VQA / InfoSeek. Also Region-R1, GRAPE, MMSearch-R1, DeepMMSearch-R1 |
| **different method** | **BRIDGE / FORGE** (2604.07201): a *text* LLM over GPT-4o captions, GRPO with an nDCG reward, trained in-domain; MM-BRIGHT. Also **RIME, ReWAM, VaME, LaME, UME-R1, Embed-RL**: VLM rewriting or reasoning, mostly with RL, scored on MRMR itself (46.8 to 53.3 on its macro metric), but inside a *trained* embedding model, not a fixed retriever. Also, prompted (not trained) at the query stage over GPT-4o or GPT-5 captions or images: HIVE, MARVEL, VISA-Agent, MEMORA (Oct 2026), MR²-Bench's GPT-5 rewriting, and MRMR's own prompted rewriting | (not relevant) |

Read the table this way:

- **WikiSeeker is the closest method.**
  - It has R1, R2 and R4 with essentially our architecture.
  - It fails R3, because it is rewarded against in-domain gold Wikipedia documents.
  - It fails R5, because its task is entity lookup, not reasoning-intensive retrieval.
  - It appeared on Apr 7, 2026, six months before the proposal, and the proposal doesn't cite it.
- **FORGE is the closest task.**
  - It works on reasoning-intensive multimodal retrieval (MM-BRIGHT) and has R2 and R4.
  - It fails R1, because it reads captions and never the image.
  - It fails R3, because it trains on in-domain MM-BRIGHT data.

> [!CAUTION]
> **🚩 FORGE's train/test separation is unverifiable.** BRIDGE trains FORGE on "the MM-BRIGHT training split" and
> evaluates on "2,803 queries", which is the entire public benchmark (the HF card lists 2,803 total and no train
> split; the paper's code repo is empty). Either the training questions overlap the test questions (test
> contamination: the GRPO reward is nDCG of the *gold* test document), or they are unreleased questions from the
> same distribution (in-domain training against zero-shot baselines). Even so, the RL rewriter only ties zero-shot
> GPT-4o (29.7 vs 29.6). **For us:** this is the cleanest contrast with our closest-task neighbour. MM-RQR trains on
> separately built StackExchange data and evaluates zero-shot on MRMR. State it factually in the paper ("no
> disjointness is reported"), not as an accusation. Full evidence, both readings, and two smaller inconsistencies
> (track size, answer-image captions): `review/2026-10-27-training-data.md`, under "BRIDGE / FORGE".

- **RIME, UME-R1 and ReWAM share both our task and our benchmark.**
  - They meet R1, R2, R3 and R5, and they even report MRMR numbers.
  - They fail only R4, because the retriever is what they train.
  - The Introduction's three-requirement list leaves R4 out, so under that list as written these papers already
    satisfy "these requirements".

A Google Scholar check of "Multimodal reasoning intensive retrieval" (page 1; later pages were blocked) found
nothing that fills the empty cell. The newest additions (MEMORA, MARVEL and VISA-Agent, all from the MM-BRIGHT
group) use prompted GPT-4o at the query stage, not a trained rewriter. Details are in
`review/2026-10-27-training-data.md`, part 2.

So the proposal's two sentences are wrong in a specific, fixable way:
- **"The multimodal version reasons over captions instead of images"** is false. WikiSeeker, GRAPE, MMSearch-R1 and
  DeepMMSearch-R1 all train VLMs that see the image.
- **"FORGE is the closest prior work"** is half right. FORGE is the closest on task; WikiSeeker is closer on method.

### What MM-RQR's novelty actually is

MM-RQR's novelty is the empty cell: a WikiSeeker-style method applied to a FORGE-style task. Written as a
conjunction, all of these at once:

1. **The policy reads the raw image.** Not FORGE, RQR or HIVE.
2. **It writes a text query for a frozen off-the-shelf text retriever.** Not RIME, UME-R1 or ReWAM (trained
   embedders), and not Region-R1 (image crops for reranking).
3. **No relevance labels from the target domain.** Not WikiSeeker, FORGE, Region-R1 or GRAPE.
4. **Evaluated with retrieval metrics on reasoning-intensive multimodal retrieval.** Not WikiSeeker or Region-R1
   (entity knowledge VQA), and not MMSearch-R1 or DeepMMSearch-R1 (answer accuracy in web search).

This is defensible, but it is narrow, and two things erode it:

- **Element 3 conflicts with the data fix.** The training-data analysis (`review/2026-10-27-training-data.md`)
  recommends gold-document data such as E-VQA and InfoSeek, because every RL rewriter that works trains against gold
  documents. If the team adopts it, element 3 is gone, and MM-RQR becomes "WikiSeeker's method, evaluated on MRMR".
  That is still a contribution, as a transfer study, but it has to be framed as one. Decide which matters more
  before the final report.
- **Element 1 is unverified.** The proposal's whole distinction from FORGE is that our rewriter reads the image. Our
  own results don't yet show that this matters (issue 5).

### What the nearest neighbours teach, read in full

WikiSeeker, BRIDGE and RIME were read in full (`review/2026-10-27-training-data.md`, part 2). Four lessons apply
directly:

- **WikiSeeker's reward** is tiered by the gold document's rank in a real top 200 (+4 for rank 1–5 down to +0.1,
  −2.5 for a miss). Its 7,000 training questions are **sampled by how badly the base retriever does on them**.
  That is the dense signal run 13 lacked.
- **BRIDGE's RL rewriter barely beats zero-shot GPT-4o** (29.7 vs 29.6). Long pseudo-documents (HyDE 11.2,
  Query2Doc 14.5) fall far below the raw query (25.4), and a 3B backbone beats the 7B. Its training split is
  undisclosed, so its train/test separation can't be verified.
- **RIME shows that forcing a committed answer hurts retrieval** (rewriting without an answer beats chain-of-thought
  by 4.4 points). This independently supports the run-15 diagnosis.
- **All three train on far more questions than our 600 per run.** That supports issue 4.

### What this means for the remaining work

- **The image-vs-caption ablation defines the paper.** It is the experiment that separates MM-RQR from its
  closest-task neighbour (FORGE), and no prior work runs it under fixed conditions. Issue 5 moves to the top of the
  list.
- **Evaluating on MRMR's theorem and contradiction subsets separates us from the closest-method neighbour
  (WikiSeeker),** whose task is entity lookup. The transfer result is a finding even when it is negative, as it is
  so far.
- **The reward/metric divergence** (dev reward up, retrieval down, against RQR's "immune to reward hacking") is
  the third empirical contribution, and no neighbour reports it.
- **In the final report**, state all four elements in the Introduction where the claim is made, and name both
  neighbours next to it: WikiSeeker as the closest method, FORGE as the closest task. Cite RIME, UME-R1 and ReWAM as
  the work that shares our benchmark but trains the retriever.

## Code findings (all minor; the code quality is high)

- **The committed config isn't the best run's.** `configs/grpo.yaml` holds run 4's settings (`run_name: 3b_len600`, `beta: 0.02`, `max_steps: 600`). Run 3's config survives only in commit `84af5bd`, and no resolved config is saved under `results/grpo/<run>/`, so a reader can't reproduce the best run from the results folder.
- **Silent fallback.** When a rewrite is missing or empty, `apply_rewrite` (`mmrqr/rewrite/rewrites.py`) uses the original query instead. The count is logged but not written to `metrics.json`, so a failing policy could quietly inherit no-rewrite scores.
- **One seed everywhere.** `seed: 0` is used for every run, and the data order is the same in every run.
- **Training and evaluation settings differ.** See issue 7: one task line in training, five at evaluation, and 500 vs 1,024 tokens.

## How the project's paper claims check out

| claim in the repo | what the paper says | status |
|---|---|---|
| RQR: 16 rollouts, lr 1e-6, KL 0.008, 500 tokens, full fine-tuning | same | correct |
| RQR's reward is a gain over the original query | yes; scored with bge-base-en-v1.5 | correct |
| RQR capped questions per category at 1,500 | V2 data: ≤1,500 per category, ~30k total (V1: ≤1,200, ~10k) | correct |
| MRMR: 1,435 queries, rewrites replace the query | same | correct |
| MRMR 8B reference: knowledge ~68.0, theorem ~47.3 | means of Table 3 categories: 68.0, 47.3 | correct |
| MRMR negation differs from ours | the paper scores Hit@1 over 4 candidates per query | correctly disclosed in the proposal |
| FORGE reads query text plus a GPT-4o caption, not the image | same; Qwen2.5-7B, GRPO with an nDCG@k reward from real retrieval | correct |
| FORGE's training data | "the MM-BRIGHT training split", with no size or source given; the public release has no train split | not mentioned in the repo; not usable by us |
| MM-BRIGHT: 2,803 queries, 29 domains | same | correct |
| BRIDGE's backbone ablation | a 3B text rewriter (30.4) does as well as a 7B (29.7) | not mentioned; supports staying at 3B |
| the rewriter prompt is BRIGHT's three steps | BRIGHT: "(1) Identify the essential problem in the post. (2) Think step by step to reason about what should be included in the relevant documents. (3) Draft an answer." The trace replaces the query, worth up to +12.2 nDCG@10 | correct (ours says "query" for "post" and adds a task line) |
| BRIGHT's StackExchange gold documents | passages from web pages linked in answers, not the answers themselves | correctly stated in `docs/grpo_runs.md` (run 15) |
| GRPO normalizes rewards within the group | Â = (r − mean) / std over the group (DeepSeekMath) | correct; implies the reward baseline cancels (issue 6) |
| MMMU-Pro: MRMR's query source, kept out of training | MMMU-Pro filters text-answerable MMMU questions, adds options and a vision-only setting | correct; StackExchange cannot overlap it |
| ReasonEmbed: synthetic data and adaptive training | ReMixer (82k samples) and Redapter (per-sample weighting); 38.1 on BRIGHT | correct |
| RaDeR: retrievers trained on data from LLM reasoning | trained on retrieval-augmented math reasoning trajectories; evaluated on BRIGHT and RAR-b | correct |
| Rank-R1: RL for reranking | RL with relevance labels and no reasoning supervision; TREC DL and BRIGHT | correct |
| Retro*: relevance scored against explicit rubrics | rubric-based scoring, also trained with its own RL algorithm | correct, but leaves out the RL training, which is the part closest to this project |
| survey: approaches organized by where reasoning enters | query-side, retriever-side, reranker-side and corpus-side | correct |
| Qwen2-VL 2B captioner; Qwen2.5-VL 3B and 7B rewriters | Qwen2-VL: 2B, 8B (7B LLM), 72B; Qwen2.5-VL: three sizes up to 72B | correct |
| Qwen3-Embedding 0.6B, 4B and 8B | same three sizes | correct |

## What to do before the final report (Nov 17 to Dec 4)

1. **Split MRMR into dev and test now.** Re-score runs 3 and 6, the untrained 3B and 7B, and the plain query on the test half, with bootstrap CIs.
2. **Put the 2B and 7B rows under the 8B retriever in every table.**
3. **Run the caption-only ablation** with run 6's recipe. It is the project's stated reason to exist.
4. **Run a second seed of run 6** (queue row 11) before making any causal claim about length, LoRA or the learning rate.
5. **Train one run on a dataset with real gold documents** (E-VQA / InfoSeek through M2KR; see `review/2026-10-27-training-data.md`), with a retrieval-based reward, long enough to see 5k to 10k questions. Use MM-BRIGHT as the dev set.
6. **Report replace and append** for the trained policy.
7. **Fix the related work and the novelty claim.**
   - Cite the course reading list in full (CompactDS, RAR-b) and the query-side methods named in the survey.
   - Cite WikiSeeker (closest method), FORGE (closest task), and RIME, UME-R1 and ReWAM (same benchmark, trained retriever).
   - Restate the novelty as the four-part conjunction in the Introduction, where the claim is made.
8. **Spread the work and refresh the notes.** Get the other four teammates committing. Fix the stale `CLAUDE.md` ("Where we are (Oct 10)"), `STATUS.md` ("Finished: nothing yet") and the README's Sol line ("Nothing has run there yet").

**Process risk:** the course bans generative AI for written assignments unless explicitly allowed. The repo's
`CLAUDE.md` and the style of the reports suggest a lot of AI-written text, so check the policy before submitting
any of the reports.

## Appendix: how the confidence intervals were computed

For each pair of rewriters A and B on a subset:
1. Take the queries both were scored on.
2. Compute the per-query difference in `ndcg_cut_10` from the two `metrics.json` files.
3. Resample those differences with replacement 5,000 times (seed 0).
4. Report the mean difference and the 2.5th and 97.5th percentiles of the resampled means.

Sources, all under the 8B retriever (`dense-Qwen3-Embedding-8B`):
- **no rewrite:** `results/Qwen2-VL-2B-Instruct/<subset>/dense-Qwen3-Embedding-8B/metrics.json`
- **untrained 3B:** `results/rewrites/Qwen2.5-VL-3B-Instruct/eval-replace/<subset>/dense-Qwen3-Embedding-8B/metrics.json`
- **untrained 7B:** `results/rewrites_ablation/v0/Qwen2.5-VL-7B-Instruct/eval-replace/<subset>/dense-Qwen3-Embedding-8B/metrics.json`
- **GRPO runs:** `results/grpo/<run>/rewrites/merged/eval-replace/<subset>/dense-Qwen3-Embedding-8B/metrics.json`

Run 3 is `3b_len` and run 6 is `3b_full`. All runs are scored on the 5090 except run 6, whose committed numbers
come from Sol.
