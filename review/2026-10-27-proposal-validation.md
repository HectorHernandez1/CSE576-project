# Validating the M1 proposal's claims

Written Oct 27, 2026, against `proposal/latex/acl_latex.tex` as committed. The submitted PDF
(`../Team_2___Project_Proposal.pdf`, 5 pages including references) was compared section by section and matches
it word for word: abstract, Objectives 1–4, Related Work, Tables 1–3, Figures 1–3, timeline and all 20 references. Each claim is
quoted, checked against its source, and given a verdict:

- **holds:** the claim is accurate as written.
- **imprecise:** true in substance, but worded in a way a reviewer can contest.
- **false:** contradicted by the evidence.
- **outdated:** true when written, overtaken by the project's own later results.

Paper facts come from the arXiv papers themselves (see `2026-10-27-training-data.md` for the full list). Our
numbers come from `results/`.

Course policy bans generative AI for written assignments, and `proposal/README.md` says "Write the proposal prose
yourselves". So this file gives verdicts, evidence and the structure a corrected claim needs. It deliberately
contains no replacement sentences for the paper.

## 1. The novelty claim

### What the proposal actually claims

Three passages make the claim together:

> (Intro) "The rewriter has to be a small vision language model (VLM) that reads the images directly, and it must
> be trained without human-written reasoning, and it must generalize to MRMR, which provides no training data."
>
> "No existing method satisfies these requirements. … Rewriters trained with reinforcement learning (RL) match much
> larger models in text retrieval (RQR) but are text-only, and **the multimodal version reasons over captions
> instead of images** (BRIDGE)."
>
> (Abstract) "… a small, open vision-language model (VLM) reads the query images and any accompanying text, then
> creates a text query **for a fixed retriever**."

So the claim is that no existing method has all of these:

| | requirement |
|---|---|
| R1 | a small VLM that reads the query images directly |
| R2 | trained without human-written reasoning (an automatic reward) |
| R3 | generalizes to a benchmark with no training data (MRMR), i.e. no in-domain relevance labels |
| R4 | writes a text query for a fixed, off-the-shelf retriever (abstract; Objective 1 "a fixed, off-the-shelf retriever"; Related Work "uses a fixed retriever over captioned documents"; not in the Introduction's list) |
| R5 | (title, intro) the task is reasoning-intensive retrieval |

### Checked against every relevant method found

All of these predate the Oct 4 submission except ReWAM (Sep 27, 2026, one week before).

| method (date) | R1 small VLM reads image | R2 automatic reward | R3 no in-domain labels | R4 text query, fixed retriever | R5 reasoning-intensive |
|---|---|---|---|---|---|
| RQR / TongSearch-QR (2025) | no, text-only | yes, GRPO | yes, StackExchange → BRIGHT | yes | yes, BRIGHT |
| **BRIDGE / FORGE** (2604.07201, Apr 8 2026) | **no**, Qwen2.5-7B over GPT-4o captions | yes, GRPO + nDCG@k | **no**, trains on in-domain MM-BRIGHT data | yes (also plug-and-play on Nomic-Vision) | **yes**, MM-BRIGHT |
| **WikiSeeker** (2604.05818, Apr 7 2026) | **yes, Qwen2.5-VL-3B, takes the image** | **yes, GRPO, retrieval + format reward** | no, rewarded against gold Wikipedia documents of E-VQA / InfoSeek | **yes**, `<think>` then a refined query, for a dense retriever (EVA-CLIP-8B + **Qwen3-Embedding-0.6B**) | **no**, entity knowledge VQA |
| Region-R1 (2604.05268, Apr 2026) | yes, Qwen2.5-VL-3B | yes, r-GRPO, ΔMRR/ΔnDCG | no, trains on E-VQA / InfoSeek | no, outputs an image crop for reranking | no |
| GRAPE (2509.23370) | yes for CIRR (Qwen2-VL-7B) | yes, GRPO, rank reward | no, in-domain training sets | yes, frozen CLIP | no, text→image matching |
| MMSearch-R1 (2506.20670), DeepMMSearch-R1 (2510.12801) | yes, Qwen2.5-VL-7B | yes, GRPO, but the reward is **answer correctness** | partly; evaluated beyond its training data | yes, web search engine | no, factual VQA scored by answer accuracy |
| RIME (2604.22280), UME-R1 (2511.00405) | yes, about 7B | yes, RL | **yes, evaluated on MRMR without MRMR training** | **no**, the retriever is their own trained embedding model | yes, on MRMR |
| ReWAM (2609.15296, Sep 27 2026) | yes | yes, GRPO-style | yes, MRMR | no, trained embedder | yes, on MRMR |
| HIVE (2604.07220) | no, GPT-4o over captions | no, training-free query stage | n/a | yes | yes, MM-BRIGHT |
| MRMR's prompted rewriting (2510.09510) | yes | no training | n/a | yes | yes |

### Verdict

**The headline sentence "No existing method satisfies these requirements" holds only if all five requirements
are stated, R3, R4 and R5 included.**

- **Under the three requirements the Introduction actually lists (R1 to R3)**, RIME, UME-R1 and ReWAM satisfy all
  of them. Each is a VLM that reads images, is trained with RL, and is evaluated on MRMR with no MRMR training data.
  They are excluded only by R4: they train their own embedding model rather than querying a fixed retriever. R4 is
  stated in the abstract, Objective 1 and Related Work, but not in the Introduction's list that the "No existing
  method" sentence refers to. So the proposal does commit to R4; it just doesn't put it where the claim is made.
- **WikiSeeker meets R1, R2 and R4 with nearly our architecture:** a 3B Qwen2.5-VL, `<think>` then a query, GRPO,
  and a Qwen3-Embedding-0.6B text encoder in its retriever. It is excluded only by R3 (it is rewarded against
  in-domain gold documents) and R5 (entity-knowledge VQA, not reasoning-intensive retrieval).
- **FORGE is excluded only by R1 and R3.**

Three specific sentences need correcting:

| sentence | verdict | why |
|---|---|---|
| "the multimodal version reasons over captions instead of images (BRIDGE)" | **false** | It implies BRIDGE is the only RL-trained multimodal rewriter. WikiSeeker, GRAPE, MMSearch-R1 and DeepMMSearch-R1 all train VLMs that see the image and write queries, all with GRPO, all before the proposal. |
| "No existing method satisfies these requirements" | **imprecise** | True only with R4 and R5 made explicit, and the R1–R3 list in the Introduction omits them. |
| "FORGE is the closest prior work" (Method) | **false** | On architecture, WikiSeeker is closer. FORGE is closest on the *task* (reasoning-intensive, MM-BRIGHT); WikiSeeker is closest on the *method* (3B VLM reads the image, GRPO, retrieval reward, Qwen3-Embedding). The proposal needs both. |

### What a defensible claim has to contain

The distinction from prior work is a conjunction. Stated in full it needs four elements, and each element needs
its competitor named next to it:

1. **The policy reads the raw image.** This separates us from RQR, FORGE and HIVE.
2. **It writes a text query for a frozen, off-the-shelf text retriever over a captioned corpus.** This separates
   us from RIME, UME-R1 and ReWAM (trained embedders) and from Region-R1 (crops, reranking).
3. **It is trained without relevance labels from the target domain,** and transfers to a benchmark that has no
   training data. This separates us from WikiSeeker, FORGE, Region-R1 and GRAPE, which all train in-domain with
   gold documents.
4. **It is evaluated by retrieval metrics on reasoning-intensive multimodal retrieval (MRMR).** This separates us
   from WikiSeeker and Region-R1 (entity knowledge VQA) and from MMSearch-R1 and DeepMMSearch-R1 (answer accuracy
   in web search).

Two warnings about this framing:

- **Element 3 is a weak place to stake novelty.** The training-data analysis argues that our weak results come
  from *not* having gold documents. Every competitor that works uses them. If the team moves to E-VQA / InfoSeek
  (the data recommendation), element 3 disappears and MM-RQR becomes "WikiSeeker evaluated on MRMR".
  *(Nov 4, 2026: the team did move to E-VQA. `2026-11-04-novelty.md` explains what exactly is lost, what survives,
  and where the novelty claim moves to.)*
- **The stronger contributions are empirical findings,** and they hold regardless:
  - **Image vs caption, with everything else held fixed.** FORGE never tests it, and WikiSeeker doesn't isolate it.
    This is the ablation the review has been asking for.
  - **Transfer.** Does an RL rewriter trained on knowledge-style data transfer to MRMR's theorem and contradiction
    subsets? Ours so far says it does not; that is a reportable result.
  - **The reward hacking.** RQR states its reward is "inherently immune to reward hacking". Our runs 4, 7, 8 and 15
    show the dev reward rising while retrieval falls. With the review's controls (a held-out split, seeds), this
    contradicts a published claim.

## 2. The other claims, sentence by sentence

### Abstract

| claim | verdict | evidence |
|---|---|---|
| "RQR rewrites text-only queries" | holds | RQR: Qwen2.5-1.5B and 7B, text-only. |
| "FORGE works with query text and image captions" | holds | BRIDGE: input is the text plus a GPT-4o caption. |
| "a small, open VLM reads the query images … creates a text query for a fixed retriever" | holds as a description; "small" is undefined | Ours is 3B. WikiSeeker and Region-R1 are also 3B, so "small" separates us from nothing. |
| "an automatic relevance reward which omits the need for human-annotated reasoning traces" | holds | Same property as RQR, WikiSeeker and FORGE; not a differentiator. |
| "prompted rewriting gives mixed results" | holds | Table 2: the 7B helps knowledge and theorem; every rewriter hurts contradiction. |
| "The MRMR set will be used only for evaluation" | **outdated, now violated in spirit** | Every GRPO run and checkpoint was selected on MRMR, and the reward was chosen with MRMR's gold documents (review, issue 1). |

### Introduction

| claim | verdict | evidence |
|---|---|---|
| RAG and lexical/semantic retrieval background (Lewis; Robertson; Reimers; Karpukhin; MTEB) | holds | Standard. |
| "BRIGHT showed … insufficient when the relevant document is linked via a shared theorem, principle, rule" | holds | BRIGHT's level-3 retrieval; its examples include "uses the same theorem". |
| "reasoning-aware embedders (ReasonEmbed, RaDeR) and reasoning-based re-rankers (Rank-R1, Retro*)" | holds, mostly | Retro* is "document retrieval" by an LLM scoring against rubrics, trained with RL. Calling it a re-ranker is fair in practice; the survey files it reranker-side. |
| "MRMR … 1,435 expert-annotated image-text queries across 23 domains" | holds | MRMR's Figure 1 caption, as quoted in the course slides. |
| "Prompted rewriters help only at scale (MRMR)" | **imprecise** | MRMR's 2B rewriter *helps* the weaker retriever (GME knowledge 46.7 → 57.0) and hurts the stronger one (Ops-MM 67.4 → 62.0). The paper's conclusion is "effective for weak retrievers; for strong ones, quality matters". The claim needs "with strong retrievers". |
| "Rewriters trained with RL match much larger models in text retrieval (RQR)" | holds | TongSearch-QR-7B 27.9 vs GPT-4o 26.5, near o1-mini (28.3) and DeepSeek-R1 (29.6) with BM25 on BRIGHT. |
| "No existing method satisfies these requirements" / "the multimodal version reasons over captions" | see section 1 | |

### Objectives

| claim | verdict | evidence |
|---|---|---|
| Objective 2: reward "computed from the question-answer pairs by a frozen embedding model" | holds | `mmrqr/train/grpo/reward.py`. The baseline term is a no-op under GRPO's group normalization (review, issue 6), so it is effectively cos(rewrite, answer). |
| Objective 3: "improves retrieval … over the original query and over the prompted VLM rewriters of comparable size" | **partly met** | Over the untrained 3B: knowledge +2.8 [0.5, 5.0]; design +42. Over the original query: knowledge only (+3.6). Theorem, design, traffic and negation are below the original query. |
| Objective 4: "Does reading the image outperform reading its caption?" | **not tested** | No caption-only policy has been trained. It is the question that matters most for novelty (section 1). |

### Related work

| claim | verdict | evidence |
|---|---|---|
| Survey "organizes approaches according to where reasoning enters" | holds | Query-side, retriever-side, reranker-side and corpus-side. |
| MRMR covers "Knowledge, Theorem, and Contradiction tasks" | holds | |
| MM-BRIGHT "29 technical domains and multiple query–document modality combinations" | holds | Four tasks: text→text, multimodal→text, multimodal→image, multimodal→multimodal. |
| RQR's reward "measures the improvement in similarity … relative to the original query, using a frozen relevance model … without … a corpus search for every rollout" | holds | bge-base-en-v1.5 cosine gain, averaged over positives. |
| FORGE "uses GRPO and a retrieval-quality reward to produce compact search queries … LENS is a reasoning-enhanced dense retriever" | holds | |
| "FORGE receives query text and image captions generated by GPT-4o" | holds | |
| RaDeR "trains dense retrievers using data derived from LLM reasoning" | holds | Retrieval-augmented math reasoning trajectories. |
| ReasonEmbed "uses synthetic reasoning-intensive examples and adaptive training" | holds | ReMixer (82k samples) and Redapter. |
| Rank-R1 "uses reinforcement learning for document reranking" | holds | |
| Retro* "scores query–document relevance using explicit rubrics" | holds, incomplete | It also trains with its own RL algorithm, the part closest to us. |
| Missing: WikiSeeker, Region-R1, GRAPE, MMSearch-R1, DeepMMSearch-R1, RIME, UME-R1; CompactDS and RAR-b from the course reading list | **omission** | A reviewer who knows the area will find WikiSeeker first. |

### Methodology

| claim | verdict | evidence |
|---|---|---|
| Table 1 sizes (555 / 512 / 200 / 88 / 80 queries; 26,223 / 14,257 / 800 / 700 / 796 docs) | holds | Match `configs/index.yaml` and the MRMR paper (negation's per-query pool in the paper is 4). |
| "For knowledge, the paper only wrote captions for the 993 documents that contain the right answers" | holds | Verified by `scripts/eval/official_emulation_knowledge.py` (`docs/results.md`). |
| "For negation, the paper picks between 4 descriptions per image, and we search all of them at once" | holds | MRMR: negation has D = 4 and is scored by Hit@1. |
| Captions by Qwen2-VL-2B with "Describe the image" | holds | MRMR appendix E.1; `configs/index.yaml`. |
| "We estimate about 20k question and answer pairs" | **outdated** | The build produced 70,548 train / 3,726 dev (`docs/training_set.md`). |
| MM-BRIGHT overlap removed; MMMU kept out | holds | 1,541 MM-BRIGHT post ids excluded by (site, id). MRMR's queries are from MMMU-Pro; StackExchange cannot overlap. |
| Table 2 baselines (8B: 63.4 / 48.2 / 11.1 / 71.3 / 56.9; 7B rewrite 69.6 / 51.4 / 9.4 / 55.2 / 54.4; …) | holds against `results/rewrites_ablation/v0/`; **inconsistent with the README** | The README's no-rewrite row is 63.6 / 71.7 / 57.0, from a second index. Pick one and say which. |
| Figure 1 deltas | holds | Each bar equals Table 2's rewrite minus no-rewrite (e.g. 7B knowledge 69.6 − 63.4 = +6.2). |
| Figure 1 caption: rewriting helps "slightly the 3B, on knowledge and theorem" | **imprecise** | 3B knowledge +1.0 and theorem +1.6 are inside the paired-bootstrap noise (about ±2 on these subsets). |
| Figure 3: the 3B refuses on 174 of 200 negation queries, against 48 for the 2B and 14 for the 7B | holds | `docs/results.md`, from `scripts/rewrite/03_negation_refusals.py`. |
| "Three changes to the prompt did not fix these failures" | **imprecise** | Under the 8B retriever, the "keep specifics" prompt (v1) raised design from 55.2 to 63.2 for the 7B and from 31.8 to 45.2 for the 2B (`results/rewrites_ablation/`). It narrowed the gap but did not reach the original query (71.7). "Did not close the gap" is accurate; "did not fix" understates what v1 did. |
| "We change three things": VLM instead of text model, images in the training data, reward model from the retriever's family | holds as a list of differences from RQR | Run 15 later found the reward embedder's family makes no difference on MRMR. |
| Training settings "16 rewrites per query, lr 1e-6, KL 0.008, at most 500 output tokens" | holds as RQR's settings; **outdated as ours** | The LoRA runs needed lr 2e-5. Only the Sol runs use 1e-6. |
| Reward definition | holds | It matches the code. |
| "If the Contradiction subsets do not improve, we can switch to a reward based on real retrieval results, as FORGE does, or create training examples with GPT or Claude" | holds as a plan; partly done | Run 13 tried a ranking reward over the site's answers (not a real corpus). Synthetic data hasn't been tried. |
| "Repeated runs differ by up to 1 point on knowledge, theorem and negation, and by up to 4 points on design and traffic" | **not supported** | That is re-evaluation noise. Query-sampling CIs are about ±2 (knowledge) and ±7 to 10 (design, traffic); the same weights move 6 to 9 design points between GPUs. |

### Plan, contributions, extensions

| claim | verdict | evidence |
|---|---|---|
| Timeline phases 1 to 3 (harness, baselines, training set, first 3B run by Oct 25) | met | Done, and ahead of schedule on the training runs. |
| Phase 4: "Full GRPO training (3B, then 7B); ablations" by Nov 16 | at risk | The 7B is blocked (no 3B recipe beats run 3; research account needed). The key ablation (image vs caption) isn't queued. |
| Expected contributions: manufacturing and engineering use cases | **unsupported** | Nothing in the evaluation measures it. It reads as motivation, not a contribution. |
| Future extensions: retriever and re-ranker | holds | |

## 3. Summary

**False or seriously incomplete:**
- "The multimodal version reasons over captions": BRIDGE is not the only RL-trained multimodal rewriter.
- "FORGE is the closest prior work": WikiSeeker is closer in method.
- The missing related work, WikiSeeker above all.

**Imprecise:**
- "No existing method satisfies these requirements" (the R1–R3 list is missing R4 and R5).
- "Prompted rewriters help only at scale".
- "Three prompt changes did not fix these failures".
- The 3B "slightly helps" caption.
- The noise-floor sentence.

**Outdated:**
- The ~20k data estimate.
- lr 1e-6 as our setting.
- "MRMR used only for evaluation", given how runs were selected.

**Holds:** everything else, including every description of RQR, MRMR, BRIGHT, BRIDGE/FORGE, MM-BRIGHT, RaDeR,
ReasonEmbed, Rank-R1 and the survey, and every number in Tables 1 and 2 and Figures 1 and 3.

**For the final report:**
- Restate the novelty as the four-part conjunction in section 1, naming WikiSeeker and FORGE as the two nearest
  neighbours (method and task respectively).
- Lead with the empirical contributions: image vs caption, transfer to theorem and contradiction, and the
  reward/metric divergence that contradicts RQR's "immune to reward hacking".
- If the team moves to gold-document training data, element 3 of the claim goes away. Decide which matters more
  before the final write-up.
