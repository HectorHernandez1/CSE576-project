# WikiSeeker vs MM-RQR: datasets, the Refiner, and what to train on (Oct 28, 2026)

Related docs in `review/`: `2026-10-27-training-data.md` (dataset ranking and plan), `2026-10-27-project-review.md`,
`2026-10-27-proposal-validation.md`.

---

## Q1. So, WikiSeek's datasets are Encyclopedic VQA, InfoSeek, and M2KR?

Yes. WikiSeeker uses all three, but they aren't three equal datasets: M2KR is a suite that already contains E-VQA. And
unlike BRIDGE, WikiSeeker uses proper train/test splits.

### What it trains on (§Implementation and Table 5)

- **E-VQA (Encyclopedic VQA):** 7,000 queries from its training set.
- **InfoSeek:** 7,000 queries from its training set.
- **How they picked the 7,000 per dataset:**
  1. They ran their own retriever over the full training set.
  2. They sampled queries by the rank at which the gold entity came back ("hit rank"), using fixed counts per rank bin:
     - E-VQA: 500 / 1000 / 1000 / 2500 / 2000
     - InfoSeek: 0 / 500 / 1000 / 2500 / 3000
  3. The weight is on the later bins, so most training queries are hard or currently missed.
- **M2KR**, a benchmark suite (Lin et al. 2024) that bundles several tasks. WikiSeeker uses three of its splits:
  - E-VQA split: no new training. They reuse the Refiner trained on standard E-VQA.
  - OK-VQA and OVEN splits: trained on M2KR's own training splits, with PreFLMR as the retriever.

### What it evaluates on

- The E-VQA test set and the InfoSeek validation set (Table 3).
- M2KR's E-VQA, OK-VQA and OVEN splits (Table 4, appendix Tables 12–14).

### What this means for us

- **WikiSeeker is in-domain, but cleanly so.** It uses the official train splits and evaluates on the official test/val
  splits. That's standard practice, and the opposite of BRIDGE's undisclosed setup. It fails our requirement R3 because
  training and test share a domain, not because of leakage.
- **These are entity-lookup tasks, not reasoning-intensive ones.** The answer is a fact about an entity in an image
  (Wikipedia species, landmarks and so on). That's why WikiSeeker also fails R5, and why these datasets suit us as extra
  or warm-up training data rather than as the main source. That's how the training-data doc ranks them.
- **The part worth copying is the hit-rank sampling, not the datasets.** We can apply it to our own StackExchange pool
  regardless of which datasets we use: score every training question with the frozen retriever, then oversample the
  ones it ranks badly. That keeps rewards varied within each group of 16 rollouts.

---

## Q2. So, are all these dataset benchmarks for retrival or for query re-writing?

None of them is a query-rewriting benchmark. They're either VQA benchmarks with a knowledge base, or retrieval
benchmarks. Query rewriting is a method, not a task with its own benchmarks. Every rewriting paper, ours included, is
scored by how much the rewrite improves retrieval (or the final answer) on an ordinary retrieval benchmark.

| Dataset | What it was built as | What a query comes with | How rewriting papers use it |
| --- | --- | --- | --- |
| E-VQA (Mensink et al., ICCV 2023) | Knowledge-based VQA: answer a question about a fine-grained entity in an image | image + question, gold Wikipedia page/section, short answer | as a retrieval task: does the gold page come back? |
| InfoSeek (Chen et al., 2023) | Knowledge-based VQA, info-seeking questions about visual entities | image + question, gold Wikipedia entity, short answer | same |
| M2KR (Lin et al., 2024, the PreFLMR paper) | Explicitly a retrieval benchmark: repurposes about 10 vision-language datasets (E-VQA, OK-VQA, OVEN, InfoSeek, …) into retrieval tasks | query (text/image), gold passages, train/val/test splits | built to train and evaluate retrievers |
| MRMR (ours) / MM-BRIGHT (BRIDGE's) | Reasoning-intensive multimodal retrieval benchmarks | image + text query, gold documents, corpus | retrieval: nDCG@10, Recall@k |

### Why this is fine for us, and why it matters

- **No dataset has gold rewrites, and we don't need any.** Our reward is automatic: the gain in cosine similarity to
  the answer now, and gold-document rank if you switch to a ranking reward. So what we need from a training set is
  triples: (image + question, gold document or answer, corpus). E-VQA, InfoSeek and M2KR all supply those. That's
  exactly why WikiSeeker could run GRPO on them.
- **Gold rewrites would actually be a trap.** Supervised rewrites teach the model to imitate a human's idea of a good
  query, not what this particular frozen retriever responds to. BRIDGE shows it: its supervised rewriter scored 28.5
  against 29.7 for the RL one. RL against the retriever is the point of the method.
- **For the report:** describe MRMR as "a reasoning-intensive multimodal retrieval benchmark on which we evaluate query
  rewriting by its downstream effect on a frozen retriever", not as a query-rewriting benchmark. Describe E-VQA,
  InfoSeek and M2KR as "knowledge-based VQA / multimodal retrieval data with gold documents, usable as RL training
  signal".

**One caveat about what we'd train on:** E-VQA and InfoSeek answers are short entity facts ("what year was this bridge
built?"). They teach the policy to name the entity in the image and add the right terms. They don't teach the
multi-step reasoning MRMR's theorem and negation subsets need. That's why the training-data doc ranks them as a
supplement to a reasoning-heavy source, not a replacement.

---

## Q3. Where is this training data doc?

It's `review/2026-10-27-training-data.md`, in the repo's `review/` folder:

```
C:\Users\saiga\ASU\Semester-3\CSE-576 Intro to NLP\projects\code\review\2026-10-27-training-data.md
```

The `review/` folder holds three docs, all written but not committed:

- `review/2026-10-27-project-review.md`: the professor-style review of the project, with the novelty section and the
  shorter BRIDGE card.
- `review/2026-10-27-training-data.md`:
  - Part 1: the evidence for the novelty claim and the MRMR scores of trained embedders.
  - Part 2: the papers read in full (WikiSeeker, BRIDGE with the full flagged card, RIME).
  - Then: dataset recommendations, ranked with recent papers that use each one, and a plan.
- `review/2026-10-27-proposal-validation.md`: the claim-by-claim check of the proposal.

The dataset recommendations are in the lower half of the training-data doc, after the BRIDGE and RIME notes. Search for
"ranked" or "M2KR" to jump there.

---

## Q4. Okay, so what datasets are the best recommendations in our MM-RQR's proposed RL training pipeline? What should be used for training rather than StackExchange?

Don't replace StackExchange with one dataset. Use a mix, because no single public dataset matches MRMR, and keep
roughly 20% StackExchange for domain breadth. The full ranking is in `review/2026-10-27-training-data.md`, §5–6.

### The mix, and which MRMR subset each one serves

| # | Dataset | Role | Serves MRMR subset | Gold doc | Get it from |
| --- | --- | --- | --- | --- | --- |
| 1 | E-VQA | core | knowledge | a full Wikipedia article (explanatory) | M2KR |
| 2 | InfoSeek | core | knowledge | a Wikipedia entity article | M2KR |
| 3 | M2KR | the download that gives you 1 and 2, plus OVEN; drop OK-VQA (pseudo-labels) and LLaVA | knowledge | per-task passage corpus, official splits | `BByrneLab/multi_task_multi_modal_knowledge_retrieval_benchmark_M2KR` |
| 4 | WebQA (~17k) | multi-hop slice | knowledge, reasoning step | text snippets / images | MMEB-train (take only this part) |
| 5 | ScienceQA lectures (21k Qs) | experiment | theorem | the lecture (the principle), not the answer | ScienceQA |
| 6 | Synthetic | the only option for contradiction | negation, design, traffic | source passage that has the rule | generate with a strong VLM from non-MMMU/PIN sources |
| 7 | StackExchange (~20%) | keep for breadth | all | — | what you have |
| — | MM-BRIGHT | dev only, never training (no train split) | checkpoint selection | gold doc ids | `mm-bright/MM-BRIGHT`, use the post-Sep-2026 revision (answer images removed) |

That comes to roughly 20–50k questions. Sample them by hit rank the way WikiSeeker does: score every candidate with the
frozen retriever, then oversample the ones it ranks badly.

**Why these, and not StackExchange alone:** run 15 showed the problem. The target was an accepted answer, so the policy
learned to commit to a short answer. MRMR's gold documents are explanatory passages, not answers. Every dataset above
has real gold documents and a real corpus, which is what every RL rewriter that worked (WikiSeeker, FORGE, Region-R1)
trained against.

### Three things that matter as much as the data

1. **The reward has to change with it.** These datasets give you gold documents, so use them: reward the gold
   document's rank among about 100 hard negatives from that example's own corpus (BM25 plus Qwen3-Embedding top-k),
   measured as a gain over the original query. Keeping the cosine-to-answer reward would waste the main advantage.
2. **Test the hypothesis, don't assume it.** RQR got big gains on StackExchange answers, but with 10–30k questions
   where we used 600. Run the run 6 recipe on StackExchange versus the new mix at equal steps, then the new mix at
   5–10× the steps, with two seeds each. If only scale helps, the data wasn't the problem.
3. **Be honest about coverage.**
   - E-VQA, InfoSeek and OVEN are entity lookup, not deep reasoning. They help knowledge, and won't help theorem much.
   - ScienceQA is grade-school level, with a small pool of unique lectures.
   - Nothing public covers the contradiction subsets; only synthetic data does.
   - So expect gains on knowledge first. If theorem and the contradiction subsets don't move, the generated data is
     where to put effort.

**What I'd do first:** M2KR (E-VQA + InfoSeek) plus 20% StackExchange, with the gold-rank reward and MM-BRIGHT as dev.
It's one download with official splits and the closest published recipe (WikiSeeker). Add WebQA, ScienceQA and
synthetic data once that baseline is in.

---

## Q5. So, the refiner in the WikiSeeker is the same twin of what we in our project are calling rewriter???

Mostly yes. WikiSeeker's Refiner is the closest thing in the literature to our rewriter: the same job and nearly the
same training recipe. It differs in what the rewrite is fed into and in what the reward measures.

### Where they match

| | WikiSeeker Refiner | MM-RQR rewriter |
| --- | --- | --- |
| Model | Qwen2.5-VL-3B (VLM) | Qwen2.5-VL-3B (VLM) |
| Input | the query image + question | the query image + question |
| Output | a rewritten, expanded text query | a rewritten text query |
| Training | GRPO, lr 1e-6, about 600 steps | GRPO, lr 1e-6 (full weights) / 2e-5 (LoRA), 300 steps |
| Retriever during training | frozen | frozen |

Their own description: "The Refiner leverages the VLM's capabilities to rewrite and expand the original question based
on the query image." That's our rewriter in one sentence. "Refiner" is just their name for it.

### Where they differ (these are what keep our novelty claim alive)

1. **What the rewrite is used with.**
   - WikiSeeker: the refined text is used together with the image for multimodal retrieval ("using the refined query …
     together with the image query"). EVA-CLIP-8B handles the image side and Qwen3-Embedding the text side, over
     Wikipedia entities.
   - Ours: the rewrite replaces the query and goes to a text-only retriever over a captioned corpus. The image never
     reaches the retriever, so whatever the image contributes has to be put into words by the policy. That's a harder,
     cleaner test of whether "reading the image" helps.
2. **The reward.**
   - WikiSeeker: a tiered reward based on the gold entity's rank in a real top 200 (+4 for the top 5, down to +0.1;
     −2.5 for a miss), plus a format reward (+1 if the output is valid, −4 if not).
   - Ours: the gain in cosine similarity to the accepted answer, with no corpus involved. The plan in the training-data
     doc is to move toward their kind of reward.
3. **The output format.**
   - WikiSeeker: the model reasons in `<think>` tags first, then writes `<answer>{"refined query": "..."}`. The prompt
     tells it to caption the relevant part of the image and to "retain the original query while expanding it". Their
     final query is the original plus additions, closer to our append mode than our replace mode.
4. **The system around it.**
   - WikiSeeker: the Refiner is one module of a full RAG pipeline: retrieval, multimodal and text reranking, an
     Inspector (the same VLM, fine-tuned to judge whether the retrieved context is sufficient), and then answer
     generation.
   - Ours: the rewriter is the method, and we evaluate retrieval only.
5. **Data and task (the R3/R5 point):** they train in-domain on E-VQA/InfoSeek (entity lookup) and test on the same
   datasets' test splits. We train on StackExchange and test zero-shot on reasoning-intensive MRMR.

**For the paper:** call WikiSeeker the closest method, and say plainly that its Refiner is architecturally our
rewriter. Then distinguish on three things:

- Our rewrite alone must carry the image's information to a text-only frozen retriever.
- We use no target-domain labels.
- The task is reasoning-intensive retrieval.

Don't claim that a VLM rewriter trained with GRPO is new. WikiSeeker did that six months before the proposal.

---

## Q6. So, rather than change our entire architecture to be similar to theirs, what if we use the same training dataset they used but instead test/evaluate on the MRMR as planned in our case?

Yes, and it's the better experiment. You change one variable, the data, and keep everything that makes MM-RQR
distinct. It does change what the reward compares against, though, so it isn't quite "just swap the dataset".

### What stays the same

- **The architecture:** a Qwen2.5-VL-3B that reads the image, a rewrite that replaces the query, and a frozen text
  retriever (Qwen3-Embedding) over a captioned corpus.
- **The evaluation:** MRMR, zero-shot. Training on E-VQA/InfoSeek still uses no MRMR labels, so requirement R3 holds.
- **The paper's story improves.** You can write: "trained on the same data as WikiSeeker, but with a text-only frozen
  retriever and evaluated out-of-domain on reasoning-intensive MRMR." That's a clean contrast with the closest-method
  paper.

### What has to change: the reward target

- Our reward is `cos(rewrite, answer) − cos(original, answer)`. E-VQA/InfoSeek answers are short facts ("1887",
  "Quercus robur"). Cosine similarity to those would push the policy even harder toward committing to a short answer,
  which is the run 15 failure.
- **Minimal fix:** point the reward at the gold Wikipedia passage instead of the answer. In
  `mmrqr/train/grpo/reward.py`, `answer_emb[eid]` and `base_cos` would be built from gold passages rather than answers.
  It's a small change to how the data is built, not to the architecture.
- **Better fix:** a rank reward. Embed the rewrite with our own Qwen3-Embedding, rank the gold passage among about 100
  hard negatives from M2KR's passage corpus, and reward the gain in rank. It's still our frozen text retriever, just
  scored the way WikiSeeker scores. M2KR's passages are already text, so no captioning is needed.

### Risks

1. **The images are very different.** E-VQA and InfoSeek are natural photos (species, landmarks, buildings). MRMR's
   images, from MMMU-Pro, are mostly diagrams, charts, plots and screenshots. The policy may learn "identify the entity
   in the photo", which doesn't help with "read this circuit diagram". This is the biggest risk.
2. **The task type is different.** It's entity lookup against reasoning-intensive retrieval. Expect any gain to show up
   on MRMR knowledge first. Theorem probably won't move, and nothing here helps negation, design or traffic.
3. **Design could get worse.** Rewriting already hurts design (no rewrite 71.7 vs run 3's 57.3). A policy trained to
   expand entity names may hurt it more.
4. **Scale is confounded.** WikiSeeker used 7k questions per dataset; our runs see 600. If you train longer on the new
   data, you can't tell whether the data or the scale helped. Compare at equal steps first.
5. **Overlap:** low risk, since MRMR queries come from MMMU-Pro, not Wikipedia photo QA. Still, check MRMR's knowledge
   corpus against Wikipedia before claiming zero-shot.

### How I'd run it

1. Take E-VQA and InfoSeek from M2KR. Score every question with our retriever (query plus caption). Sample about 7k by
   hit rank, oversampling the ones it misses, as WikiSeeker does.
2. Use the gold-passage cosine reward (the quick version) or the rank reward (the better one).
3. Run run 6's recipe at the same step count on StackExchange and on the new data, two seeds each, and evaluate on MRMR
   with the 8B retriever. Use MM-BRIGHT for checkpoint selection.
4. Then the new data at 5–10× the steps.

### What each result means

- **The new data beats StackExchange at equal steps on knowledge:** the data hypothesis is confirmed, and you have a
  strong result.
- **Neither helps until you scale up:** it was scale, not data.
- **It helps knowledge but hurts design or theorem:** this is the likely result, and still a publishable finding about
  domain transfer. Then add ScienceQA lectures and synthetic data for those subsets.

One more benefit: if you also run the caption-only version of the same setup, you'd have the image-vs-caption ablation
on the data WikiSeeker used, which neither WikiSeeker nor BRIDGE ever ran.

---

## Q7. So, in simple words, our pipeline would be a lighter version of their implementation right? We use off-the-shelf text-only retriever passing in as its input only text as opposed to the complex thing they did... right?

Yes, in simple words that's right. One caution about how you phrase it in the paper.

### Side by side

| | WikiSeeker | MM-RQR |
| --- | --- | --- |
| What the VLM does | reads image + question, writes a better query | same |
| What the retriever receives | rewritten text plus the image | rewritten text only |
| Retriever | frozen multimodal pair (EVA-CLIP-8B for the image, Qwen3-Embedding for the text) over Wikipedia | frozen off-the-shelf text embedder (Qwen3-Embedding) over a captioned corpus |
| After retrieval | multimodal and text reranking, an Inspector that checks whether the context is enough, then answer generation | nothing; we score retrieval directly |
| Training | GRPO, rank reward, in-domain data | GRPO, (currently) cosine reward, out-of-domain data |

So structurally ours is the lighter version: one trained model plus one frozen text retriever, against their
multi-stage RAG system.

**The caution:** don't call it "lighter" or "simplified" in the paper. That makes it sound like a weaker copy. Present
it as a stricter setting:

- In WikiSeeker, the image still reaches the retriever, so the rewrite only has to add to it.
- In ours, the image never reaches the retriever. Everything visual must be put into words by the policy, or it's lost.
  That's a harder and cleaner test of whether training a VLM to read the image helps retrieval.
- It's also the more practical setting. Most deployed search systems are text indexes (BM25, text embedders). Our
  method plugs into any of them unchanged; theirs needs a multimodal retriever and a reranking stack.

A one-line version for the paper: "Like WikiSeeker, we train a VLM with GRPO to rewrite image-text queries, but our
rewrite is the only input to a frozen, off-the-shelf text retriever, and we train without target-domain labels and
evaluate zero-shot on reasoning-intensive retrieval." That's the course rule, so rewrite it in your own words.

---

## Q8. No, by "lighter" I meant less complex or lesser complexity.. by complexity, you know what I mean.. like dealing with text-only rather than both.. it is an experiment honestly. If it turns out no better or even underperforming than theirs, idk i guess we will be back to square one, but IF it turns out better than their approach, then it is promising right?

Yes, I understood "lighter" as less complex: text only, one frozen retriever, no reranking stack. And yes, if the
simpler pipeline matched or beat theirs, that would be promising. But "better than theirs" needs a precise definition,
because as planned the two would never be measured on the same thing.

### The catch: there's no shared benchmark yet

- WikiSeeker reports on E-VQA test, InfoSeek val and M2KR.
- We'd report on MRMR.
- Different benchmarks, so different numbers. You can't say "ours is better" from that alone.

To actually compare, you'd need one of:

1. **Run ours on their test sets** (E-VQA test, InfoSeek val), using our text retriever over the Wikipedia passages.
   That's a direct comparison. Expect them to win there: their retriever sees the image, and recognising a species or
   landmark from a photo is exactly what EVA-CLIP is good at. If our text-only pipeline came close at far lower
   complexity, that alone is a good result.
2. **Run theirs on MRMR.** That's only possible if their code and weights are released, which I haven't checked. If
   they are, it's the best comparison: the same reasoning-intensive benchmark, zero-shot for both.

### It isn't "beat them or back to square one"

The comparisons that decide whether your method works are on MRMR, against your own baselines:

| Comparison | What it shows |
| --- | --- |
| trained policy vs untrained 3B | GRPO helps (you already have +2.8 on knowledge, CI [0.5, 5.0]) |
| trained policy vs prompted 7B | training a small model beats prompting a bigger one; you currently lose this (−2.5 on knowledge) |
| trained policy vs no rewrite | rewriting helps at all; design currently says no |
| image vs caption, same training | reading the image matters; this is your core claim, and it hasn't been run |
| E-VQA/InfoSeek data vs StackExchange, same steps | the data was the bottleneck |

If the new data gets you past the prompted 7B on MRMR and the image beats the caption, the project works, whatever
WikiSeeker scores on its own benchmark.

### The realistic outcomes

- **New data helps knowledge, and the image beats the caption:** promising. The simple pipeline works and the image is
  the reason. Strong paper.
- **New data helps, but the caption does as well as the image:** still a result. It means a cheap caption is enough for
  this kind of retrieval, which is useful and honest to report.
- **New data doesn't help at equal steps:** not square one. It rules out the data hypothesis and points to scale or the
  reward, which is the next experiment.

The comparison against WikiSeeker is a bonus if you can set it up fairly. The MRMR table against your own baselines,
with confidence intervals, is what the grade and the paper depend on.

---

## Q9 (Nov 4, 2026). What exactly do WikiSeeker and BRIDGE/FORGE compare, and what are their baselines?

Checked against the papers on Nov 4: WikiSeeker (2604.05818), BRIDGE (2604.07201), MM-BRIGHT (2601.09562).

### Side by side: BRIDGE/FORGE, WikiSeeker, MM-RQR

| | BRIDGE / FORGE | WikiSeeker | MM-RQR |
|---|---|---|---|
| no-rewrite baseline | question text + GPT-4o **caption** → LENS (27.8 nDCG@10; raw text alone 25.4) | original question **+ image** → multimodal retriever (EVA-CLIP-8B + Qwen3-Embedding-0.6B) | original question + **caption** → off-the-shelf text retriever (Qwen3-Embedding-8B) |
| what the rewriter reads | question + caption (text-only Qwen2.5-7B; never sees the image) | question + **image** (Qwen2.5-VL-3B) | question + **image** (Qwen2.5-VL-3B) |
| what reaches the retriever | the rewrite (text) | the rewrite **+ the image** | the rewrite (text) |
| what's compared | RL rewriter vs raw text, caption, an SFT rewriter, GPT-4o zero-shot, HyDE, Query2Doc; plus BRIDGE vs other retrievers | full RAG system vs other RAG systems; Refiner on/off as an ablation | rewriter vs no rewrite vs prompted rewriters, retrieval only |
| test data | MM-BRIGHT, the source of its undisclosed training split (overlap unknown) | the same datasets it trained on (official test splits) | MRMR, never trained on |
| headline metric | nDCG@10 on MM-BRIGHT | recall and answer accuracy | nDCG@10 per MRMR subset |

### BRIDGE / FORGE's comparisons

Its ablation (MM-BRIGHT, nDCG@10) is the whole story:

| configuration | score |
|---|---|
| raw text | 25.4 |
| + GPT-4o caption (its no-rewrite baseline) | 27.8 |
| + SFT rewriter | 28.5 |
| + RL rewriter (FORGE) | 29.7 |
| GPT-4o as a zero-shot rewriter | 29.6 |
| HyDE | 11.2 |
| Query2Doc | 14.5 |

- RL rewriting adds +1.9 over searching with the captioned question, and barely beats prompting GPT-4o (29.7 vs
  29.6; no seeds or CIs).
- The retriever LENS is itself fine-tuned (from Qwen3-Embedding-4B), separately and before FORGE's RL; MM-RQR's
  retriever is off-the-shelf and frozen.
- Gold documents: MM-BRIGHT's passages from web pages linked in StackExchange answers plus Gemini-found pages,
  pre-screened by GPT-4o and kept only with unanimous expert approval; hard negatives from Google searches on a
  GPT-4o-written query (20 URLs per query).

### WikiSeeker's comparisons

**It does have a no-rewrite baseline** (image still in the retrieval key in every row):

| where | no-rewrite row | with the Refiner |
|---|---|---|
| Table 8, E-VQA retrieval R@1 (query strategies) | original query 14.6 | 25.5 |
| Table 4, M2KR retrieval | "w/o. Refiner" | "w. Refiner" (e.g. E-VQA R@1 43.1) |
| Table 7, end-to-end answer accuracy | Refiner ✗: E-VQA 42.35, InfoSeek 31.68 | Refiner ✓: 53.92 / 43.47 (55.62 / 44.72 with the Inspector) |

Table 8's full ladder: original query 14.6 → image caption 16.1 → zero-shot expansion 18.8 (expansion + caption
18.3) → RL Refiner 25.5. That mirrors our no-rewrite → untrained 3B → run 6, but with the image always in the key, so
even its "caption" row isn't caption-only and can't measure the value of the Refiner reading the image.

Against other systems:

| table | compares against | metric |
|---|---|---|
| Table 3, E-VQA test, InfoSeek val | RAG systems: CLIP I-T, Wiki-LLaVA, LLM-RA, mR2AG, ReflectiVA, EchoSight, CoRe-MMRAG, OMGM | retrieval recall (E-VQA R@1 44.1, InfoSeek 67.0) |
| Table 4, M2KR | retrievers: CLIP, FLMR, PreFLMR | R@K, pseudo-recall |
| Table 6, VQA accuracy | the same RAG systems, plus RoRA-VLM | answer accuracy (E-VQA 55.6, InfoSeek 44.7) |

Table 3's R@1 (44.1) is far above Table 8's (25.5): Table 8 most likely reports the first retrieval stage alone and
Table 3 the result after reranking, so the two aren't directly comparable.

### What this means for MM-RQR

- **FORGE's no-rewrite baseline is the same as ours** (question + caption → text retriever); its rewriter reads the
  caption, ours the image. Our caption-only ablation (`2026-11-04-novelty.md`) is FORGE's pipeline rebuilt on our data.
- **WikiSeeker's main claim is end-to-end and in-domain**; its rewrite-vs-no-rewrite evidence is an ablation inside
  a system whose retriever always sees the image.
- **MM-RQR's comparison is retrieval-only and out-of-domain**: the rewriter against no rewrite and against prompted
  rewriters on MRMR, with the rewrite as the image's only route to the retriever.
