# Training data for MM-RQR: what the literature used, and what we should train on

Written Oct 27, 2026. Companion to `2026-10-27-project-review.md`. Every paper below was pulled from arXiv (or its
GitHub / Hugging Face page) and checked for three things: what is trained, how, and on which data. Sources were
read through targeted questions over the paper's PDF or HTML, not end to end.

## 1. Two terms to get straight first

- **GRPO trains the policy, not the reward model.** In MM-RQR the reward model is frozen: it is the embedder that
  scores each rewrite. GRPO (or any replacement) updates the **query rewriter**. "A different reward model" and "a
  different optimizer" are separate knobs, and should be separate experiments.
- **VGPO** is *Visually-Guided Policy Optimization for Multimodal Reasoning* (arXiv 2604.09349, Apr 2026,
  code at `github.com/wzb-bupt/VGPO`). It is a drop-in replacement for GRPO or DAPO. It re-weights advantages using
  a "visual focus score" from the model's attention, to keep the policy looking at the image during long reasoning.
  It was trained and evaluated on math and visual-reasoning data with verifiable answers: ViRL39K, Geo3K and MMK12.
  - It changes how the policy is optimized, not what it is rewarded for.
  - Our measured problem is that the reward and the training data disagree with MRMR, not that the policy ignores
    the image. So VGPO is unlikely to move MRMR by itself.
  - Worth one run, but only against a fixed reward and data.

## 2. The novelty claim: does nobody train a multimodal query rewriter?

**The claim is false as written.** Several 2025–2026 papers train a multimodal model with RL (all of them GRPO or a
GRPO variant) to produce or refine retrieval queries:

| paper | what is trained | input | RL and reward | task / data | MRMR? |
|---|---|---|---|---|---|
| **BRIDGE / FORGE** (Mounis et al., 2604.07201, Apr 2026) | Qwen2.5-7B **text** LLM as query rewriter | query text + GPT-4o caption (never the image) | GRPO; nDCG@k from the LENS retriever over the corpus | MM-BRIGHT, reasoning-intensive | no |
| **WikiSeeker** (Zhu et al., 2604.05818, Apr 2026) | Qwen2.5-VL-3B "Refiner" that writes `<think>` and then a refined query for a dense retriever (EVA-CLIP-8B + Qwen3-Embedding-0.6B); plus an "Inspector". The closest method to ours | image + question | GRPO; retrieval reward + format reward | E-VQA, InfoSeek, M2KR, WikiWeb2M corpus | no |
| **Region-R1** (Hu & Tu, 2604.05268, Apr 2026) | Qwen2.5-VL-3B picks a query-side image crop (not a text rewrite) | image + question | r-GRPO; ΔMRR, ΔnDCG, Δrank, Δmargin over the full image | E-VQA, InfoSeek (train and eval) | no |
| **GRAPE** (Zhang et al., 2509.23370, v2 May 2026) | Qwen2.5-3B (text) / Qwen2-VL-7B (multimodal) query rewriter for a frozen CLIP | text, or image + text for CIRR | GRPO; rank of the target image in the corpus | Flickr30k-CN, CVLUE, XM3600, CIRR; text-to-image | no |
| **MMSearch-R1** (Wu et al., 2506.20670, ACL 2026) | Qwen2.5-VL-7B search agent that writes text search queries | image + question | GRPO; answer accuracy × search penalty + format | FVQA (5k train), web search | no |
| **DeepMMSearch-R1** (Narayan et al., 2510.12801, Apple) | Qwen2.5-VL-7B; crafts image and text search queries, self-corrects | image + question | SFT, then GRPO; GPT-judged answer correctness + format | DeepMMSearchVQA (10k, built from InfoSeek), FVQA | no |
| **RIME** (Wu et al., 2604.22280, Apr 2026) | VLM rewrites inputs ("recaptioning", explanation) inside a generative embedding model | image/video/doc + text | Rewrite SFT, then GRPO; format + similarity gap + process reward | ~1.4M MMEB-style pairs SFT, ~15k RL | **yes, 50.2** |
| **ReWAM** (Jiang et al., 2609.15296, Sep 2026) | Qwen3-VL-8B reasoner + Qwen2-VL/Qwen3-VL embedders | image + text | GRPO-style policy optimization with margin rewards | MMEB-train (662k), LLaVA-Hound, ViDoRe, VisRAG | **yes, 53.3 (4B) / 51.4 (7B)** |
| VaME (2609.33402), LaME (2606.13061), Embed-RL | multimodal embedders with latent or CoT reasoning; VaME uses RL | image + text | VaME: RL with a semantic decoding reward | MMEB-V2 training data | yes, 51.4 / 49.8 / 46.8 |
| **UME-R1** (Lan et al., 2511.00405) | reasoning-driven generative multimodal embedding | image + text | SFT, then RL | MMEB-V2 | yes (48.0, as reported in RIME's table) |
| HIVE (Abdalla et al., 2604.07220, Apr 2026) | nothing in the query stage (GPT-4o writes a compensatory query); retriever fine-tuned | caption + top-k results | none | MM-BRIGHT, 41.7 nDCG@10 | no |
| MARVEL (Kasem et al., 2604.07079, Apr 2026) | prompted GPT-4o query expansion; only the retriever is trained (on an "MM-BRIGHT training split", like BRIDGE) | GPT-4o caption | none | MM-BRIGHT, 37.9 | no |
| VISA-Agent (Abdalla et al., *Mathematics* 14(12):2197, 2026) | nothing; training-free agent turning visual content into symbolic text | off-the-shelf vision LLM output | none | MM-BRIGHT | no |
| MEMORA (Mahmoud et al., 2610.25282, Oct 18 2026) | a dense retriever trained on StackExchange with CoT annotations; prompted factor planner and reranking committee | GPT-4o visual description | none | MM-BRIGHT, 38.9 on multimodal→text | no |
| MR²-Bench (Zhou et al., 2509.26378, EMNLP 2026) | nothing; benchmark with a **prompted** GPT-5 rewriting experiment that does see the images | image + text | none | MR²-Bench (1,309 queries); rewriting lifts BGE-M3 18.7 → 23.1 | no |
| MRMR's own rewriting experiment (2510.09510) | nothing (prompted Qwen2-VL-2B and Qwen2.5-VL-72B) | image + text | none | MRMR | yes |

**MRMR scores of the trained-embedder family**, from ReWAM's Table 2 (read from the PDF):

| model | MRMR "All" |
|---|---|
| ReWAM, Qwen3-VL-4B | 53.3 |
| ReWAM, Qwen2-VL-7B | 51.4 |
| VaME-7B (2609.33402; from its own paper) | 51.4 |
| RIME-7B | 50.2 |
| LaME-7B (2606.13061) | 49.8 |
| Ops-MM-Embed-7B | 48.1 |
| UME-R1-7B | 48.0 |
| Embed-RL-4B | 46.8 |

These use MRMR's own protocol: images, not captions; Hit@1 on negation; a macro average over 11 subtasks. They
are **not comparable** to our per-subset nDCG with a frozen text retriever over captions. One rough reading is
still useful: ReWAM-4B's knowledge macro is (79.9 + 60.0 + 73.0 + 74.8) / 4 ≈ 71.9, against the paper's 68.0 for
Qwen3-Embedding-8B over captions. So trained multimodal embedders now beat the caption pipeline on MRMR knowledge.
That is the ceiling our approach competes with.

**Google Scholar cross-check (Oct 27, 2026).** The query "Multimodal reasoning intensive retrieval" (about 17,100
results) was checked on page 1. Scholar blocked automated access to later pages and to the newest-first sort.

Page 1 held:
- MM-BRIGHT, MRMR and MR²-Bench (benchmarks).
- ReWAM (already above).
- MEMORA (new, added above).
- A visual-document-retrieval survey (2602.19961).
- MultiHaystack (a benchmark).
- Reason-before-Retrieve (training-free composed image retrieval, CVPR 2025).
- AILMIR and FRTR (multimodal RAG, off-topic).

MEMORA's related work led to MARVEL and VISA-Agent (both added above).

**None of them changes the conclusion.** Every method on MM-BRIGHT except BRIDGE uses a prompted GPT-4o (or GPT-5) at
the query stage over a caption or symbolic description. BRIDGE trains its rewriter but feeds it captions. So on
reasoning-intensive multimodal retrieval, nobody trains a query rewriter that reads the image. That remains
MM-RQR's gap. MR²-Bench (1,309 queries, includes Biology, Cooking, Gardening, Physics, Chemistry and Earth Science)
is a second evaluation set worth adding for generalization.

### Read in full (Oct 27, 2026): what the three decisive papers actually do

All 18 papers in this section were downloaded from arXiv and their text extracted.
- **Read in full (main body):** WikiSeeker, BRIDGE and RIME.
- **Read at abstract and method level, plus full-text search:** the other 15, namely ReWAM, UME-R1, VaME, LaME, ARK,
  MR²-Bench, MEMORA, MARVEL, HIVE, Region-R1, GRAPE, MMSearch-R1, DeepMMSearch-R1, VISOR, and Zhu et al. 2024
  (interactive image retrieval).
- None of the latter changes the classification above:
  - VaME, LaME and Embed-RL join RIME and ReWAM as trained embedders.
  - ARK and MR²-Bench rewrite only with prompted GPT-5 / GPT-5.2.
  - VISOR is agentic RAG over page images.
  - Zhu et al. 2024 is training-free image retrieval.

**WikiSeeker (closest method).**
- **Policy and training:** the Refiner is Qwen2.5-VL-3B-Instruct, trained with GRPO in verl, vision tower frozen.
  Settings: lr 1e-6, global batch 32, group size 5, temperature 0.7, 600 steps.
- **Output:** `<think>` reasoning, then `<answer>{"refined query": ...}</answer>`.
- **Retriever:** off-the-shelf EVA-CLIP-8B image embeddings concatenated with **Qwen3-Embedding-0.6B** text
  embeddings, so the image stays in the retrieval key.
- **Reward:** two parts, "inspired by DeepRetrieval".
  - Format: +1, or −4 for malformed output.
  - Retrieval, by the gold entity's rank in the top 200: rank 1–5 → +4, 6–10 → +3.5, 11–20 → +3, 21–50 → +1,
    51–100 → +0.5, 101–200 → +0.1, miss → −2.5.
- **Training data:** 7,000 queries per benchmark, **sampled by the gold entity's rank under the base retriever**.
  For E-VQA that is 500 / 1,000 / 1,000 / 2,500 / 2,000 across rank buckets [1–5] / [6–10] / [11–20] / [21–200] /
  miss. So most training questions are hard or currently failing.
- **Transfer:** the E-VQA Refiner is deployed on M2KR's E-VQA split without retraining (same distribution).
- **Caption comparison:** Table 8 compares the original query (R@1 14.6), an *image caption* (16.1), zero-shot
  expansion with Qwen2.5-VL-7B (18.8), and the RL Refiner (25.5). The caption variant is prompted, not an
  RL-trained caption policy, so the image-vs-caption question is still open under equal training.

**BRIDGE / FORGE (closest task).**
- **Policy and training:** FORGE is Qwen2.5-7B-Instruct (text-only), given the question plus a GPT-4o caption,
  capped at 200 words / 256 tokens. Trained with GRPO, G = 8, lr 1e-6, 3 epochs on 4× H100.
- **Reward:** nDCG@k of the gold document under LENS (a fine-tuned Qwen3-Embedding-4B) over the corpus, with BM25
  and LENS hard negatives.
- **Training data is undisclosed.** It is "the MM-BRIGHT training split", but the public release has none, and
  the paper gives no size or source. Train/test separation can't be verified.
- **Ablation (MM-BRIGHT nDCG@10):**

  | configuration | score |
  |---|---|
  | raw text | 25.4 |
  | + GPT-4o caption | 27.8 |
  | + supervised (SFT) rewriter | 28.5 |
  | + RL rewriter | 29.7 |
  | GPT-4o as a zero-shot rewriter | 29.6 |
  | HyDE | 11.2 |
  | Query2Doc | 14.5 |

  - **RL barely beats a strong prompted model:** 29.7 against 29.6.
  - **Long pseudo-documents hurt:** HyDE and Query2Doc fall far below the raw query.
  - **Size isn't the lever:** a Qwen2.5-3B backbone (30.4) beats the 7B default; Llama-3.2-11B is best (31.0).
- **No image input and no seeds or CIs.**

> [!CAUTION]
> **🚩 BRIDGE/FORGE: no evidence that its training and test questions are disjoint**
> (checked Oct 27, 2026 against the paper, the HF dataset card and the GitHub repo)
>
> **What the paper says**
> - Training: FORGE is "trained for 3 epochs over the **MM-BRIGHT training split**". No size, domains, construction
>   or release are given.
> - Evaluation: "We evaluate BRIDGE on MM-BRIGHT … **2,803 queries** spanning 29 technical domains." The paper
>   never uses "test split", "held-out" or "dev split".
>
> **What the public record says**
> - The `mm-bright/MM-BRIGHT` card: "Total Queries: **2,803**". That is the whole benchmark. The only splits are the
>   29 domains; a search for any path containing "train" returns nothing.
> - The paper's code repo (`github.com/mm-bright/multimodal-reasoning-retrieval`) is empty.
> - So BRIDGE reports on every MM-BRIGHT query, and nothing public separates its training questions from them.
>
> **Two readings, neither verifiable**
> 1. **Same questions (test contamination).** FORGE's reward is `nDCG@k(LENS(q̂, C), {d+})`, with `d+` the gold
>    document. On test questions, GRPO directly maximizes the test gold documents' ranks for 3 epochs. That fits the
>    answer key, and the 29.7 would mean little.
> 2. **Different but unreleased questions (in-distribution training).** Same 29 StackExchange domains, corpus and
>    annotation style as the test set, compared against baselines that are all zero-shot on MM-BRIGHT
>    (Nomic-Vision, GME, GPT-4o rewriting). That's in-domain training against zero-shot baselines.
>
> **Telling either way:** with some form of test-distribution access and 3 epochs, the RL rewriter ties zero-shot
> GPT-4o (29.7 vs 29.6, no seeds or CIs).
>
> **Two smaller inconsistencies**
> - **The query count doesn't match the track.** The card puts the multimodal-to-text track (Task 2) on the
>   `examples` config: 1,585 queries. The other 1,218 are the Task 3/4 queries (1,585 + 1,218 = 2,803). BRIDGE
>   reports Task 2 but cites 2,803.
> - **Possible answer-image leakage in captions.** Until a fix in Sep 2026, `image_paths` also held images from the
>   accepted *answer* (934 images across 470 of the 1,585 `examples` queries). BRIDGE (Apr 2026) captions "once per
>   query" with GPT-4o. If it captioned all listed images rather than the first, its captions saw answer content.
>   The paper doesn't say which.
>
> **How to state it in our paper (factual, not an accusation):** "BRIDGE trains FORGE on an MM-BRIGHT split and
> evaluates on MM-BRIGHT; no disjointness between the two is reported. MM-RQR trains on separately built
> StackExchange data and evaluates zero-shot on MRMR." To be certain, ask the authors (an issue on their repo) for
> the split's size and its overlap with the 2,803 queries.
>
> | | BRIDGE / FORGE | MM-RQR |
> |---|---|---|
> | Training questions | "MM-BRIGHT training split", undisclosed | StackExchange, built by us, code in the repo |
> | Evaluation | MM-BRIGHT, the same source | MRMR, never seen in training |
> | Target-domain labels in the reward | yes (gold `d+`) | none |
> | Baselines | zero-shot, while FORGE trains on MM-BRIGHT | zero-shot, equal footing |

**RIME.**
- **What it trains:** a Qwen2-VL-2B/7B embedding model that rewrites both the query *and the documents* ("recaption"
  and "explanation") before embedding. Rewrite SFT on about 1.5M samples, then GRPO "Refine-RL" on about 15k
  samples (G = 8, KL 0.04, lr 5e-6).
- **A finding that bears directly on our run 15:** forcing a summarized answer hurts retrieval. In its Table 4:
  - Rewrite without a forced answer beats CoT by 4.4 points.
  - Dropping the answer improves CoT by 1.4 and rewriting by 2.3.
  - The paper's words: "summarized answers introduce extra retrieval noise, and mismatched answers can mislead
    generative embeddings."
- This is independent support for our diagnosis that run 15's policy "learned to commit to a short answer".

### What these three papers imply for MM-RQR's next run

1. **Reward shape (WikiSeeker).** A tiered rank reward with a miss penalty, over a real retrieved top-k, is much
   denser than run 13's reciprocal rank over about 150 site answers, where most rollouts sat near rank 100 and
   differed by noise.
2. **Training-set selection (WikiSeeker).** Sample training questions by how badly the base retriever does on them,
   not uniformly. Most of WikiSeeker's 7k questions are hard or currently failing, which keeps reward variance
   inside each group, the thing GRPO needs.
3. **Output format (BRIDGE, RIME).** Compact queries that restate and expand terms, with no committed answer.
   This matches run 3 (about 100 tokens, kept the question's terms) and explains runs 8 and 15.
4. **Scale (all three).** WikiSeeker: 7k questions, 600 steps × 32. BRIDGE: 3 epochs over its split. RIME: about
   15k RL samples. Our runs see 600 questions. The scale explanation (review, issue 4) is supported by every paper
   here.

**What survives as MM-RQR's novelty** is the specific combination, and the proposal should say exactly this:

> A small VLM that reads the raw query images, trained with RL using only a proxy reward (no in-domain relevance
> labels), to write a text query for a **frozen, off-the-shelf** text retriever over a captioned corpus, evaluated
> on **reasoning-intensive** multimodal retrieval (MRMR).

Against the closest work:
- **FORGE** reads captions, not images. It trains on in-domain MM-BRIGHT data with a real retrieval reward.
- **WikiSeeker** and **Region-R1** read images and use a retrieval reward, but on entity-centric knowledge VQA
  (E-VQA and InfoSeek), not reasoning-intensive retrieval.
- **RIME, ReWAM and UME-R1** are evaluated on MRMR, but they train the retriever (embedding model) itself; nothing
  is frozen.

Two consequences:
1. The **image-vs-caption ablation** (review, issue 5) is now the core experiment, because it is the only thing
   separating MM-RQR from FORGE.
2. RIME's 50.2 on MRMR is a different setting (a trained multimodal embedder, MRMR's own macro average) and is not
   comparable to our per-subset nDCG with a frozen Qwen3-Embedding. Cite it, and don't put it in our tables.

## 3. Is the training data really the problem?

Evidence **for** the data hypothesis:
- **Run 15.** The reward rose on StackExchange dev while MRMR fell. The policy learned to commit to a short answer,
  because that is what accepted answers look like.
- **BRIGHT's gold documents** are passages from pages linked in answers, not the answers themselves.
- **Every RL-trained rewriter in the table above trains on data with real gold documents and a real corpus.**
  FORGE, WikiSeeker and Region-R1 all compute the reward by ranking the gold document against a corpus. None of them
  uses closeness to an answer string.

Evidence **against** it being the whole story:
- **RQR used the same kind of target.** RQR trained a text rewriter on accepted answers from the same H4
  StackExchange dump and still raised BRIGHT BM25 from 14.5 to 27.9 (7B).
- **RQR trained far more.** It used about 10k to 30k questions and 16 to 48 hours of training. Our runs see 600
  questions.

**So test it, don't assume it.** Keep run 6's recipe and step count fixed and change only the data. Then repeat at 5
to 10 times the number of questions. If new data wins at equal scale, the hypothesis holds; if only scale helps,
it doesn't.

## 4. What our training data has to provide

1. **The query:** image + text, as in MRMR.
2. **A document corpus with gold relevance labels,** so the reward can be the gold document's rank among real or
   hard-negative documents. That is the reward FORGE, WikiSeeker and Region-R1 use, and it is what our run 13 tried
   without a real corpus.
3. **Gold documents that are explanatory passages** (an article, a lecture, a rule), not one-line answers. This is
   what run 15 points to.
4. **No overlap with the benchmarks.**
   - MRMR's queries come from MMMU-Pro, and its knowledge distractors from PIN-14M.
   - Keep MM-BRIGHT out of training and use it for development only.

## 5. Recommended datasets, ranked

### 1. Encyclopedic-VQA (E-VQA): train on it

- **Source:** Mensink et al., ICCV 2023.
- **What it is:** image + question → the Wikipedia article that answers it. The gold document is a full
  explanatory article, which meets requirement 3.
- **Size:** M2KR's packaging has 212k training examples with a 50k-passage corpus. The original knowledge base is
  about 2M Wikipedia pages.
- **Fit:** MRMR knowledge ("a document that helps answer the question").
- **Caveat:** many questions are entity recognition ("what species / landmark is this") followed by a fact lookup.
  That is less reasoning than MRMR, and it does nothing for theorem or contradiction.
- **Recent papers that use it:**
  - Region-R1 (2604.05268): train and eval, with a GRPO retrieval reward.
  - WikiSeeker (2604.05818): train, with a GRPO-trained VLM refiner.
  - DeepMMSearch-R1 (2510.12801): eval.
  - BERAG (2604.22678): eval.
  - *Bayesian Data Reweighting Improves Multimodal Retrieval for Knowledge-Based VQA* (2608.02907).
  - PreFLMR (2402.08327, ACL 2024): through M2KR.

### 2. InfoSeek: train on it, alongside E-VQA

- **Source:** Chen et al., EMNLP 2023.
- **What it is:** image + information-seeking question → Wikipedia entity article.
- **Size:** in M2KR, 100k train with a 100k-passage corpus. The official test labels are unreleased, so evaluate on
  the original validation set.
- **Fit and caveat:** same as E-VQA. Entity-heavy.
- **Recent papers that use it:**
  - MMSearch-R1 (2506.20670): part of FVQA's source data, and eval.
  - DeepMMSearch-R1 (2510.12801): its 10k RL/SFT set was built from 200k InfoSeek training samples.
  - Region-R1 (2604.05268): train and eval.
  - WikiSeeker (2604.05818): train and eval.
  - PreFLMR (2402.08327).

### 3. M2KR: the easiest single download for 1 and 2

- **Source:** Lin et al., *PreFLMR*, ACL 2024. Hugging Face:
  `BByrneLab/multi_task_multi_modal_knowledge_retrieval_benchmark_M2KR`.
- **What it is:** nine datasets in one retrieval format, each with train/val/test splits and its own passage corpus:
  - E-VQA, InfoSeek, OK-VQA (9k train, 110k passages), OVEN (339k), LLaVA, KVQA, WIT, IGLUE, and MSMARCO for text.
  - The authors checked image MD5s for train/test overlap.
- **Use:** take the image+question→text tasks (E-VQA, InfoSeek, OK-VQA, OVEN). Skip LLaVA, whose "documents" are
  conversation turns.
- **Caveat:** OK-VQA has no true gold documents. Its positives are pseudo-relevant passages that contain the answer,
  as the PreFLMR authors note themselves.
- **Recent papers that use it:**
  - WikiSeeker (2604.05818).
  - BERAG (2604.22678).
  - Bayesian Data Reweighting (2608.02907).
  - PreFLMR (2402.08327).

### 4. WebQA: a smaller slice, for multi-hop

- **Source:** Chang et al., CVPR 2022.
- **What it is:** multi-hop questions whose sources are text snippets and images. It is closer to "reasoning to
  find the document" than entity lookup.
- **Size:** about 17k pairs in MMEB-train.
- **Fit:** the knowledge subset, and the "reason about what the document must contain" step of BRIGHT's prompt.
- **Recent papers that use it** (all as part of their training mixtures):
  - RIME (2604.22280).
  - ReWAM (2609.15296).
  - VLM2Vec / MMEB.
  - M-BEIR / UniIR.

### 5. ScienceQA lectures: an experiment, for the theorem side

- **Source:** Lu et al., NeurIPS 2022.
- **What it is:** 21,208 science questions with images, each annotated with a **lecture** (a general explanation
  of the principle) and a solution.
- **The idea:** use the image + question as the query and the lecture as the gold document. That is the
  "explanatory document, not the answer" target, and it is close to MRMR theorem ("the theorem needed to solve the
  problem").
- **Caveats:**
  - It is grade-school level.
  - Lectures are shared across many questions, so the pool of unique documents is small. Use other subjects'
    lectures as negatives and check the pool isn't trivially easy.
  - I found no RL query-rewriter paper that trains on it. The closest use is Nyx (*Towards Mixed-Modal Retrieval for
    Universal RAG*, 2510.17354), which retrieves the lecture as context at evaluation. This would be our own
    construction, so present it as such.

### 6. MM-BRIGHT: the dev set, not training data

- **What it is:** 2,803 StackExchange queries with images, gold and negative document ids, and seven models'
  captions and reasoning traces (configs on `mm-bright/MM-BRIGHT`).
- **Why not training data:** there is **no train split**. All splits are per-domain test queries.
- **Why it is the right dev set:**
  - It is a reasoning-intensive multimodal retrieval benchmark with real gold documents.
  - Our training set already excludes its posts.
  - Using it for checkpoint selection fixes the test-set selection problem without touching MRMR.
- **Recent papers that use it:** BRIDGE (2604.07201), HIVE (2604.07220).

### 7. Synthetic MRMR-style data: the only option for contradiction

- **Why:** no natural training set has "retrieve the rule this image violates". The only way to get training signal
  for negation, design and traffic is to generate it.
- **Recent precedents for generated training data:**
  - MMSearch-R1's FVQA: GPT-4o wrote VQA pairs from web pages found for MetaCLIP concepts.
  - DeepMMSearchVQA: an automated pipeline built from InfoSeek.
  - HIVE: synthetic hard-negative contrastive data for its retriever.
  - ReasonEmbed's ReMixer: 82k reasoning-intensive text samples.
- **What to generate:** with a strong VLM, take image-bearing source documents that are **not** from MMMU, MMMU-Pro
  or PIN-14M, write a reasoning-intensive query, and keep the source passage as the gold document.

### Not recommended

- **MMEB-train as a whole** (used by RIME, ReWAM and UME-R1). Most of its VQA tasks have answer strings as targets,
  which repeats the accepted-answer problem. Take only WebQA (and OK-VQA through M2KR).
- **FVQA.** It has no fixed corpus: the reward is answer correctness from a live web search, so it can't give a
  retrieval reward.
- **CIRR, Flickr30k, XM3600** (GRAPE's data). The targets are images.
- **ViDoRe and VisRAG.** The corpora are page images, while ours is captioned text.

## 6. A concrete plan

1. **Data.** Mix E-VQA and InfoSeek from M2KR, plus WebQA, plus ScienceQA (query → lecture), and keep about 20%
   StackExchange so as not to lose domain breadth. That is roughly 20 to 50k questions. Every example needs a gold
   document and a corpus.
2. **Reward.** The gold document's rank among about 100 hard negatives drawn from that example's own corpus (BM25
   plus Qwen3-Embedding top-k), as nDCG@10 or recall@k, as a gain over the original query. This is the WikiSeeker /
   FORGE / Region-R1 design. It is denser than run 13's site-pool MRR because the negatives are retrieved, not
   random.
3. **Dev.** MM-BRIGHT (the multimodal-to-text queries) for checkpoint selection. MRMR stays untouched until the end.
4. **Controlled comparison.**
   - The same recipe (run 6: full weights, lr 1e-6, no length penalty) on StackExchange vs on the new mix, at equal
     steps.
   - Then the new mix at 5 to 10 times the steps.
   - Two seeds each.
5. **The ablation that defines the paper.** The same run with captions in place of images (the FORGE setting).

Sources not otherwise linked: VGPO 2604.09349; GRAPE 2509.23370; MMSearch-R1 2506.20670 and
`huggingface.co/datasets/lmms-lab/FVQA`; DeepMMSearch-R1 2510.12801; Region-R1 2604.05268; WikiSeeker 2604.05818;
RIME 2604.22280; ReWAM 2609.15296; UME-R1 2511.00405; HIVE 2604.07220; PreFLMR / M2KR 2402.08327; Nyx 2510.17354;
BERAG 2604.22678; Bayesian Data Reweighting 2608.02907; MM-BRIGHT data card `huggingface.co/datasets/mm-bright/MM-BRIGHT`.
