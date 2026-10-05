# M1 proposal guide (Team 2, Project 11: MM-RQR)

For the team to review. This maps each section of the course proposal template to the facts we already
have, where they come from, and what is still missing. Last updated Oct 4, 2026.

## Links

- Overleaf project (the working copy): https://www.overleaf.com/project/6ab72238e86a0a4bea2b7e8f
- Paper source in this repo: [`latex/acl_latex.tex`](latex/acl_latex.tex)
  (https://github.com/HectorHernandez1/CSE576-project/blob/main/proposal/latex/acl_latex.tex)
- Bibliography in this repo: [`latex/custom.bib`](latex/custom.bib)
  (https://github.com/HectorHernandez1/CSE576-project/blob/main/proposal/latex/custom.bib)
- **Overleaf and the repo are identical as of Oct 4, 2026** (`acl_latex.tex` and `custom.bib` checked by checksum,
  `figures/mmrqr_pipeline.png` uploaded to Overleaf). Abstract and Related Work came from Overleaf into the repo;
  the Methodology went from the repo into Overleaf. Later Overleaf edits are not in the repo until copied back.
- Page count (Oct 4, evening): 5 pages in total. The body ends at the bottom of page 4 and References start at
  the top of page 5, so the body meets the 4-page limit if references do not count.
- Title: "MM-RQR: Reasoning-Based Query Rewriting for Multimodal Retrieval with GRPO".

## Rules

- **Due:** Sunday, Oct 4, 2026, 23:59, on Canvas ("M1: Project Proposal", 15 points, file upload), one submission
  per team. Source: Canvas announcement "Project Proposal Deadline Extended!" (Sep 29, 2026). The assignment
  stays open for late upload until Oct 5, 23:59.
- **Format:** 4 pages, official ACL template, citations as (Name, Year). Source: Prof. Gupta's Canvas announcement
  of Sep 25, 2026, "Your proposal should be 4 pages long and should cover all or most of the points given in the
  template". It does not say whether references count. Draft in the team Overleaf.
- **LaTeX source:** `latex/acl_latex.tex` and `latex/custom.bib` are the same files as in Overleaf (see Links).
  Written so far, by the team: Introduction, Objectives, Expected Impact, Future Extensions. Still TODO markers:
  Abstract, Related Work and all of Methodology. The PDF is 3 pages: 2 of body, 1 of references.
- **Section numbers differ.** The paper puts Related Work third, so Methodology is section 4 there (4.1 data,
  4.2 models, 4.3 training). This guide keeps the course template's numbering (3.1, 3.2, 3.3).
- **Graded on (course guidelines):** problem statement, literature survey, datasets, models, illustrations and
  motivating examples.
- **Course policy:** generative AI is banned on written assignments unless explicitly permitted. This file holds
  facts, numbers and structure only. Write the proposal prose yourselves.
- **Numbers:** anything marked *(repo)* was measured by us and is in the main `README.md`. Anything marked
  *(paper)* comes from the cited paper; items marked *(recheck)* were copied from our planning notes and should be
  confirmed against the PDF before they go in the proposal.

## Where each section stands

| Template section | Owner | Material ready? | Source |
|---|---|---|---|
| Abstract | ___ | Written (Overleaf, Oct 4) | Task tracker A1, B1, B2 |
| 1 Introduction & problem statement | Sai Ganesh | Facts ready, Figure 1 to draw | Below; MRMR and RQR papers |
| 2 Objectives & research questions | Sai Ganesh | Ready | Below |
| 3.1 to 3.3 Methodology (Section 4 in the paper) | Hector | Written, 680 words, 2 tables, 3 figures | Task tracker A5, B8 to B10 |
| 4 Plan & timeline | ___ | Ready | Below |
| 5 Expected contributions | ___ | Ready | Below |
| 6 Related work | ___ | Written (Overleaf, Oct 4) | Task tracker A2 |
| 7 Future extensions | ___ | Ready | Below |

## Task tracker (Oct 4)

Put a name in **Owner** and change **Status** to `done` when finished. Section numbers are the paper's
(Methodology is Section 4). Edit in Overleaf; Hector copies Overleaf back into the repo.

### A. Get the body to 4 pages

Done: the body fits in 4 pages. The contributions table a teammate added was removed (it belongs in the
mid-term report), the timeline table is pinned under its heading, and the last sentence of Future Extensions
was removed. Any new text now has to be paid for with a cut somewhere else.

| ID | Section | Now | Target | What to cut | Owner | Status |
|---|---|---:|---:|---|---|---|
| A1 | Abstract | 215 words | 140 | Done Oct 4. The two results sentences and the comparison list were removed; this also closes B1 and B2. | Hector | done |
| A2 | 1 Introduction | 471 words | 415 | Done Oct 4. Last paragraph ("Concisely, our novelty claim is") and the repeated BRIGHT sentence removed. | Hector | done |
| A3 | 7 Future Extensions | 124 words | 52 | Done Oct 4. Four sentences removed (definitions of retrieval and re-ranking, world model). The "two latter stages" wording is still there, see B5. | Hector | done |
| A4 | 6 Expected Impact | 136 words | 88 | Done Oct 4. First three sentences removed. The section still lists no contributions. | Hector | done |
| A5 | 4 Methodology | Figure 3 and Table 2 separate | side by side | Done Oct 4. Saved about 0.15 page; the figure is now 53% of the page width. | Hector | done |

### B. Fix what the sections say differently

| ID | Section | Issue | Fix | Owner | Status |
|---|---|---|---|---|---|
| B1 | Abstract | Quotes Qwen3-Embedding-4B numbers (64.8 to 69.2, 43.5 to 46.0). Methodology and Sandipan's agreement use 8B. | Use 8B (knowledge 63.4 to 69.6, theorem 48.2 to 51.4) or drop the numbers (see A1). | Hector | done (sentence removed) |
| B2 | Abstract | Promises a comparison with "a text-only rewriter that uses image captions". Methodology no longer mentions it. | Drop it from the abstract, or Hector adds one sentence to 4.2.1. | Hector | done (sentence removed) |
| B3 | 2 Objectives | Item 2 says "reward model". The reward is computed by a frozen embedder; nothing is learned. | Say "a reward computed from the question and accepted answer". | Sai Ganesh | done (teammate reworded it in Overleaf) |
| B4 | 2 Objectives | Item 2 promises "a separate split for model selection". Methodology does not describe one. | Hector adds a sentence to 4.1, or the phrase is dropped. | Hector / Sai Ganesh | open |
| B5 | 7 Future Extensions | Calls retrieval and re-ranking "the two latter stages of our pipeline". The pipeline has two stages and re-ranking was dropped. | Describe re-ranking as a possible added stage. | ___ | open |
| B6 | 2 Objectives | Item 3 says rewriters "of equal and larger size". The 72B was not run; we cite the paper. | Say so, or drop "and larger". | Sai Ganesh | done (now "of comparable size"; 72B sentence removed) |
| B7 | 2 Objectives | The course template asks for research questions; the section has objectives only. | Add RQ1 to RQ3 from section 2 of this guide if space allows. | Sai Ganesh | open |
| B8 | 4 Methodology, Figure 1 | Caption says rewriting "helps only the 7B", but the 3B is slightly positive on knowledge and theorem (+1.0, +1.6). | Say "clearly helps only the 7B". | Hector | open |
| B9 | 4 Methodology | Says MRMR's queries came from "MMMU"; the paper and the citation say MMMU-Pro. | Change to MMMU-Pro. | Hector | done |
| B10 | Figure 3 (pipeline PNG) | Labels differ from the text: "~500 tokens" (500 is a maximum); the green evaluation box also holds the baseline; "Caption doc images" (queries too); no BM25; "per task" (we report per subset). | Edit `figures/mmrqr_pipeline.svg`, re-export, re-upload to Overleaf. | Hector | open |

### C. Small corrections

| ID | Section | Issue | Owner | Status |
|---|---|---|---|---|
| C1 | 1 Introduction | Typos: "queries samples". | Sai Ganesh | done |
| C2 | 2 Objectives | Typos: "Training Train", "detereorates". | Sai Ganesh | done |
| C3 | 7 Future Extensions | Typos: "improves the actual retrieval", "in reasonable amount". | ___ | done |
| C4 | 5 Timeline | Phase 2 still lists "Baselines", which are done. | ___ | done (Baselines moved to phase 1) |
| C5 | References | Entries written from memory, to check: RAG, BM25, Sentence-BERT, DPR, MTEB, GRPO, MMMU-Pro. "RANK1" in the first draft was mapped to Rank-R1. | ___ | done (all entries checked; the four 2026 ones against the PDFs) |
| C6 | Overleaf | The compile log shows one warning; open it and check. | ___ | open |

### D. Before submitting

| ID | Item | Owner | Status |
|---|---|---|---|
| D1 | Sandipan's answer on the reward. If none, the text already states the proposed option as the plan. | Hector | waiting |
| D2 | Ask the TA whether references count toward the 4 pages. The announcement says "4 pages long" and nothing about references; the course guidelines and the template give no limit. | ___ | open |
| D3 | Canvas cutoff confirmed: Oct 4, 23:59 (announcement of Sep 29). | Hector | done |
| D4 | AI policy: confirm with the TA or disclose any use. | ___ | open |
| D5 | Copy the final Overleaf text back into the repo. | Hector | open |
| D6 | One member submits on Canvas; everyone confirms the final PDF. | ___ | open |

Done since the last version of this list: final mode, authors with mentor and instructor, ACL boilerplate removed,
bibliography with 20 entries, model fixed as MM-RQR, Abstract and Related Work written, Methodology written with
two tables and three figures, pipeline figure in Overleaf.

## Decisions already made

- Prof. Gupta (Sep 28): a modeling project is preferred; both sides multimodal is more novel; GPT/Claude may be
  used inside the system.
- Sandipan (Sep 28): focus on the reasoning in stages 1 and 2.
- Team (Sep 29): the reranking stage is dropped. Two stages: MM-RQR query reasoner, then retrieval. RL is used in
  stage 1 only.
- Base method: RQR / TongSearch-QR (Qin et al., EMNLP 2025), extended to image + text queries.
- Prompt ablation (Oct 2-3, branch `prompt-ablation`, `results/rewrites_ablation/BRIEF.md`): prompt changes do
  not fix the two failure modes of the prompted baseline, so the effort goes into GRPO training.

## Plan sent to Sandipan (Hector's email, Oct 3)

- **Training data:** posts with images from StackExchange sites, following RQR's source data; about 20k (question, accepted answer) pairs before
  removing overlap with MM-BRIGHT.
- **First run:** GRPO on Qwen2.5-VL-3B on the RTX 5090 to get the loop working, then ASU Sol for the 7B and the
  full runs.
- **Baseline prompt:** v0 (BRIGHT's three steps) stays; no ablation variant is adopted.

## Sandipan's reply (Oct 4)

- **Reporting: agreed.** Qwen3-Embedding-8B is the main row, 4B secondary. Since the rewriter is also a Qwen
  model, he suggests adding a retriever from a different family later.
- **Reward: not decided.** He did not pick between the two rewards. He asked whether RQR handles images
  (it does not, see 3.2.2) and how we plan to use the query image, since RQR's reward compares (q, d+) with
  (q', d+) and an image in q complicates that. Our answer is in 3.2.2 and 3.3.
- **Ablation table.** He reads the contradiction subsets (negation, design, traffic) as a sign that query
  expansion should not be blind: the intent may sit in the query text or in the query image, the two have to be
  read together, and this is probably something to learn. He asked us to check negation samples; the result is
  in the main `README.md` ("Why negation drops").

## Our reply to Sandipan (sent by Hector, Oct 4; awaiting his answer)

- **Negation samples.** The drop is not from word expansion. Negation queries are image-only, so the no-rewrite
  query is the caption; the 3B rewrite is usually shorter and mostly says there is nothing contradictory to
  find, so it describes the task instead of the image. Example: gold "This image includes person, umbrella,
  handbag but no bus"; the caption mentions the woman, the umbrella and the bus; the rewrite is "there is no
  contradiction to find in this image"; the gold falls from rank 1 to outside the top 100. Appending the rewrite
  to the caption scores the same as no rewrite. We agreed this points to a learned rewriter that keeps what is in
  the query and image.
- **Reward and the query image.** The image goes into the policy only; the VLM writes a text query q'. The
  reward stays text against text: cos(q', d+) minus cos(q, d+), where q is the original text plus the image
  caption (our no-rewrite query), so the model is rewarded only when it beats the caption. Stated as the
  difference from FORGE, whose policy reads a GPT-4o caption and never the image.
- **Questions asked:** does this work as the first run, and is synthetic contradiction data (GPT or Claude
  writing an image or case paired with a rule it contradicts) worth trying, since StackExchange has no
  contradiction-style questions? A retrieval-based reward can be added later if needed.
- **Reporting, committed:** 8B main row, 4B secondary, and an embedder outside the Qwen family added later.

## Open decisions (waiting on Sandipan)

1. **Reward for the first run.** Proposed: RQR's reward, cosine(rewrite, accepted answer) minus
   cosine(original query, accepted answer), with Qwen3-Embedding-0.6B as the frozen embedder and no corpus
   search. Alternative: FORGE's style, a full retrieval per rollout scored by nDCG. Our answer to his question
   on the image was sent Oct 4 (above); waiting for his reply.
2. **Synthetic contradiction data.** Asked Oct 4 with the reward answer; see 3.1.
3. Is our difference from FORGE (we read the image, FORGE reads GPT-4o captions) enough?
4. MM-BRIGHT as a second test set, yes or no.

If there is no reply before submission, write the proposed options as the plan.

## 1 Introduction & problem statement

- **Problem:** expert users search with images plus text (microscope slide, circuit diagram, engineering drawing).
  The useful document is linked to the query by reasoning (which disease, which theorem, which violated rule), not
  by shared words or visual similarity.
- **Gap:**
  - The best system in the MRMR paper is a text embedder over image captions. Its score drops from 67.4 on
    Knowledge to 37.4 on Theorem and 36.6 on Contradiction *(paper, checked)*.
  - Prompted query reasoning helps only with a large VLM. In the paper a 2B rewriter hurts a strong retriever
    (Ops-MM-Embedding, knowledge 67.4 to 62.0) and a 72B rewriter helps *(paper, in main README)*.
  - We reproduced this *(repo)*: with Qwen3-Embedding-4B the 2B rewrite lowers every subset; the 7B rewrite raises
    knowledge 64.8 to 69.2, theorem 43.5 to 46.0 and traffic 46.6 to 52.0, but lowers design (61.9 to 58.8) and
    negation (7.4 to 6.3).
  - With the 8B retriever *(repo, branch `prompt-ablation`)* the 7B rewrite raises knowledge 63.4 to 69.6 and
    theorem 48.2 to 51.4 but lowers negation (11.1 to 9.4), design (71.3 to 55.2) and traffic (56.9 to 54.4). The
    3B rewrite collapses design to 15.2.
  - Three prompt variants did not fix the design or knowledge failures, which motivates training the rewriter.
  - Small RL-trained query reasoners work for text: RQR reports 27.9 nDCG@10 on BRIGHT with BM25, above GPT-4o
    at 26.5 *(recheck)*.
  - The only RL-trained multimodal one, FORGE, is a text model reading GPT-4o captions; it never sees the image
    *(paper, checked Oct 4)*.
- **Question:** can a small VLM learn through RL to reason over a query's images and text and rewrite it into a
  search query that retrieves the right expert documents, without large proprietary models?
- **Figure 1 (to draw):** one motivating example, original query, MM-RQR reasoning, rewritten query, correct
  document. Real examples with helped and hurt cases are in `results/rewrites/examples.md`.

## 2 Research objectives & questions

Objectives:
- Build MM-RQR, a small VLM that reasons over a multimodal query and writes a text query for retrieval.
- Train it with GRPO and an automatic retrieval-based reward (no human-written reasoning).
- Evaluate on MRMR per task against the baselines we already ran.

Research questions:
- RQ1: does RL-trained query reasoning transfer to expert multimodal queries?
- RQ2: does reasoning over the actual images beat reasoning over captions (text RQR on captioned queries)?
- RQ3: where does it help: Knowledge, Theorem or Contradiction? Our baseline shows design and negation resist
  prompted rewriting, so they are the test of whether training can fix what prompting cannot.

## 3.1 Dataset & data creation (Hector)

**Evaluation set: MRMR** (Zhang et al., ICLR 2026; `huggingface.co/MRMRbenchmark`). 1,435 expert-annotated
queries, 23 domains across 6 disciplines, image-text interleaved queries and documents *(paper, checked)*.

| subset | task | queries | docs | qrels | unique images | query source | document source |
|---|---|---:|---:|---:|---:|---|---|
| knowledge | Knowledge | 555 | 26,223 | *todo* | *todo* | MMMU-Pro knowledge questions | PIN-14M, web pages |
| theorem | Theorem | 512 | 14,257 | 1,236 | 575 | MMMU-Pro calculation questions | BRIGHT theorems, web pages |
| negation | Contradiction | 200 | 800 | 200 | 200 | COCO images | synthetic descriptions |
| design | Contradiction | 88 | 700 | 88 | 115 | DesignQA cases | Formula SAE rulebook |
| traffic | Contradiction | 80 | 796 | 144 | 997 | synthetic cases | driving handbook |

- Counts are *(repo)* except sources, which are from MRMR Table 2. The two *todo* cells were never written down;
  get them on the GPU machine from `data/mrmr/knowledge/` (`wc -l qrels.tsv`, count of `images/`).
- Category sizes *(paper)*: knowledge = Art 157, Medicine 167, Science 137, Humanities 94; theorem = Math 60,
  Physics 104, Engineering 190, Business 158.
- Positives per query *(paper)*: about 2 for knowledge, theorem and traffic; exactly 1 for negation and design.
- Negation in the paper is a 4-way choice per query; our corpus pools all 800 descriptions, so our negation
  numbers are not comparable to the paper's.

**Preprocessing** *(repo, all done and reproducible with `scripts/index/01` to `04`)*:
- Download skips the `vision` page-screenshot column (only screenshot retrievers need it).
- Images are stored once by content hash and downscaled to 1024 px.
- Every image in documents and queries is captioned by Qwen2-VL-2B-Instruct with the prompt "Describe the
  image" (MRMR's best reported setup). `<image N>` placeholders become `[Image N: <caption>]`.
- Documents are embedded with Qwen3-Embedding (0.6B, 4B, 8B) into a FAISS flat index, plus a BM25 index.
- No tokenization, stopword or lemmatization steps of our own; the embedder and BM25 library handle text.
- Difference from the paper: the official knowledge run captions only the 993 gold-pool documents; we caption
  all 26,223. This is harder and is why our knowledge number is lower (63.4 vs about 68.0 with 8B). Emulating the
  official setup gives 69.3 vs the paper's 70.4.

**Template bullets that need a one-line answer:**
- Data augmentation: the generated captions are our only synthetic data.
- Human annotation: none. We use MRMR's expert-verified relevance labels, so no guidelines, tool or
  inter-annotator agreement apply.

**Training set (chosen, still to build): posts with images from StackExchange sites, following RQR's source data.**
- MRMR has no training split, so training data comes from elsewhere.
- RQR built its training data from StackExchange (question, accepted answer as the positive document) and kept
  text-only posts. We keep the posts that have images.
- Size: about 20k (question, accepted answer) pairs before deduplication.
- Deduplication: remove anything overlapping MM-BRIGHT, which is also built from StackExchange.
- Leakage: MRMR queries come from MMMU-Pro, so MMMU material is excluded.
- The reward only needs the accepted answer, so no retrieval corpus is required for training.
- **Possible second step, not decided (to ask Sandipan): synthetic contradiction data.** StackExchange has no
  contradiction-style questions, so training on it may not help negation, design and traffic. Idea: use GPT or
  Claude (allowed inside the system, Prof. Gupta Sep 28) to write pairs of an image or case and a rule or
  description it contradicts, and add them to the training set. It must not be built from MRMR's own sources
  (its COCO images, the Formula SAE rulebook cases, the driving handbook cases), or it is training on the test
  set. Only after the first GRPO run works.
- Left for the midterm report, once built: the per-site breakdown, how many pairs survive deduplication, and
  images per question.

**Second test set (optional): MM-BRIGHT** (Abdallah et al., 2026): 2,803 queries, 29 domains *(paper, checked)*.
**Text-only control (optional):** BRIGHT.

## 3.2.1 Baselines (all run, numbers in the main README)

- Row 1, no rewriting: BM25 and Qwen3-Embedding 0.6B / 4B / 8B over captioned documents. The 8B row reproduces
  the paper on theorem (48.2 vs about 47.3).
- Row 2, prompted VLM rewriting with BRIGHT's three-step prompt: Qwen2-VL-2B, Qwen2.5-VL-3B, Qwen2.5-VL-7B,
  replace and append modes.
- Not run: Qwen2.5-VL-72B (skipped for compute; cite the paper's numbers), GPT/Claude as rewriter, text
  TongSearch-QR on captioned queries (needed for RQ2), FORGE (compare on MM-BRIGHT only).
- Limitations to state: captions lose visual detail; prompted small VLMs drop the query's specifics (design),
  guess wrong names (knowledge) and write a reasoning trace where the task needs a contradicting caption
  (negation).

## 3.2.2 Proposed model: MM-RQR

- Stage 1 (ours): a VLM policy (Qwen2.5-VL-3B, then 7B) reads the query text and images, reasons, and outputs a
  text query.
- Stage 2 (frozen): Qwen3-Embedding over the captioned index we already built (8B as the main row, 4B
  secondary, agreed with Sandipan Oct 4), plus BM25.
- Changes from RQR: text LLM becomes a VLM; the reward embedder matches our retriever; training data has images.
- **Where the image goes: into the policy only.** The policy (the rewriter being trained) reads the query text
  and the image itself and writes a text query q'. The retriever and the reward only ever see text.
- **Against the two prior methods** *(papers, checked Oct 4)*:

  | | policy reads | reward |
  |---|---|---|
  | RQR | text only (Qwen2.5 text model; text-only posts) | cosine gain against the positive document, frozen bge-base-en-v1.5 |
  | FORGE | query text + a GPT-4o caption of the image; never the image | nDCG@k from a real retrieval with its LENS retriever |
  | MM-RQR (ours) | query text + the image | RQR's cosine gain for the first run (open decision 1) |

- The policy input and the reward are separate choices. Switching to a FORGE-style retrieval reward later does
  not change what the policy reads; copying FORGE's caption-only policy would remove our difference from it.
- **Figure 2 (to draw):** the two-stage pipeline with stage 1 highlighted. The team deck has a pipeline slide.

## 3.3 Training & evaluation

- GRPO as in RQR: 16 sampled rewrites per query; RQR used lr 1e-6, KL 0.008, 500 max completion tokens, and
  about 16 h (1.5B) to 48 h (7B) on 4 x 80 GB GPUs *(recheck)*.
- Reward for the first run: see open decision 1. RQR's formula *(paper, checked Oct 4)*: the mean over positive
  documents of cos(q', d+) minus cos(q, d+), from a frozen embedder.
- How the reward handles the image: it stays text against text. q' is text and the accepted answer d+ is text.
  For the original query q we use its text plus the image caption, which is our no-rewrite query. The policy is
  therefore rewarded only when its rewrite does better than the caption. No multimodal embedder is needed.
- Limit to state: StackExchange has no contradiction-style questions, so this reward may not fix negation,
  design and traffic. Options: a retrieval-based reward later, or synthetic contradiction data (3.1).
- Compute: first GRPO pass of the 3B on one RTX 5090 (32 GB); then ASU Sol for the 7B and full runs.
- Reward shaping ideas from the ablation: score "original + rewrite" instead of the rewrite alone; penalise
  dropped numbers and terms; cap length.
- Metrics: nDCG@10 (main) and Recall@100, per subset and category. Our evaluator matches the official MRMR
  evaluator to 5 decimals.
- Noise floor *(repo)*: repeated runs differ by up to 1 nDCG on knowledge, theorem and negation and up to 4 on
  design and traffic (88 and 80 queries). State this next to any claimed gain.
- BLEU, ROUGE, accuracy and perplexity from the template do not apply to retrieval.

## 4 Plan & timeline

| Phase | Dates | Tasks | Status |
|---|---|---|---|
| 1 | Sep 28 - Oct 5 | Proposal; MRMR download and eval harness | Harness done |
| 2 | Oct 6 - Oct 19 | Baselines; build StackExchange training set; first 3B GRPO pass on the 5090 (midterm exam Oct 8) | Rows 1-2 and prompt ablation done early |
| 3 | Oct 20 - Oct 25 | First small MM-RQR training run; midterm report Oct 25 | |
| 4 | Oct 26 - Nov 16 | Full GRPO training (3B, then 7B); ablations (images vs captions, reward) | |
| 5 | Nov 17 - Nov 27 | Error analysis, per-task results | |
| 6 | Nov 28 - Dec 4 | Poster (Dec 2), final report and slides (Dec 4) | |

## 5 Expected contributions

- An RL-trained query reasoner that reads the query image itself, evaluated on MRMR. Do not claim "first RL
  multimodal query rewriter"; FORGE is.
- A reproducible MRMR baseline with every document captioned, including the finding about the paper's
  knowledge setup.
- Per-task analysis of when a rewrite helps or hurts, including the Contradiction tasks.
- A multimodal training set of about 20k StackExchange questions with images.

## 6 Related work: what to read

PDFs are in Hector's project folder under `03_papers/`; arXiv numbers are given for everyone else.

Must read (abstract, introduction and method figure are enough for the proposal):

| # | Paper | arXiv | Why |
|---|---|---|---|
| 1 | RQR / TongSearch-QR (Qin et al., EMNLP 2025) | 2506.11603 | Basis of stage 1 |
| 2 | MRMR (Zhang et al., ICLR 2026) | 2510.09510 | Our benchmark; Section 5.2 and Appendix F.3 are the rewriting baseline |
| 3 | BRIDGE / FORGE (2026) | 2604.07201 | Closest prior work; the proposal must say how we differ |
| 4 | BRIGHT (Su et al., ICLR 2025) | 2407.12883 | The text benchmark and the source of our rewriting prompt |

Skim for related work:

| # | Paper | arXiv | Why |
|---|---|---|---|
| 5 | Survey of Reasoning-Intensive Retrieval (2026) | 2605.00063 | Map of the field; we sit in query-side reasoning |
| 6 | MM-BRIGHT (2026) | 2601.09562 | Second multimodal test set |

One line each, cite only: Rank-R1 (2503.06034) and Retro* (2509.24869) for rerankers; ReasonEmbed (2510.08252)
and RaDeR (2505.18405) for reasoning-aware retrievers; RAR-b (2404.06347); Frustratingly Simple Retrieval
(2507.01297). EKLAV is about rerankers, which we dropped; leave it until after the proposal.

Gap statement to support: RL-trained query reasoners are text-only or read captions instead of images; prompted
VLM reasoning pays off only with large models; no trained query reasoner has been tested on MRMR.

## 7 Potential future extensions

- A reasoning reranker stage (Rank-R1 / Retro* style).
- A reasoning-aware retriever in stage 2 (ReasonEmbed / RaDeR style) trained with MM-RQR.
- Iterative retrieve-and-reason loops.

## Before submitting

See the task tracker near the top of this file.
