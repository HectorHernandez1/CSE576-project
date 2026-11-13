# The training dataset for the MM-RQR rewriter's RL training (Oct 28, 2026)

Related docs in `review/`: `2026-10-28-distinction.md`, `2026-10-27-training-data.md`.

## Q. So, given all the context so far, and the important realizations in the distinction.md, what would be the training dataset for our MM-RQR RL policy training of the rewriter?

**Short answer:** train on **E-VQA + InfoSeek from M2KR's training splits, about 14k questions**, picked by how badly our own frozen retriever does on them. Make the **gold Wikipedia passage** the reward target, not the answer. Use **MM-BRIGHT** as the dev set and keep **MRMR** as the zero-shot test. StackExchange stays out of the first run and becomes the baseline you compare against.

### The first training set

| | What |
|---|---|
| Source | `BByrneLab/multi_task_multi_modal_knowledge_retrieval_benchmark_M2KR`: the E-VQA train split (~212k, 50k-passage corpus) and the InfoSeek train split (~100k, 100k-passage corpus) |
| Size | ~7k per dataset, ~14k total (WikiSeeker's scale) |
| Selection | Score every candidate with **our** pipeline (question + caption → Qwen3-Embedding over that dataset's passage corpus). Then sample by the gold passage's rank, mostly the ones it misses. WikiSeeker's E-VQA bins were 500 / 1000 / 1000 / 2500 / 2000 across ranks [1–5] / [6–10] / [11–20] / [21–200] / miss. This keeps reward variance inside each GRPO group. |
| Per example | image + question, gold passage text, ~100 hard negatives from the same corpus (BM25 + Qwen3-Embedding top-k) |
| Dropped | OK-VQA (its positives are pseudo-labels), LLaVA, OVEN for now |
| Dev | MM-BRIGHT multimodal→text, 1,585 queries, the post-Sep-2026 revision (answer images removed), for checkpoint selection only |
| Test | MRMR, untouched, scored with the 8B retriever |

### The reward changes with the data
- **Quick version (data only, no code change):** put the gold passage text in the `answer` field. `reward.py` already computes `cos(rewrite, answer) − cos(original, answer)` from that column ([reward.py:145](../mmrqr/train/grpo/reward.py#L145)), so the policy gets pulled toward explanatory passages instead of short answers like "1887". Wikipedia passages can be long, so check the embedder's truncation length.
- **Better version:** the gold passage's rank among its ~100 hard negatives, scored as a gain over the original query. This one needs real code in `reward.py`. It's the WikiSeeker / FORGE / Region-R1 design, still with our frozen text retriever.

### Why StackExchange isn't in the first run
This goes against the "20% StackExchange" line in the distinction doc. StackExchange examples have no gold document, only an accepted answer. Mixing them in means either two reward types in one GRPO run, or run 13's site-pool MRR, which was mostly noise. It also breaks the one-variable comparison. So the first experiment is:
1. Run 6's recipe on StackExchange vs on E-VQA + InfoSeek, at equal steps, two seeds each, evaluated on MRMR.
2. Then the new data at 5–10× the steps. At run 6's step count the policy only sees ~600 of the 14k questions.
3. The same run with captions instead of images. This is the ablation that separates us from FORGE.

Add StackExchange back as a breadth slice only once there's a rank reward that works for it.

### What gets added later, by MRMR subset
- **Knowledge, multi-hop:** WebQA (~17k, the MMEB-train slice only).
- **Theorem:** ScienceQA with each question's *lecture* as the gold document. We'd be building this ourselves, and it's grade-school level.
- **Negation / design / traffic:** only synthetic data covers these. Generate it with a strong VLM from sources outside MMMU, MMMU-Pro and PIN-14M.

### Risks to state up front
- **Image types differ.** E-VQA and InfoSeek are natural photos (species, landmarks); MRMR's images are mostly diagrams and charts. This is the biggest risk.
- **Which subsets should move.** Expect gains on knowledge first. Theorem probably won't move, and design could get worse.
- **Overlap check.** Check MRMR's knowledge corpus against Wikipedia before claiming zero-shot.

Building it takes a new builder script (M2KR → the `text` + `images` record layout plus gold passage and negatives), then the existing captioner (`01_caption_train_images.py`) on the M2KR images. I can write the builder if you want.

### Alternative (not planned): DPO on gold-scored pairs instead of GRPO
*Added Nov 4, 2026.* The plan above trains with GRPO, online: at every step the policy writes 16 rewrites, the reward scores each against the gold section, and the policy moves toward the ones above the group's average. No (prompt, chosen, rejected) pairs exist anywhere in that loop.

If GRPO keeps failing on the new data, the same gold set can drive **DPO** instead:
1. For each training question, sample 16 rewrites from the current policy (the untrained 3B, or the best GRPO checkpoint).
2. Score them with the same reward: `cos(rewrite, gold section)` under the frozen embedder.
3. Keep **(question + image, best rewrite, worst rewrite)** as one preference pair. Drop questions whose best and worst score nearly the same, since they carry no signal.
4. Train the policy with DPO on the pairs (TRL's `DPOTrainer` takes VLM inputs).

The gold section still decides which rewrite is "chosen"; it is never one of the pair.

| | GRPO (the plan) | DPO (alternative) |
|---|---|---|
| learns from | fresh samples every step | a fixed set of pairs collected once |
| reward at train time | computed live | none; baked into the pairs |
| cost and stability | rollouts every step; KL and length need tuning (runs 4, 8) | one sampling pass, then supervised-style training; cheaper and steadier |
| weakness | reward hacking showed up as the dev reward rising while MRMR fell (runs 4, 8, 15) | can't improve past what the sampled rewrites already contain; iterate (resample from the DPO model, re-pair) to push further |

When it would make sense: the E-VQA GRPO runs again show the dev reward rising while MRMR falls, or training is too unstable to compare seeds. Because the pairs come from the same reward, DPO inherits the proxy's blind spots. It changes how the policy learns, not what it's paid for.
