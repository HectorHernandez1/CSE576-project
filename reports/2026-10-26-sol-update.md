---
title: "MM-RQR update: the first full-weight runs on Sol"
subtitle: "CSE 576, Team 2. Five GRPO runs with every weight of the 3B trained, October 26, 2026"
geometry: margin=2.2cm
fontsize: 10pt
colorlinks: true
---

# Summary

The GRPO pipeline now runs on ASU's Sol cluster, where one A100 80 GB trains **all 3.75 billion weights** of the
Qwen2.5-VL-3B rewriter, RQR's own setting, instead of the rank-16 LoRA the RTX 5090 could fit. Since Friday,
October 24, five full-weight runs have trained and been scored on MRMR with the same captioned index and the same
retrievers as every earlier number, and the team of five can submit runs from their own accounts with one command.

Three results, all under the Qwen3-Embedding-8B retriever with the rewrite replacing the query, the paper's setting:

1. **The best knowledge score of the project: 67.7 nDCG@10** (run 6, RQR's recipe on full weights), against 67.1
   for the best 5090 run and 63.6 for the original query. Under the 4B retriever 67.4, also the best.
2. **A lexical gain the LoRA never had.** Under BM25, run 6 scores 58.6 on knowledge against 54.8 for the best 5090
   run and 52.6 untrained: the full-weight rewriter keeps the content terms a word-matching retriever needs, where the
   LoRA runs dropped them. Nearly four points, well outside the one-point noise floor.
3. **A clean separation of two effects the 5090 could not separate.** With no length shaping at all, full-weight
   training lifts design from 15.2 (untrained) to 41.5; run 3's length shaping on the 5090 reached 57.3. So most of the
   design recovery comes from training itself, and the shaping is worth the remaining 16 points, which is what runs 7
   to 9 measure.

The open gap is design: 41.5 against 57.3. The fifth run, run 15, is the cleanest negative result so far and has its own section below. Three runs added run 3's length shaping on full weights (runs 7, 8 and 9,
the last with the penalty retuned so that rewrites land at run 3's ~100 tokens, which they did). All three recovered
part of design and all three gave back the knowledge gain, so the shaping does not transfer: on full weights, shorter
rewrites drop the answer terms knowledge needs, where run 3's LoRA kept them. That is the negative result of the week
and the reason the next reward ranks instead of measuring closeness (section "What the runs taught"). The first run
with that reward, run 13, finished Sunday night and missed (knowledge 62.8, design 31.7): the ranking signal was
flat and the length penalty took over again. Its reading, and what changes before the next reward trains, close the
section.

# The Sol setup, in brief

One A100 80 GB on the `public` partition with the class QOS (24 h per job). Full fine-tuning in fp32 master weights
(a learning rate of 1e-6 is below bf16's resolution), Adafactor (Adam's states did not fit next to the frozen
reference model the KL term needs), vLLM colocated on the same card for sampling, checkpoints every 50 steps with
automatic resume and resubmission. A 300-step run takes 4 h 40 min at 50 s a step; the MRMR evaluation 45 min. The
MRMR index was rebuilt on Sol from the same captions and reproduced the desktop's no-rewrite row within noise on every
subset (knowledge 63.6 / 63.4, design 71.7 / 71.3), so Sol and 5090 numbers are comparable. Data, weights, indexes and
the Python environment live in one shared copy; a teammate's whole setup is clone, submit.

# Results on MRMR

nDCG@10 x100, Qwen3-Embedding-8B retriever, rewrite replacing the query. Bold is the best trained number per column.
Noise floor: 1 point on knowledge, theorem and negation; 4 on design and traffic.

| | knowledge | theorem | negation | design | traffic | rewrite length (tokens) |
|---|---|---|---|---|---|---|
| original query, question + captions | 63.6 | 48.2 | 11.1 | 71.7 | 57.0 | |
| untrained 3B | 64.4 | 49.8 | 5.3 | 15.2 | 50.1 | ~500 (cap) |
| run 3, 5090, LoRA 2e-5 + length shaping | 67.1 | 49.4 | 9.8 | **57.3** | **53.3** | ~100 |
| run 6, Sol, full weights 1e-6, no shaping | **67.7** | 48.5 | 7.0 | 41.5 | 48.7 | 385 |
| run 7, Sol, run 6 + run 3's shaping | 65.2 | 47.6 | 9.6 | 44.6 | 48.7 | 72 |
| run 8, Sol, run 7 at 5e-6 | 62.2 | 47.7 | 8.9 | 63.4 | 50.0 | 65 |
| run 9, Sol, run 6 + shaping from 200 tokens | 64.7 | 48.6 | 8.1 | 52.0 | 45.9 | 104 |
| run 13, Sol, run 6 + ranking reward + run 9's shaping | 62.8 | 47.6 | 8.0 | 31.7 | 51.4 | 152 |
| run 15, Sol, run 6 + the 8B retriever as the reward (scored on the 5090) | 65.4 | 49.2 | 7.4 | 20.4 | 51.1 | 112 |

Under BM25, knowledge: untrained 52.6, run 3 54.8, **run 6 58.6**, run 7 52.1, run 8 45.9, run 9 53.0, run 13 51.5, run 15 52.2. Under the 4B retriever, knowledge:
run 3 67.4, run 6 67.4, run 7 65.2. Full tables with recall@100 for every run and retriever are in `docs/results.md`.

**The three runs that matter, on one card.** Run 3 was always a 5090 number. Run 6's weights were re-scored on the 5090 with the desktop's index (knowledge and BM25 agree with Sol within 0.3; design and traffic move several points, because greedy decoding diverges between the cards on the two small subsets), and run 15 was scored there. Same card, same index, same retrievers:

| 5090, 8B retriever | knowledge | theorem | negation | design | traffic | BM25 knowledge | length |
|---|---|---|---|---|---|---|---|
| run 3, LoRA 2e-5 + length shaping | 67.1 | 49.4 | 9.8 | **57.3** | **53.3** | 54.8 | ~100 |
| run 6, full weights, no shaping | **68.0** | 49.4 | 7.4 | 35.7 | 51.9 | **58.6** | 385 |
| run 15, run 6 + the retriever as the reward | 65.4 | 49.2 | 7.4 | 20.4 | 51.1 | 52.2 | 112 |

![Run 6 training curves: reward, KL and completion length](../results/grpo/3b_full/curves.png){width=100%}

# What the runs taught

**Full weights at RQR's rate match the LoRA at twenty times the rate on knowledge, and keep more of the question.**
Run 6 moves slowly (KL under 0.015 for the whole run, dev gain from -0.055 to -0.044) and never shortens its rewrites,
yet it ties the best 5090 run under the dense retrievers and beats it clearly under BM25. Long rewrites that keep
the question's terms are not the problem the 5090 runs suggested; dropping terms is.

**The dev reward and MRMR disagree, and more optimisation makes it worse.** Run 7 added run 3's length shaping and
reached the best honest dev gain of the project, -0.020 at 72-token rewrites, and lost 2.5 knowledge points to run 6
while its BM25 knowledge fell to the untrained level. Run 8, the same at five times the rate, reached a dev gain of
zero with its KL exploding past 10. Together with run 4 on the 5090 (best dev reward, worst MRMR), three runs now show
the embedding reward paying for rewrites that sit *near* the answer without the terms that *distinguish* it from the
site's other answers. This is the central finding of the week, and the reason the next reward ranks instead of
measuring closeness.

**Length trades answer terms against question terms, and on full weights the trade cannot be tuned away.** Run 6's
385-token drafted answers score best on knowledge (67.7) and poorly on design (41.5); run 8's 65-token restatements of
the question score best on design of any trained rewriter (63.4, near the original query's 71.7) and below the
untrained model on knowledge (62.2). Run 9 was the direct test: the penalty retuned to land at run 3's ~100 tokens,
and it did (104), with run 3's dev curve (final gain -0.028 against -0.022), and still knowledge fell to the untrained
level (64.7) while design reached only 52.0. The LoRA in run 3 kept the drafted-answer content while trimming words;
the full model, told to be shorter, drops the answer terms. So the length penalty is retired as a lever on full
weights, and the retrieval reward pays for both kinds of term at once instead of steering through length.

**Rates.** 1e-6 is stable on full weights; 5e-6 collapses. Both ends are now measured.

**The first ranking reward was flat, and a flat reward hands the run to whatever else is in it.** Run 13 paid the
reciprocal rank of the accepted answer among the ~150 accepted answers of the same site, as a gain over the original
question, with run 9's length shaping alongside. Over 300 steps the rewrite's rank score on the dev set never left
0.52 (the question's own: 0.58) and the top-1 rate never left 45 percent; the rewards within a group differed by
noise. The length penalty did not, so the policy shortened from 390 to 152 tokens and the rewrites became
templates with the question's terms gone: knowledge 62.8, design 31.7, BM25 knowledge at the untrained level.
Two rules follow for every reward experiment from here: a candidate reward is first scored offline on the MRMR
rewrites of runs 3, 6 and 9 and must order them as MRMR does, and no length penalty rides along with it.

# Run 15: the retriever itself as the reward

Every failed run optimised a proxy (the 0.6B embedder) against a metric computed by the 8B retriever. Run 15 removed
that gap: run 6's recipe, no length penalty, with the Qwen3-Embedding-8B itself as the reward embedder on a second
A100. An offline check favoured it first: on the MRMR rewrites of the eight scored runs, the 8B's cosine gain tracks
the knowledge nDCG per query at a Spearman of 0.55 against 0.38 for the 0.6B, and it orders the runs as MRMR does.

![Run 15 training curves: the dev reward rises at all six evaluations](../results/grpo/3b_full_r8b/curves.png){width=100%}

The dev reward rose at every evaluation (-0.079 to -0.041), the completion length fell from about 400 to 250 tokens
with no length term in the reward, and MRMR fell below run 6 on every subset but theorem (table above). The reward is not the contradiction: under the 8B, run 15's MRMR rewrites earn a *lower* gain than
run 6's (-0.014 against -0.001), so on the benchmark the reward ranks the two runs correctly. What improved was the
reward on the StackExchange dev set, whose targets are accepted answers: short, specific, one claim. The policy
learned to commit to one short answer, and MRMR's gold documents are explanations. The same dev question through
the three runs (full rewrites in `results/grpo/<run>/examples.jsonl`):

> *Question (3dprinting-2931):* extruder calibrated to 50/100 mm, replaced, still severely under-extruding; 0.4 mm
> nozzle; Slic3r and Marlin settings listed (layer height, filament diameter 2.94, 184 °C, steps per unit 1450, ...).
>
> *Run 3:* "...severe under-extrusion with their new extruder, despite calibrating it to extrude exactly 50/100 mm.
> The user has tried various settings in Slic3r and Marlin, but the issue persists..." (63 words: the question's terms, kept)
>
> *Run 6:* "...The nozzle is a 0.4 mm, and the filament diameter is 2.94 mm... the relevant documents would include:
> Slic3r settings: the layer height, first layer height, filament diameter, extruder temperature, and extrusion
> multiplier. Marlin settings: the steps per unit, default acceleration, default retract acceleration..." (271 words:
> every setting named, a drafted answer)
>
> *Run 15:* "(1) The essential problem is that the extruder is not extruding the filament correctly, resulting in a
> messy print. (2) The relevant documents should include information on how to calibrate the extruder, check the
> filament diameter, and adjust the extrusion settings in Slic3r and Marlin. (3) The answer should include
> instructions on how to calibrate the extruder..." (70 words: a template, the numbers and settings gone)

So the embedder, the length rules and the learning rate are not the lever; after five runs that each changed one of
them, all below run 6, the training targets are. Full notes: `docs/grpo_runs.md`, "Fifteenth run" and "Reward check".

# Next

- **The data.** Run 15 says the training targets are the gap. The next change is to them: targets that look like
  the benchmark's documents (BRIGHT's construction, the documents an accepted answer links to, from the same
  StackExchange dump), and a dev set drawn from MRMR-like corpora so a run that drifts away from the benchmark shows
  it at the first evaluation, not after six hours. Planned, not started.
- **A reward that is checked before it trains.** The next reward candidates (a penalty for dropping the question's
  identifying terms; a denser ranking signal, nDCG@10 or recall@k over a small pool of hard negatives) are scored
  offline on the MRMR rewrites of runs 3, 6 and 9 first; only one that orders those runs as MRMR does gets a training
  run, on run 6's recipe with no length penalty. Design note of the ranking reward and run 13's outcome:
  `docs/retrieval_reward.md`.
- **Team runs** on run 6's recipe: the append-scored reward and a second seed, from teammates' own accounts.
- **The 7B** on four cards stays on hold until a 3B recipe beats run 3 on MRMR; it also needs a research account,
  since the class account cannot reach the multi-GPU nodes for more than four hours.

The run notes with every number and the reasoning per run are `docs/grpo_runs.md`; the board of best runs is at
its top.
