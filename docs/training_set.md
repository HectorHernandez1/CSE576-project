# Training set: how the StackExchange build works and what it produced

The README section "Training set" has the commands and the totals. This page keeps the filter, the download
mechanics and the history of the build (Oct 10 to 11, 2026).

A question is kept when it has an accepted answer with `pm_score >= 1` (accepted and not downvoted), 1 to 4 images
that all download, 50 to 4,000 characters of text, and an answer of 50 to 6,000 characters. Text comes from the post
HTML with each `<img>` replaced by an `<image N>` placeholder, so records have the MRMR layout
(`text` + `images[{n, path, sha1, ...}]`) and `text_assembly`, the captioner and `build_content` work on them
unchanged. The dump has no question titles. Images are fetched from `i.sstatic.net` (where `i.stack.imgur.com`
moved) and stored by content hash under `data/stackexchange/images/`, downscaled to 1,024 px. The host sits behind
Cloudflare and answers a burst of parallel downloads with a 429 challenge page for a minute or two (the first full
run, at 16 workers, lost 30 to 90% of each site's questions that way), so downloads are paced
(`training_data.download_rate`, 8 requests/s over 4 workers), a 429 pauses every worker and retries with doubling
backoff, and a site that still had throttled questions is not marked done, so a rerun retries just those.
Each site is scanned in full first (text only, 1,000 to 2,000 rows/s), then images are fetched for a seeded random
sample of its candidates until 1,500 are kept, so a big site costs only the images it contributes: the first run
fetched every image of a site before the merge applied the cap and spent 85 min on electronics (14k questions kept,
1,500 used), which would have made the full build a multi-day job.

- **Sites:** every non-meta site except Stack Overflow (6.5M questions, mostly code and error screenshots).
  Estimate from the first parquet shard of each of the 177 sites (Oct 10, 2026): about 53k image+accepted pairs
  before the text filters, more on the multi-shard sites (math, physics, tex, electronics), 45k under the
  1,500-per-site cap. Highest yields: blender, mathematica, graphicdesign, ux, puzzling, diy.
- **Leakage:** MM-BRIGHT is built from 29 StackExchange sites; its 1,541 query post ids (from
  `mm-bright/MM-BRIGHT` `examples/<domain>.parquet`) are excluded by (site, post id). `psychology` maps to
  `cogsci.stackexchange.com` and `medicalsciences` to `health.stackexchange.com`, the sites' names in the dump;
  `bioacoustics` opened after the dump. MRMR's queries come from MMMU-Pro, not StackExchange.
- **Split:** 5% dev by a hash of the record id (stable across reruns and caps); `train.jsonl` / `dev.jsonl`.
- Smoke run (3dprinting, 300 rows): 35 candidates, 1 dead image, 34 kept with 56 images, 4 s.
- **Full build (finished Oct 11, 2026, 15:08; ~20 h of wall clock over two days, most of it waiting on the
  image host):** 171 sites, **70,548 train / 3,726 dev** questions, 103,472 unique images (104,060 image slots:
  71% of questions have one image, 21% two, 6% three, 2% four), 13 GB under `data/stackexchange/images/`,
  13 questions dropped for an image over 50:1. 23 sites hit the 1,500 cap (apple, askubuntu, blender, dba, diy,
  electronics, gaming, gis, magento, math, music, photo, physics, puzzling, salesforce, scifi, serverfault,
  sharepoint, stats, superuser, tex, unix, ux); the long tail is thin (8 sites under 10 questions). More than the
  45k estimate because the multi-shard sites were only sampled from their first shard in the estimate.
  `logs/build_stackexchange.part1.log` + `logs/build_stackexchange.log` are the run.

## E-VQA training set (Nov 2026, branch `training-data`)

Why: across nineteen runs on the StackExchange set, two optimizers (GRPO, VGPO) and three rewards, the best MRMR
knowledge gain over the untrained model is about 3 points (runs 3 and 6), run 3 did not reproduce on two more seeds
(runs 16, 17), and VGPO scored below GRPO (runs 18, 19); run 15 points at the targets (accepted answers teach the policy to commit to
an answer). The plan and its reasoning are in `review/suggestion.md`. This set changes only the data: image +
question -> the Wikipedia section that answers it, the section in the record's `answer`, so the reward code is
unchanged and run 6 on this set against run 6 on StackExchange is a one-variable test.

- **Source:** Encyclopedic-VQA from M2KR (`BByrneLab/multi_task_multi_modal_knowledge_retrieval_benchmark_M2KR`,
  configs `EVQA_data` and `EVQA_passages`); images from `BByrneLab/M2KR_Images` (`EVQA/inat.zip`, 8.9 GB, read by
  range requests one image at a time; `EVQA/google-landmark.tar`, 2.8 GB, streamed once, pooled members kept).
- **What M2KR holds (checked Nov 3, 2026):** train 167,369 questions over 115,975 images (62% iNaturalist, 38%
  Google Landmarks), valid 9,852, test 3,750; image-disjoint splits; one gold passage per question, always present in
  the split's corpus (train 50,205 passages, valid 50,753); 92% of questions are `automatic`, 8% `templated`. Gold
  sections are a median 121 words (90th percentile 332): about as long as the StackExchange answers (136), shorter
  than MRMR knowledge's documents (389, `target-dataset-alignment` audit). What differs is the kind of target, an
  encyclopedia section from a corpus rather than a reply that commits to an answer, not its length.
- **Selection (WikiSeeker's hit-rank sampling):** a pool of 20,000 train questions (one per image, seeded) is
  captioned with the index captioner, each question + caption is embedded with the reward embedder and its
  instruction (`configs/grpo.yaml`), and the gold section's rank among the 50k train passages decides its bin:
  500 / 1,000 / 1,000 / 2,500 / 2,000 questions at ranks 1-5 / 6-10 / 11-20 / 21-200 / 201+ (`evqa_data.bins`). A
  bin with too few candidates gives what it has and the build prints the shortfall. Dev is 256 questions drawn
  uniformly from a 512-question pool of the valid split (ranked against the valid corpus, for the record).
- **Commands:** `scripts/train/03_build_evqa.py pool`, then `scripts/grpo/01_caption_train_images.py --data-dir
  data/evqa --files pool_train.jsonl pool_dev.jsonl`, then `03_build_evqa.py sample`; train with
  `--set paths.train_data=data/evqa`. Outputs: `data/evqa/{pool_train,pool_dev,train,dev,ranks_train,ranks_dev}.jsonl`,
  `images/`, `image_index.jsonl` (img_path -> saved image, the resume point), `build_summary.json` (rank stats, bins).
- **Leakage:** MRMR's queries come from MMMU-Pro and its knowledge corpus from PIN-14M, not Wikipedia photo QA;
  MM-BRIGHT is StackExchange. Nothing to exclude, but check MRMR knowledge's corpus for Wikipedia sections before
  calling the transfer zero-shot in the paper.
- **Known risk:** the images are nature and landmark photos, MRMR's are mostly diagrams and charts.
- **Built on Sol, Nov 3–4, 2026** (Sai, `/scratch/vmanda12/CSE576-project/data/evqa`): pool 19,999 train + 512 dev
  questions, 20,509 images (1.9 GB) in 21 min (one iNaturalist image lost to an HTTP 504; the reader now retries 5xx);
  captions for all 20,459 new images, ~30 min on one A100 after a ~20 min first start-up (imports from the shared env
  on BeeGFS). Gold ranks under Qwen3-Embedding-0.6B with question + caption: train pool median 111 of 50,205
  passages, R@10 0.270, R@200 0.576; dev pool median 82 of 50,753, R@10 0.283. Every bin filled (available at ranks
  1-5 / 6-10 / 11-20 / 21-200 / 201+: 4,407 / 1,001 / 1,139 / 4,964 / 8,488), so **train.jsonl has 7,000 questions,
  dev.jsonl 256**. The 6-10 bin was the binding one: a pool much under 20k would not fill it.
- **Outcome (Nov 5, 2026; runs 20 and 21 in [grpo_runs.md](grpo_runs.md)):** run 6's recipe on this set scored 60.0
  and 62.6 on MRMR knowledge against 67.7 and 67.5 on StackExchange (every paired CI below zero). The policy learned
  one-sentence answers: E-VQA questions were generated from a sentence of their gold section, so the closest rewrite
  to the section is that sentence, the answer. Not worth extending with InfoSeek (same construction).
