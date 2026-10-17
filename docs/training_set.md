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
