# Short neutral expansion pilot

Question: does a manually written short, neutral expansion recover design retrieval
relative to the existing E-VQA seed-0 append rewrites? This is exploratory: the team
has already inspected MRMR, and manual edits change wording and length together.
It is not evidence of better training or a pure length ablation.

## 1. Prepare on Sol (CPU interactive session)

Run from your own checkout after transferring the new scripts to it:

```bash
python3 scripts/eval/short_expansion_ablation.py prepare \
  --queries data/mrmr/design/queries.jsonl --subset design \
  --n 20 --seed 42 --max-words 30 \
  --out results/short_expansion/design_seed42
```

The output directory must not already exist, to preserve the fixed sample and edits.
Edit `worksheet.jsonl` in VS Code. Each line is a JSON object. Inspect its question
and referenced image; fill `expansion` and set `reviewed` to `true`. Follow the rule
in `manifest.json`: at most 30 whitespace-separated words, neutral retrieval terms
justified by the question/image, no unsupported measurements or inferred failures.
Do not inspect relevance labels, gold documents, or per-query scores while editing.
An empty expansion is allowed with an explanation in `notes`.
Manual review cannot be automated by the export validator.

Example of the editable fields (do not copy the example into every query):

```json
{"expansion": "motor mount non-welded 6061-T6 aluminum allowable stress yield strength", "reviewed": true, "notes": "Material and component retained from question; neutral search terms."}
```

Export after completing every sampled query:

```bash
python3 scripts/eval/short_expansion_ablation.py export \
  --work results/short_expansion/design_seed42
```

## 2. Evaluate on the team's evaluation machine

Coordinate with Hector to copy the exported `rewrites/design.jsonl` to the same
relative path on his evaluation checkout. Model scoring belongs on the 5090,
not a Sol login node. Use the same captions, corpus, index, instruction, and depth
as the original and existing append runs. Freeze the worksheet before scoring.

```bash
scripts/launch.sh short_expansion_design \
  uv run python scripts/eval/eval_stage2.py \
  --subset design --retriever dense \
  --embedder Qwen/Qwen3-Embedding-8B --batch-size 4 --k 100 \
  --rewrites results/short_expansion/design_seed42/rewrites \
  --rewrite-mode append
```

The evaluator scores the full subset; unsampled queries fall back to original.
Do not report that full-subset aggregate as the pilot score. The next command
restricts all three methods to the fixed 20 sampled query IDs.

## 3. Produce the paired report

Run where all three metric files are accessible (copy the short-run metrics back
to your own checkout if necessary). The original and E-VQA metrics are tracked in
the repository; the new metrics come from step 2.

```bash
python3 scripts/eval/short_expansion_ablation.py report \
  --work results/short_expansion/design_seed42 \
  --original results/Qwen2-VL-2B-Instruct/design/dense-Qwen3-Embedding-8B/metrics.json \
  --current results/grpo/3b_full_evqa/rewrites/merged/eval-append/design/dense-Qwen3-Embedding-8B/metrics.json \
  --short results/short_expansion/design_seed42/rewrites/eval-append/design/dense-Qwen3-Embedding-8B/metrics.json
```

`report.md` and `report.json` contain paired differences, bootstrap intervals, and
wins/losses for the same sample. An interval crossing zero is inconclusive. Do not
revise expansions repeatedly against these results and present them as held out.

Outputs under `results/short_expansion` are ignored by default; explicitly stage
the intended small files if sharing. Avoid committing image copies or rankings.
