# Evidence anchor guardrail for MM-RQR

This implements the direct rewriting wrapper in Kotte and Arora,
[*Preserving Evidence Anchors: Query-Rewriting Guardrails for Retrieval-Side Grounding*](https://aclanthology.org/2026.groundlm-1.62/),
Section 3.2, Algorithm 1, and Appendix B, adapted to the team's MRMR setup.

## What the wrapper does

1. Extract **rare terms**, **named entities**, and **numeric strings** from the
   original captioned query. Rare terms have corpus IDF above 3.5, or are absent
   from the corpus. Count document frequencies over the same captioned documents
   with the repository's BM25 analyzer; do not use relevance labels.
2. Ask the VLM for a short search query that retains those exact anchors.
3. Check rare terms and entities by case-insensitive substring, and check numbers
   as complete digit runs. Also require token edit distance divided by the longer
   sequence length to be at most 0.5.
4. If any check fails or there is no rewrite, search with the original captioned
   query. Otherwise search with the rewrite.

For example, a rewrite that turns **120 mm** into **1120 mm** loses the numeric
anchor **120** and falls back. A rewrite can also fail the edit limit even if it
contains all anchors. The paper's numeric rule protects digits; it does not
check a measurement's full meaning, units, or sign on its own.

We choose spaCy `en_core_web_sm` because the paper does not name its NER
checkpoint. We use case-folded whitespace tokens for edit distance, omit
structural image labels from the check, and keep image captions as evidence.
The same MM-RQR VLM receives query images and the captioned text in both
conditions. The defaults are greedy generation and 100 new tokens, as in the
paper's direct condition. This is a reproduction of the wrapper logic on MRMR,
with these choices; it does not reproduce the paper's datasets or reported scores.

## Local check

From the repo root:

```bash
python -m unittest discover -s tests -p "test_anchor_guard.py" -v
```

## Run the first Design comparison

Use a fresh trial folder. You need the team's MRMR corpus and query files,
caption cache, query images, and retrieval index. The supplied project ZIP has
saved scores and selected examples, so it cannot run this benchmark by itself.
On Sol, follow `docs/sol.md` and `docs/team.md` for the compute allocation and
source `scripts/grpo/sol_env.sh` in your repo clone. Do not install packages in
the team's shared Python environment.

**1. Prepare anchors on CPU.** If you already have a separate Python 3.12
environment with the data and BM25 dependencies plus spaCy, use it. Otherwise
the following Bash commands create one for this step:

```bash
mkdir -p runs
trial_dir="$(mktemp -d "$PWD/runs/anchor_guard_design.XXXXXX")"
anchor_python="$trial_dir/cpu_env/bin/python"

uv venv --python 3.12 "$trial_dir/cpu_env"
uv pip install --python "$anchor_python" spacy pyyaml numpy pillow pyarrow 'fsspec[http]' tqdm bm25s PyStemmer
"$anchor_python" -m spacy download en_core_web_sm
PYTHONPATH="$PWD" "$anchor_python" scripts/rewrite/04_build_anchors.py \
  --subset design --out-dir "$trial_dir/anchors"
```

Preparation writes `anchors/design.jsonl` and `anchors/design.meta.json`
with the selected anchors and model/IDF settings. The later steps reject stale
anchors if the query or captions have changed.

**2. Generate two sets of rewrites.** Use the same VLM and settings in your
team's GPU environment. On Sol use an allocated GPU session; on the desktop
use the repo's long-job launcher. If you change terminals, set `trial_dir`
to the same absolute directory created above.

```bash
uv run python scripts/rewrite/01_prompted_vlm.py \
  --subset design --model Qwen/Qwen2.5-VL-3B-Instruct --batch-size 8 \
  --prompt-variant anchor_direct --out-dir "$trial_dir" --out-name direct

uv run python scripts/rewrite/01_prompted_vlm.py \
  --subset design --model Qwen/Qwen2.5-VL-3B-Instruct --batch-size 8 \
  --prompt-variant anchor_direct --out-dir "$trial_dir" --out-name constrained \
  --anchors "$trial_dir/anchors"
```

The first run has the direct prompt alone; the second adds per-query anchor
instructions. Append uses the **first** run's rewrites, as in the paper.
Applying validation to existing rewrites is possible but tests only the check
and fallback, without anchor prompting.

**3. Evaluate four ways to search.** Use the same query set and retriever
on one machine. These commands use the team's primary 8B retriever:

```bash
uv run python scripts/eval/eval_stage2.py --subset design --retriever dense \
  --embedder Qwen/Qwen3-Embedding-8B --batch-size 4 --results-dir "$trial_dir/original"

uv run python scripts/eval/eval_stage2.py --subset design --retriever dense \
  --embedder Qwen/Qwen3-Embedding-8B --batch-size 4 --rewrites "$trial_dir/direct" \
  --rewrite-mode replace append

uv run python scripts/eval/eval_stage2.py --subset design --retriever dense \
  --embedder Qwen/Qwen3-Embedding-8B --batch-size 4 --rewrites "$trial_dir/constrained" \
  --rewrite-mode guarded --anchors "$trial_dir/anchors"
```

**4. Compare the results.** With the default captioner and 8B retriever:

```bash
tag="design/dense-Qwen3-Embedding-8B/metrics.json"
python scripts/eval/compare_anchor_guard.py \
  --original "$trial_dir/original/Qwen2-VL-2B-Instruct/$tag" \
  --candidate replace "$trial_dir/direct/eval-replace/$tag" \
  --candidate append "$trial_dir/direct/eval-append/$tag" \
  --candidate guarded "$trial_dir/constrained/eval-guarded/$tag"
```

The table reports nDCG@10 and Recall@100 on the 0–1 scale, the percentage of
queries whose nDCG@10 fell by **more than 0.05** versus their original query,
and the fraction of guarded queries that used their rewrite. It checks matching
query IDs, subset, retriever, and candidate cutoff. The guarded JSON also lists
missing anchors, edit ratios, and fallback reasons for rejected rewrites.

Inspect a few accepted and rejected examples. A low harm rate can come from
falling back often, so report acceptance beside harm. Long captions combined
with the 100-token cap may make the edit constraint hard to satisfy. Measure
that before changing thresholds, and label any changed settings as a separate
experiment. The lexical checks do not establish that an accepted rewrite is
semantically faithful or that it improves retrieval.

## Verification

- 116 CPU tests passed; six optional training tests were skipped.
- A synthetic run exercised corpus counting, the spaCy interface with a test
  entity recognizer, per-query prompts with a stub VLM, real BM25 scoring,
  both fallback checks, and the paired harm calculation.
- Full MRMR scoring and actual VLM generation remain to be run on the team's
  data and environment. No synthetic result should be reported as MRMR performance.
