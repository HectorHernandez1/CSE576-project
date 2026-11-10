# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

# MM-RQR (CSE 576, Fall 2026, Project 11, Team 2)

Two-stage multimodal retrieval: **stage 1** a small VLM (Qwen2.5-VL-3B) rewrites an image+text query into a
reasoned search query, trained with GRPO (our contribution); **stage 2** a frozen retriever (Qwen3-Embedding
0.6B/4B/8B or BM25) searches a captioned MRMR index. Only the rewriter is trained.

Read `README.md` first: pipeline diagram, every command, the headline tables and "What to watch" for a training
run. Then, for the current state, in this order: `STATUS.md` (what has run), the "Best so far" and "Queue" tables
in `docs/grpo_runs.md` (which run is the baseline to beat, which rows are claimed), the "Runs so far" table in the
README. `docs/results.md` has every table in full, `docs/sol.md` the cluster, `docs/team.md` the five-person
workflow, `docs/training_set.md` the StackExchange build, `proposal/` the M1 proposal, `reports/` dated reports.

## E-VQA training set (branch `training-data`, Nov 2026): read this first if you work on it

Sai built a second training set, E-VQA (`scripts/train/03_build_evqa.py`, data on Sol at
`/scratch/vmanda12/CSE576-project/data/evqa`, readable by the team), and ran run 6's recipe on it (runs 20, 21) against
run 6's second seed (run 11). Training on it lowered MRMR knowledge in replace mode; keeping the question (append
mode) recovers most of it; in append mode no trained run beats the untrained 3B (68.5). The pipeline's settings were
tuned on StackExchange: **`docs/evqa_tuning.md` is the handover** (data access, every StackExchange-tuned setting
with what to try on E-VQA, order of experiments, the 68.5 bar). The analysis is `docs/evqa_analysis.md`; the runs are
in `docs/grpo_runs.md` ("Runs 11, 20 and 21"). Merged with `main` (runs 16–19) on Nov 7, 2026.

## Machines

- **GPU desktop (RTX 5090, 32 GB, Blackwell):** `data/`, `artifacts/`, `runs/`, `results/` rewrites and `logs/`
  live here and every GPU script runs here. Working versions are in the README (vllm 0.30, torch 2.13+cu130);
  `scripts/launch.sh` exports `VLLM_USE_FLASHINFER_SAMPLER=0`. Check `nvidia-smi` before starting anything.
- **Sol (ASU cluster, A100 80 GB):** full-weight 3B runs (`configs/grpo_sol.yaml`) and their MRMR scoring. One
  shared data copy and one shared venv in Hector's scratch (`configs/sol.env`); every job sources
  `scripts/grpo/sol_env.sh`, which links them into the submitting clone. Never `uv sync` there; in a login shell
  run `. scripts/grpo/sol_env.sh` before any `uv run`. New kinds of jobs are smoked first (`--smoke`).
- **Mac:** code and docs only. vLLM does not install; the repo `.venv` here is bare. Tests run from a scratch
  venv (below).

## Commands

```bash
uv sync                         # index + eval deps (desktop)
uv sync --extra train           # + trl / peft / deepspeed / datasets / matplotlib for GRPO
uv run pytest                   # required green before every commit
uv run pytest tests/test_grpo.py -k reward          # one file / one test
```

Mac (no GPU deps): `uv venv <dir> -p 3.12 && uv pip install -p <dir>/bin/python pytest pyyaml numpy pillow
pytrec-eval-terrier bm25s PyStemmer faiss-cpu tqdm "fsspec[http]" pyarrow`, then `<dir>/bin/python -m pytest -q`
from the repo root. Verified Nov 4, 2026: 66 pass, 5 skip (the skips need torch/trl/matplotlib).

```bash
# Every long job on the desktop goes through launch.sh (own systemd scope, RAM cap, logs/<name>.log)
scripts/launch.sh <name> [--mem 48G] <command...>
systemctl --user list-units 'mmrqr-*'        # what runs;  systemctl --user stop mmrqr-<name>  kills one

# GRPO on the desktop (configs/grpo.yaml -> runs/grpo/<run>/)
uv run python scripts/grpo/02_train.py --smoke                              # 3 tiny steps, ~5 min
scripts/launch.sh watch_<run> scripts/grpo/watch_run.sh <run> [train args]  # real run with auto-resume
uv run python scripts/grpo/02_train.py --run-name <run> --set key=value ... # variant; --resume continues
scripts/grpo/03_eval_policy.sh <run>              # MRMR rewrites + 8B scoring in replace and append mode, 4B replace
uv run python scripts/grpo/04_report_run.py <run> --examples 4   # results/grpo/<run>/report.md + curves.png
uv run python scripts/eval/write_status.py        # re-renders README, docs/results.md and STATUS.md tables

# Sol (from your clone on a login node)
scripts/grpo/sol_check.sh                         # pre-flight
sbatch scripts/grpo/sol_train.sbatch --run-name <run> --set key=value   # trains, resubmits itself, then submits sol_eval
sbatch scripts/grpo/sol_eval.sbatch <run>         # only if the automatic eval did not happen
scripts/grpo/sol_status.sh; squeue --me
```

Index building, prompted baselines and the training-set build are one-off and documented in the README with
their smoke flags (`--limit N`, `--subset`, `--site ... --limit 300`); `knowledge` needs `--approve-large`.

## Architecture

- **Package layering** (`tests/test_layering.py` enforces it): `mmrqr/common` (config, MRMR data, text
  assembly, embedding, evaluation, shared argparse) imports nothing from the other layers; `index`, `train`
  and `rewrite` import only `common`; `train` and `rewrite` never import each other. Scripts may import
  anything. Shared code goes to `common`.
- **Config is the single source of truth.** `configs/index.yaml` holds the models, prompts, paths, subsets and
  expected corpus sizes for the pipeline and the prompted rewriters; `configs/grpo.yaml` one desktop training
  run (sections `policy`, `prompt`, `data`, `reward`, `grpo`); `configs/grpo_sol.yaml` the full fine-tune. No
  model names, prompts or paths in scripts. `mmrqr/common/config.py` resolves `paths:` relative to the repo
  root, and `ArtifactLayout` derives where captions, embeddings and indexes live from the captioner and
  embedder slugs, so switching an embedder is a `--embedder` flag. Pipeline scripts share
  `common_parser` flags: `--config`, `--subset`, `--limit`, `--data-dir`, `--artifacts-dir`.
- **One record layout everywhere.** MRMR docs and queries and the StackExchange training records both store
  `text` with `<image N>` placeholders plus an `images[...]` list; `text_assembly.py` turns a caption into
  `[Image N: <caption>]`. So the captioner, the caption cache and the reward's "original query" work unchanged
  on both.
- **The trained policy is just another rewriter.** `scripts/rewrite/01_prompted_vlm.py --model <path>` writes
  rewrites per subset; `eval_stage2.py --rewrites <dir> --rewrite-mode replace` scores them against the same
  index as the no-rewrite row. `03_eval_policy.sh` chains these with `runs/grpo/<run>/merged` and, since Nov 7,
  2026, scores both modes under the 8B: replace (the paper's setting, the README headline) and append (original
  query + rewrite, `mmrqr/rewrite/rewrites.py`), because the E-VQA runs showed replace mode exaggerates the damage
  of answer-style rewrites (`docs/evqa_analysis.md` section 9). The bar on knowledge is the untrained 3B in append
  mode, 68.5; `docs/results.md` shows every `(append)` row measured, `docs/append_mode.md` the pre-Nov 7 history.
- **GRPO** (`mmrqr/train/grpo/`): `data.py` builds examples (question text + images, captions for the reward's
  base query); `reward.py` is the cosine gain of the rewrite over the captioned query toward the accepted
  answer under a frozen embedder (`reward.score`: `rewrite` | `append` | `retrieval`), plus the optional
  length penalty; `run.py` wires TRL's GRPOTrainer with vLLM colocated, patches the vLLM engine's `max_pixels`,
  merges the adapter at the end; `report.py` renders curves and before/after rewrites from the run's own logs.
  `--smoke` appends `_smoke` to the run name; `--set` on a resumed run is refused except `grpo.max_steps`;
  `targets.npz` (the embedded reward targets, ~40 min) is reusable across runs with the same data and
  embedder, copy it from the previous run or set `reward.targets_cache`.
- **VGPO** (`mmrqr/train/vgpo/`, Haamid's branch, merged Nov 4, 2026; `docs/vgpo.md`): visual-focus advantage
  reweighting on top of the GRPO trainer. `advantages.py` is the shaping core, `trl_trainer.py` wraps TRL's
  trainer class, `trl_run.py` reuses the GRPO data, reward and merge helpers. Its own entry points and configs
  (`scripts/vgpo_trl/`, `configs/vgpo_trl*.yaml`) mirror the GRPO ones; results sit under
  `results/vgpo/trl/<run>/` and `write_status.py` renders them like GRPO runs (`HEADLINE_VGPO_RUNS`). Runs 18
  and 19 landed 5 to 7 points under run 7 on knowledge: the shaping is not the next lever. The VERL path was
  removed Nov 3, 2026. `AGENTS.md` (for Codex) only points here.
- **Results and git.** `results/` keeps every `metrics.json`, each GRPO run's `report.md`, `curves.png` and
  `examples.jsonl`, and `reward_check/*.json` in git; rewrites and `run.trec` stay local (`.gitignore`).
  `write_status.py` rebuilds the README and `docs/results.md` tables from whatever `metrics.json` the checkout
  has, between the `<!-- results:start -->` / `<!-- rewrite-headline:start -->` markers; the README headline
  table shows only the runs in its `HEADLINE_GRPO_RUNS` list, `docs/results.md` shows all. Never edit those
  tables by hand.

## Rules

- Launch every long desktop job with `scripts/launch.sh`, never bare `nohup ... &` (Oct 11, 2026: an OOM in a
  terminal scope killed the trainer, the build and the Claude session together).
- Every long step is resumable and logs to `logs/`; results go under `results/` as `metrics.json` + `run.trec`.
- Compare against the right baseline: desktop LoRA runs against run 3 `3b_len`, Sol full-weight runs against
  run 6 `3b_full`. Noise floor is 1 point on knowledge, theorem and negation, 4 on design and traffic; a move
  inside it is "no change". The dev reward does not pick a winner; MRMR nDCG@10 under the 8B retriever does.
- A new GRPO run: claim a Queue row in `docs/grpo_runs.md` (committed before submitting), then after scoring a
  run section there, the Queue row set to `done`, a README "Runs so far" row, `write_status.py`, all in one
  commit. Code changes to `mmrqr/`, `scripts/` or `configs/` go on a branch and PR; results-only commits go
  straight to `main`.
- Commits: `<area>: <what changed>` (areas: index, rewrite, eval, train, proposal, ablation); no attribution
  lines. `uv run pytest` green first.
- Branch `prompt-ablation` is data collection only; never merge it.
- The proposal LaTeX under `proposal/latex/` mirrors Overleaf, where teammates edit. Check both are unchanged
  since the last sync before touching either. Course policy bans generative AI for proposal prose: facts and
  numbers only.
- Sol etiquette: one training job per person, login nodes only for git, `write_status.py` and editing; whoever
  hits a Sol-specific failure first fixes it in the repo with a test and notes it in `docs/sol.md`.
