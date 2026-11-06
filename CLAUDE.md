# MM-RQR (CSE 576, Team 2) — notes for Claude

Read `README.md` first: the pipeline, the commands and the headline tables. `docs/` holds the rest: `results.md`
(every table in full, generated), `grpo_runs.md` (one section per training run), `sol.md`, `training_set.md`.
`STATUS.md` lists what has run (kept current by `scripts/eval/write_status.py`, which also fills the tables in the
README and `docs/results.md`). The proposal and its facts are under `proposal/`; dated reports under `reports/`.

## Two machines

- **GPU desktop (RTX 5090, 32 GB, Blackwell):** where `data/`, `artifacts/`, `results/` and `logs/` live and every
  script runs. Versions that work are in the README (vllm 0.30, torch 2.13+cu130); keep
  `VLLM_USE_FLASHINFER_SAMPLER=0`. Nothing else should hold the GPU during a run (check `nvidia-smi` first).
- **Mac:** code only. No `data/`, no `.venv`; vLLM does not install there. Pure-Python tests ran from a scratch venv.

## E-VQA training set (branch `training-data`, Nov 2026): read this first if you work on it

Sai built a second training set, E-VQA (`scripts/train/03_build_evqa.py`, data on Sol at
`/scratch/vmanda12/CSE576-project/data/evqa`, readable by the team), and ran run 6's recipe on it (runs 20, 21) against
run 6's second seed (run 11). Training on it lowered MRMR knowledge in replace mode; keeping the question (append
mode) recovers most of it; in append mode no trained run beats the untrained 3B (68.5). The pipeline's settings were
tuned on StackExchange: **`docs/evqa_tuning.md` is the handover** (data access, every StackExchange-tuned setting
with what to try on E-VQA, order of experiments, the 68.5 bar). The analysis is `docs/evqa_analysis.md`; the runs are
in `docs/grpo_runs.md` ("Runs 11, 20 and 21"). This branch is not merged with `main` (runs 16–17) or `vgpo-review`
(runs 18–19); ask Sai before merging.

## Where we are (Oct 10, 2026) and what to do next, in order

1. **Build the training set** (code is done, tested, never run in full):
   `scripts/launch.sh build_stackexchange uv run python scripts/train/01_build_stackexchange.py`
   Smoke it first with `--site 3dprinting.stackexchange.com --limit 300`. Expect ~45k pairs and ~70k images
   under `data/stackexchange/`; per-site files resume, so a crash just needs a rerun. When done, add the per-site
   table and totals to the README's "Training set" section and run `write_status.py`.
2. **Caption the training-set images:** `scripts/grpo/01_caption_train_images.py` (same cache as the index).
3. **GRPO smoke run, then the real run:** `scripts/grpo/02_train.py --smoke`, then without `--smoke`
   (`configs/grpo.yaml`, outputs in `runs/grpo/<run_name>/`). The code has never run on a GPU: expect to fix
   small things (TRL 1.14 VLM + vLLM colocate on one card, LoRA target regex, memory). README "GRPO training"
   says what to watch in the log and what to change on OOM. Keep the fixes in the repo and tested.
4. **Evaluate** with `scripts/grpo/03_eval_policy.sh <run_name>` (8B main row, 4B secondary, rewrite replacing the query; append mode is not reported)
   and put the numbers next to the untrained 3B rows in the README. Noise floor: 1 point on big subsets, 4 on
   design/traffic.
5. Then the variants in the README "Next" (append-scored reward, dropped-term penalty, length cap), then the 7B.
6. **Sol:** the plan from Oct 23, 2026 is Sol only. `docs/sol.md` is the first session step by step (VPN on the
   laptop, `sol_fetch.sh` downloads weights and MRMR on Sol, `sol_pack.sh` streams the training set desktop -> laptop
   -> Sol, `sol_train.sbatch`, `sol_index.sbatch`, `sol_eval.sbatch`) plus the cluster facts and the memory budget
   of `configs/grpo_sol.yaml` (full fine-tune, fp32 master weights). Nothing has run there yet. Five people train
   there: `docs/team.md` is the workflow, the Queue table in `docs/grpo_runs.md` is where a run is claimed before it
   is submitted, and every `metrics.json` under `results/` is committed so the tables rebuild anywhere.

## Rules that stay

- **Launch every long job with `scripts/launch.sh <name> <command>`**, never bare `nohup ... &`. It puts the job
  in its own systemd scope with a RAM cap (default 48 GB), so a job that runs out of memory dies alone instead
  of taking the terminal, the Claude session and the other jobs with it (Oct 11 2026: the trainer, the build and the session died together).
  `systemctl --user list-units 'mmrqr-*'` shows what runs; `systemctl --user stop mmrqr-<name>` kills one.
- `configs/index.yaml` is the single source of truth; no hardcoded models, prompts or paths in scripts.
- Layering (`tests/test_layering.py`): `index`, `train`, `rewrite` import `common` only (scripts may import anything); `train` and `rewrite`
  never import each other. Shared code goes to `common`.
- Every long step is resumable and logs to `logs/`; results go under `results/` with `metrics.json` + `run.trec`.
- Branch `prompt-ablation` is data collection only; never merge it.
- The proposal's LaTeX mirrors Overleaf; teammates edit Overleaf. Check both are unchanged before touching either.
- Commits: `<area>: <what changed>` (areas: index, rewrite, eval, train, proposal, ablation), no attribution lines.
- Run `uv run pytest` before committing. Keep the README and `docs/results.md` tables in sync with `results/`
  (`write_status.py` does it); a new GRPO run gets a section in `docs/grpo_runs.md` and a row in the README's
  "Runs so far" table.
