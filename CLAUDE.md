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
6. **Sol:** `docs/sol.md` has access, the cluster facts, the data setup (`scripts/grpo/sol_fetch.sh` downloads weights and MRMR on Sol, `sol_index.sbatch` builds the
   indexes there, `sol_pack.sh` brings the training set from the desktop),
   the full-fine-tune config (`configs/grpo_sol.yaml`, fp32 master weights, no LoRA) and the job scripts
   (`scripts/grpo/sol_train.sbatch`, `sol_eval.sbatch`). Job headers match the Oct 2026 cluster docs; nothing has run
   there yet (Oct 22, 2026). Five people train on Sol from here: `docs/team.md` is the workflow, the Queue table in
   `docs/grpo_runs.md` is where a run is claimed before it is submitted, and every `metrics.json` under `results/`
   is committed so the tables rebuild anywhere.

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
