# MM-RQR (CSE 576, Team 2) — notes for Claude

Read `README.md` first: it holds the pipeline, every result so far, and the commands. `STATUS.md` lists what has
run (kept current by `scripts/eval/write_status.py`). The proposal and its facts are under `proposal/`.

## Two machines

- **GPU desktop (RTX 5090, 32 GB, Blackwell):** where `data/`, `artifacts/`, `results/` and `logs/` live and every
  script runs. Versions that work are in the README (vllm 0.30, torch 2.13+cu130); keep
  `VLLM_USE_FLASHINFER_SAMPLER=0`. Nothing else should hold the GPU during a run (check `nvidia-smi` first).
- **Mac:** code only. No `data/`, no `.venv`; vLLM does not install there. Pure-Python tests ran from a scratch venv.

## Where we are (Oct 10, 2026) and what to do next, in order

1. **Build the training set** (code is done, tested, never run in full):
   `nohup uv run python scripts/train/01_build_stackexchange.py > logs/build_stackexchange.log 2>&1 &`
   Smoke it first with `--site 3dprinting.stackexchange.com --limit 300`. Expect ~45k pairs and ~70k images
   under `data/stackexchange/`; per-site files resume, so a crash just needs a rerun. When done, add the per-site
   table and totals to the README's "Training set" section and run `write_status.py`.
2. **Caption the training-set images** with the existing captioner (`mmrqr/index/captioning.py`, same cache
   keyed by sha1) so the no-rewrite query (text + captions) exists for the reward. Needs a small script or a
   `--data` flag on `scripts/index/02_caption_images.py`.
3. **GRPO loop** (`mmrqr/train/`), see the design sketch in the README's "Next" section once written. Reward is
   the proposal's: cos(rewrite, accepted answer) - cos(original query + captions, accepted answer) under frozen
   Qwen3-Embedding-0.6B (`mmrqr/common/embedding.py`). Policy: Qwen2.5-VL-3B-Instruct with LoRA, vLLM colocated,
   16 rollouts, lr 1e-6, KL 0.008, 500 completion tokens, prompt = `rewrite.prompt_template` with the knowledge
   task line. Smoke on a few hundred examples before any long run.
4. **Evaluate** a trained policy exactly like the prompted baseline: rewrite MRMR queries with it
   (`scripts/rewrite/01_prompted_vlm.py --model <merged checkpoint>`), then `eval_stage2.py --rewrites ...`
   with the 8B index as the main row and 4B secondary, replace mode, both seeds where it matters (noise floor:
   1 point on big subsets, 4 on design/traffic).

## Rules that stay

- `configs/index.yaml` is the single source of truth; no hardcoded models, prompts or paths in scripts.
- Layering (`tests/test_layering.py`): `index`, `train`, `rewrite` import `common` only; `train` and `rewrite`
  never import each other. Shared code goes to `common`.
- Every long step is resumable and logs to `logs/`; results go under `results/` with `metrics.json` + `run.trec`.
- Branch `prompt-ablation` is data collection only; never merge it.
- The proposal's LaTeX mirrors Overleaf; teammates edit Overleaf. Check both are unchanged before touching either.
- Commits: `<area>: <what changed>` (areas: index, rewrite, eval, train, proposal, ablation), no attribution lines.
- Run `uv run pytest` before committing. Keep README results tables in sync with `results/`.
