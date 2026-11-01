# VGPO adaptation for MM-RQR

VGPO (Visually-Guided Policy Optimization) targets visual grounding during multimodal reasoning. It measures the
cosine similarity between generated-token hidden states and a pooled visual-token prototype, compensates visual
focus later in a trajectory, then reweights the policy advantages at both token and trajectory level. The method
is built on a group-relative clipped policy objective. In MM-RQR, VGPO therefore replaces the current *plain GRPO
advantage treatment*, while retaining group-relative policy optimization and the existing reward/evaluation
pipeline.

Paper: [arXiv:2604.09349](https://arxiv.org/abs/2604.09349). Reference implementation: [wzb-bupt/VGPO](https://github.com/wzb-bupt/VGPO), built on VERL/EasyR1 rather than this repository's TRL trainer.

## Fit to our task

The present reward remains the scalar outcome signal:

`cos(rewrite, accepted answer) - cos(captioned original query, accepted answer)`

The existing optional length penalty and `rewrite`/`append` score mode remain unchanged for a controlled comparison.
VGPO's visual-focus terms are an additional advantage modulation; they do not replace or add a learned reward model.

There are two adaptation limits to record in every result:

1. VGPO was evaluated on visual reasoning with verifiable answer rewards. Our StackExchange reward is a continuous
   embedding gain, and the rewrite is meant to be a short retrieval query. The mechanism is mathematically compatible
   with scalar group rewards, but its benefit for query rewriting is an empirical question.
2. Questions without images have no visual-token prototype. For those examples, use the unmodified GRPO advantage
   (visual multipliers equal one). Keep the same image-bearing examples and image cap across the baseline and VGPO
   runs, and report the image-bearing fraction of the training set.

## Paper mechanism to port

For each sampled completion, get the policy hidden states for image tokens and completion tokens from the same
forward pass used to compute policy log probabilities. Mean-pool the image-token hidden states into a visual
prototype `mu_v`; calculate each completion token's focus score as
`rho[i,t] = (1 + cosine(h[i,t], mu_v)) / 2`.

Apply visual attention compensation from the paper: `w[i,t] = rho[i,t] * (1 + G[i,t] * beta * t/T[i])`, where
the gate selects high-focus tokens in the final `gamma` fraction of the completion. Min-max normalize `w` within
each trajectory and subtract its trajectory mean to get the intra-trajectory factor `psi[i,t]`. Sum `w` over each
trajectory, min-max normalize across the sampled group and subtract the group mean to get `phi[i]`. Multiply the
existing group-normalized outcome advantage by `(1 + psi[i,t]) * (1 + phi[i])` before the clipped token-level
policy loss. Preserve the existing completion mask, padding mask, and truncation behavior.

The reference implementation exposes these starting values: `beta=0.3`, late-tail start `gamma=0.5`, and focus
threshold fraction `kappa=0.2`; it enables both intra- and inter-trajectory reweighting and gated compensation.
The paper implementation also uses asymmetric clipping and no KL penalty. For our first comparison, keep the
repository's clipping/KL settings unchanged so the only intended difference is visual advantage reweighting; a
faithful paper-recipe run can be a later ablation.

## Backends

The framework-neutral math is in [`mmrqr/train/vgpo/advantages.py`](../mmrqr/train/vgpo/advantages.py).
The TRL adapter is [`mmrqr/train/vgpo/trl_trainer.py`](../mmrqr/train/vgpo/trl_trainer.py), with its run wiring in
[`mmrqr/train/vgpo/trl_run.py`](../mmrqr/train/vgpo/trl_run.py). It reuses the project's reward and dataset
functions from the command-line script, preserving the layering rule. Start from `configs/vgpo_trl.yaml` and run:

```bash
scripts/launch.sh vgpo_trl_smoke uv run python scripts/vgpo_trl/02_train.py --smoke
scripts/launch.sh vgpo_trl_full uv run python scripts/vgpo_trl/02_train.py
bash scripts/vgpo_trl/03_eval_policy.sh vgpo_trl_full
```

The framework adapter is [`mmrqr/train/vgpo/verl_backend.py`](../mmrqr/train/vgpo/verl_backend.py), with
settings in `configs/vgpo_verl_adapter.yaml`. It shapes VERL's outcome advantages after the GRPO advantage pass
via `VGPOAdvantageMixin`. For stock VERL, the hook in [`scripts/vgpo_verl/actor_hook.py`](../scripts/vgpo_verl/actor_hook.py)
must run during the actor log-probability forward and carry `vgpo_focus` back in the `DataProto`; stock workers do
not provide those hidden-state features.

The Sol launcher uses the paper authors' modified VERL/EasyR1 implementation, whose actor already computes visual
focus and applies VGPO during its update. The MM-RQR parquet converter and embedding-reward bridge are
[`scripts/vgpo_verl/prepare_data.py`](../scripts/vgpo_verl/prepare_data.py) and
[`scripts/vgpo_verl/mmrqr_reward.py`](../scripts/vgpo_verl/mmrqr_reward.py). The fork is installed in a separate
per-user Sol environment; the shared TRL environment is not modified. This keeps the paper's actor hook together
with its trainer and connects it to MM-RQR's data and reward.

## Ablation matrix

The default `vgpo_trl.yaml` matches the 300-step `3b_len` recipe (including learning rate, KL weight, reward,
length shaping, sampling, and seed). Keep all non-method settings fixed against that GRPO control: examples, 3B
base model, LoRA, reward embedder/score, length shaping, batch sizes, optimizer, prompt, decoding, and checkpoint evaluation. Use new
run names for every row. `--set` accepts config keys and does not edit the baseline config.

| Run | Backend | Changes from full VGPO | Purpose |
|---|---|---|---|
| `vgpo_trl_full` | TRL | intra + inter + compensation + late gate | Main VGPO comparison |
| `vgpo_trl_intra_only` | TRL | `vgpo.use_inter=false`, compensation on | Intra-only method |
| `vgpo_trl_inter_only` | TRL | `vgpo.use_intra=false`, compensation on | Inter-only method |
| `vgpo_trl_no_comp` | TRL | `vgpo.use_compensation=false` | Progressive compensation contribution |
| `vgpo_trl_no_gate` | TRL | `vgpo.use_gate=false` | Gate contribution, compensation stays on |
| `vgpo_trl_focus_only` | TRL | compensation off; both reweighting levels on | Dual-grained reweighting without VAC |
| `vgpo_trl_beta015` / `beta060` | TRL | compensation strength `0.15` / `0.6` | Compensation sensitivity |
| `vgpo_trl_kappa010` / `kappa040` | TRL | top fraction `0.10` / `0.40` | Visual gate sensitivity |
| `vgpo_trl_late025` / `late075` | TRL | late-tail start `0.25` / `0.75` | Gate timing sensitivity |
| `vgpo_trl_seed1` / `seed2` | TRL | seed only | Variance across seeds |
| `vgpo_trl_append` | TRL | reward score `append` | VGPO × reward-mode interaction |
| `vgpo_trl_no_length` | TRL | length penalty `0` | VGPO × length-shaping interaction |
| matching `vgpo_verl_*` rows | VERL | same toggles/values | Backend replication after integration |

Example ablation commands:

```bash
scripts/launch.sh vgpo_intra_only uv run python scripts/vgpo_trl/02_train.py --run-name vgpo_trl_intra_only --set vgpo.use_inter=false
scripts/launch.sh vgpo_inter_only uv run python scripts/vgpo_trl/02_train.py --run-name vgpo_trl_inter_only --set vgpo.use_intra=false
scripts/launch.sh vgpo_no_comp uv run python scripts/vgpo_trl/02_train.py --run-name vgpo_trl_no_comp --set vgpo.use_compensation=false
scripts/launch.sh vgpo_no_gate uv run python scripts/vgpo_trl/02_train.py --run-name vgpo_trl_no_gate --set vgpo.use_gate=false
scripts/launch.sh vgpo_beta015 uv run python scripts/vgpo_trl/02_train.py --run-name vgpo_trl_beta015 --set vgpo.compensation_strength=0.15
scripts/launch.sh vgpo_beta060 uv run python scripts/vgpo_trl/02_train.py --run-name vgpo_trl_beta060 --set vgpo.compensation_strength=0.6
scripts/launch.sh vgpo_late025 uv run python scripts/vgpo_trl/02_train.py --run-name vgpo_trl_late025 --set vgpo.late_start=0.25
scripts/launch.sh vgpo_late075 uv run python scripts/vgpo_trl/02_train.py --run-name vgpo_trl_late075 --set vgpo.late_start=0.75
scripts/launch.sh vgpo_append uv run python scripts/vgpo_trl/02_train.py --run-name vgpo_trl_append --set reward.score=append
scripts/launch.sh vgpo_no_length uv run python scripts/vgpo_trl/02_train.py --run-name vgpo_trl_no_length --set reward.length_penalty=0
```

Report reward, KL, completion length, zero-reward-variance fraction, visual-focus mean, intra/inter multiplier
strength, MRMR nDCG@10 and Recall@100 for all five subsets. Score every 100th checkpoint on MRMR, since dev reward
alone has selected worse retrieval checkpoints in prior runs. Keep the no-image rollout fraction visible; those
rows use neutral VGPO multipliers.

## First Sol result and current limits

The TRL route has now completed its first full training run on Sol: `vgpo_trl_sol_full`, Slurm job 123063, using
the 300-step full-fine-tune Sol config. Its matched GRPO control is run 7, `3b_full_len`; both use the same 3B
policy, data/reward recipe, length shaping, KL coefficient, optimizer, and training budget. The intended method
change is the VGPO visual-focus modulation of token and trajectory advantages. The run produced completion parquet
shards, which document rollouts but are not retrieval metrics.

| method | run | 8B knowledge nDCG@10 | 8B design nDCG@10 | 4B / BM25 |
|---|---|---:|---:|---|
| GRPO | `3b_full_len` | 65.2 | 44.6 | see [`results.md`](results.md) |
| VGPO (TRL) | `vgpo_trl_sol_full` | 58.4 | 25.0 | see [`results.md`](results.md) |

The initial evaluation attempts (jobs 203510, 204644, and 205763) failed before GPU allocation. After the wrapper
was corrected on Sol, evaluation job 206168 completed successfully in 22 minutes. Its 15 metrics files (five
subsets, each scored by Qwen3-Embedding-4B, Qwen3-Embedding-8B, and BM25) are synced under
`results/vgpo/trl/vgpo_trl_sol_full/`. On the primary 8B comparison, VGPO is lower than matched GRPO on four
subsets and higher on traffic; the 19.6-point design gap is larger than the observed 4-point noise floor. This is
evidence against this single VGPO configuration, not a broad conclusion about the method. The rollout diagnostics
(no-image fraction, mean focus, intra/inter multiplier strengths) still need separate reporting.

For Sol, `configs/vgpo_trl_sol.yaml` matches the existing full-fine-tune Sol recipe, and
`scripts/vgpo_trl/sol_train.sbatch` / `sol_eval.sbatch` keep checkpoints, models and results under their VGPO paths.
The first Sol smoke and full run have completed. A clean full run submits the VGPO evaluation wrapper automatically.
Before a manual resubmission, update the Sol clone with the current `sol_eval.sbatch`: Slurm requires all `#SBATCH`
directives before the first executable line. Then submit `sbatch scripts/vgpo_trl/sol_eval.sbatch vgpo_trl_sol_full`
and check the `logs/sol_vgpo_eval_*` log.

The VERL Sol route has a separate one-time setup job and trainer wrapper:

```bash
sbatch scripts/vgpo_verl/sol_setup.sbatch
sbatch scripts/vgpo_verl/sol_train.sbatch --smoke
# Inspect the smoke log; only then start the full run.
sbatch scripts/vgpo_verl/sol_train.sbatch
```

The wrapper prepares MM-RQR parquet data and reward-target embeddings with the shared project environment, then
invokes the paper fork in the separate environment. Checkpoints and reward targets stay under
`runs/vgpo/verl/<run>/`. The launcher has not yet been smoke-tested; count it as an end-to-end VERL run only after
the smoke log shows actor-side visual-focus metrics and a completed optimizer step. Setup records the resolved
upstream fork commit in its per-user checkout.

The wrapper accepts config overrides for ablations, for example:

```bash
sbatch scripts/vgpo_verl/sol_train.sbatch --run-name vgpo_verl_no_intra --set algorithm.use_intra_trajectory_reweighting=false
sbatch scripts/vgpo_verl/sol_train.sbatch --run-name vgpo_verl_no_comp --set algorithm.use_visual_compensation=false algorithm.use_gated_visual_compensation=false
```
