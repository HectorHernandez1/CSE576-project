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

The separate VERL adapter is [`mmrqr/train/vgpo/verl_backend.py`](../mmrqr/train/vgpo/verl_backend.py), with
adapter settings in `configs/vgpo_verl_adapter.yaml`. It shapes VERL's existing outcome advantages after the GRPO
advantage pass via `VGPOAdvantageMixin`. The hook in [`scripts/vgpo_verl/actor_hook.py`](../scripts/vgpo_verl/actor_hook.py)
must be called from VERL's actor log-probability forward path, then return the extra fields to the driver. The
actor/rollout worker must attach `DataProto.batch["vgpo_focus"]` aligned to each response token
and may attach `DataProto.batch["vgpo_has_visual"]` to distinguish a visually conditioned rollout whose focus scores
are all zero from a text-only rollout. Vanilla VERL does not export those hidden-state
features, and its training data/reward interface differs from MM-RQR; therefore the adapter fails if the focus
tensor is missing. This file is the backend integration point, not yet a standalone launcher or a fully wired
MM-RQR VERL run. The paper's public code uses a modified VERL/EasyR1 stack, so this backend needs that actor hook
plus an MM-RQR data/reward bridge before it can train end to end.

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

## Current status and limits

The TRL route is wired but has not been run on the GPU. It computes hidden states in additional no-gradient,
single-example forwards, then applies group-level VGPO shaping before TRL splits the rollout batch into training
microbatches. The `[batch, completion_tokens]` advantages then use TRL 1.14.1's token-level clipped loss. This adds
compute; first run the smoke command on the supported GPU environment and fix any Transformers/TRL multimodal API
mismatch before a full run.

For Sol, `configs/vgpo_trl_sol.yaml` matches the existing full-fine-tune Sol recipe, and
`scripts/vgpo_trl/sol_train.sbatch` / `sol_eval.sbatch` keep checkpoints, models and results under their VGPO paths.
After the files are committed and pulled into the Sol clone, run `scripts/grpo/sol_check.sh`, verify the training
image captions exist in the shared cache, then submit the smoke with `sbatch scripts/vgpo_trl/sol_train.sbatch
--smoke`. Inspect `logs/sol_vgpo_<job>_<id>.log`; only after it succeeds submit
`sbatch scripts/vgpo_trl/sol_train.sbatch`. A clean full run submits the VGPO evaluation wrapper automatically.

The VERL DataProto adapter and shared formulas exist, but a runnable VERL route still needs the actor hidden-state
export, MM-RQR dataset conversion, reward bridge, and the class/config wiring for the selected VERL version. Don't
count a run as VERL VGPO until the actor actually supplies visual focus and the VGPO metrics appear in its logs.
