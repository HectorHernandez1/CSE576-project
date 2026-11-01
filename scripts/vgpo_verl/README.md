# VERL VGPO on Sol

The framework adapter in `mmrqr/train/vgpo/verl_backend.py` and the hook in
`actor_hook.py` are the integration points for stock VERL. Stock workers do not
return the hidden states VGPO needs, so that adapter alone is not a runnable
trainer.

The end-to-end Sol route uses the paper authors' modified VERL/EasyR1 checkout.
Its actor already calculates visual focus and applies VGPO. This directory adds
the MM-RQR parquet conversion, embedding-gain reward bridge, and Sol launchers.

From the repo root on Sol:

```bash
sbatch scripts/vgpo_verl/sol_setup.sbatch
# Wait for setup to finish successfully.
sbatch scripts/vgpo_verl/sol_train.sbatch --smoke
# Inspect logs/sol_vgpo_verl_*.log; run full only after the smoke succeeds.
sbatch scripts/vgpo_verl/sol_train.sbatch
```

Setup clones the paper implementation under `/scratch/$USER/src/VGPO`, records
the resolved commit there, and installs a Python 3.10 environment under
`/scratch/$USER/.venv-vgpo-verl`. It leaves the shared TRL environment alone.
The setup job loads Sol's CUDA 13.0.1 toolkit (matching the CUDA 13.0 PyTorch
wheel), verifies `nvcc`/`CUDA_HOME`, installs PyTorch before building
`flash-attn`, and disables build isolation for that package because its build
script imports PyTorch without declaring it as a build dependency. If setup fails, inspect
`logs/sol_vgpo_verl_setup_<jobid>.log` before retrying. A retry reuses the
existing Python 3.10 environment if it is valid, so a failed dependency install
can resume without deleting the environment.
The trainer wrapper prepares `data/vgpo_verl/<run>/` and
`runs/vgpo/verl/<run>/reward_targets.npz`, then saves VERL checkpoints under
`runs/vgpo/verl/<run>/checkpoints/`.

Use `--set key=value` for method ablations, for example:

```bash
sbatch scripts/vgpo_verl/sol_train.sbatch --run-name vgpo_verl_no_intra --set algorithm.use_intra_trajectory_reweighting=false
```

This route has not yet been smoke-tested on Sol. Verify its actor-side visual-focus
metrics and an optimizer step in the smoke log before starting a full run.
