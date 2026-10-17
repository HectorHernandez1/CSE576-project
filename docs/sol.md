# Running on ASU Sol (one 80 GB card)

Sol gets the finished training set and the model weights from the desktop and trains the full model, RQR's own
setup, where the 5090 can only fit a LoRA. Nothing is downloaded on Sol (compute nodes have no outbound internet).
Untested on Sol as of Oct 12, 2026: expect to adjust the partition, QOS and module lines in the sbatch script and
maybe the torch CUDA build. The mentor brief `reports/2026-10-15-mentor-brief.pdf` lists what we need from the
cluster (allocation, card, scratch, GPU hours) and what is still assumed.

```bash
# on the desktop: ~19 GB total, once
scripts/grpo/sol_pack.sh <asurite>@sol.asu.edu /scratch/<asurite>/CSE576-project /scratch/<asurite>/hf
# on a Sol login node, in the cloned repo
export HF_HOME=/scratch/<asurite>/hf HF_HUB_OFFLINE=1
uv sync --extra train && uv run pytest
sbatch scripts/grpo/sol_train.sbatch                                   # configs/grpo_sol.yaml, run 3b_full
sbatch scripts/grpo/sol_train.sbatch --run-name 3b_full_s1 --set grpo.seed=1   # a variant; same flags as 02_train.py
```

What goes over (measured Oct 12, 2026): the 103,472 images that `train.jsonl`/`dev.jsonl` reference (9.7 GB; the
images folder on the desktop holds 13 GB because early uncapped builds left unused files), the two jsonl files
(175 MB), `artifacts/captions/` (94 MB), and the Hugging Face snapshots of Qwen2.5-VL-3B-Instruct (7.1 GB) and
Qwen3-Embedding-0.6B (1.2 GB) into `HF_HOME/hub`. MRMR evaluation stays on the desktop (its `artifacts/` are 2.6 GB
plus 31 GB of knowledge images); copy `runs/grpo/<run>/merged` back (7 GB) and run `03_eval_policy.sh`.

`configs/grpo_sol.yaml` differs from `grpo.yaml` in three places, each marked "Sol:" in the file: `policy.lora: null`
(full fine-tuning), fp32 master weights (`model_init_kwargs: {dtype: float32}`; at learning rate 1e-6 a bf16 weight
cannot represent the update, so a pure-bf16 full fine-tune silently does not train), and vLLM at 0.2 of the card.
Budget on 80 GB: 48 GB of weights, gradients and Adam states, a few GB of activations at batch 2 with gradient
checkpointing, 16 GB for vLLM. A checkpoint is ~36 GB, `save_total_limit: 3`. The sbatch script resumes from the
run's last checkpoint by itself when one exists, so a requeue or a second submit continues the run. Two things to
check on the first job: the node's driver against the torch wheel (`uv.lock` pins the cu130 build that the 5090
needs; if `nvidia-smi` on Sol reports CUDA below 13.0, pin torch to the cu128 index instead) and whether a `cuda`
module must be loaded (commented line in the sbatch script). The run report and eval scripts work unchanged on
`runs/grpo/<run>/` once it is copied back.
