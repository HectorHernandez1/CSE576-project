---
title: "MM-RQR, box 2 status and the plan for Sol"
subtitle: "CSE 576, Team 2. Brief for the mentor, October 15, 2026"
geometry: margin=2.2cm
fontsize: 10pt
colorlinks: true
---

# Where we are

The whole pipeline runs end to end on the RTX 5090. The training set is built, the GRPO loop trains a
Qwen2.5-VL-3B rewriter against the embedding reward, and the trained policy is scored on MRMR with the same
retrievers as the baselines. Four training runs have finished. The desktop can only fit a rank-16 LoRA next to
the vLLM sampler on 32 GB, so the next step is GRPO on all the weights of the 3B on one 80 GB Sol card, RQR's own setup, and then the 7B
on a 4-GPU node.
The full report with curves and every table is `reports/2026-10-15-progress.pdf`.

**Training set.** 70,548 train and 3,726 dev questions with 103,472 images from 171 StackExchange sites, the dump
TongSearch-QR and RQR trained on, kept to posts with 1 to 4 images and an accepted answer. MM-BRIGHT's query
posts are excluded, and MRMR's queries come from MMMU-Pro, so there is no leakage into either benchmark.

**Reward.** Cosine of the rewrite to the accepted answer minus cosine of the captioned question to the answer,
both under a frozen Qwen3-Embedding-0.6B. Positive only when the rewrite beats the no-rewrite query. GRPO with
16 rollouts per question, 2 questions per step, 500 completion tokens, the BRIGHT three-step prompt.

# What four runs taught us

| run | change | dev reward | knowledge | design |
|--------------|----------------------------------------|-----------:|----------:|-------:|
| untrained 3B | the prompted baseline | | 64.4 | 15.2 |
| 1 | RQR's learning rate 1e-6, LoRA | -0.062 | 63.4 | 19.7 |
| 2 | learning rate 2e-5 | -0.045 | 66.6 | 28.6 |
| 3 | plus a length penalty, 300 steps | -0.022 | **67.1** | **57.3** |
| 4 | run 3 for 600 steps, KL weight 0.02 | **-0.010** | 63.7 | 37.3 |
| no rewrite | original query plus captions | | 63.4 | 71.3 |

Dev reward is the embedding gain at the last evaluation. Knowledge and design are MRMR nDCG@10 times 100 under the
8B retriever with the rewrite replacing the query, the paper's setting. Noise floor is about 1 point on knowledge
and 4 on design.

1. **The learning rate has to match the adapter.** RQR's 1e-6 is a rate for updating all the weights and moved the LoRA
   nowhere in 300 steps. At 2e-5 the policy learns and beats the untrained 3B on knowledge under every retriever.
2. **Length shaping fixed the design collapse.** The untrained 3B writes a 500-token drafted answer that drowns
   the query's own terms. A penalty of up to 0.05 from 128 tokens to the cap, with truncated rollouts keeping
   their gradient, taught the policy to write 100-token problem restatements. Design went from 15 to 57, and
   knowledge, traffic and negation improved too. Run 3 is the best rewriter we have.
3. **Training longer against the embedding reward hurts retrieval.** Run 4 has the best dev reward of any run and
   loses to run 3 on nearly every MRMR cell; under BM25 knowledge falls 8 points. The policy learned that a
   content-free restatement of the question embeds closest to the accepted answer, while the retrievers want the
   content terms a drafted answer carries. The dev reward can therefore not pick the checkpoint, and the reward
   needs a term that pays for retrieval rather than embedding proximity.
4. **A higher KL weight only delays that drift.** With the weight at 0.02 the collapse to the restatement came at
   step 350 instead of step 150, then the same thing happened.

# What Sol inherits

- **Updating all the weights at 1e-6 needs fp32 master weights.** A bf16 weight cannot represent an update that
  small, so a pure bf16 run silently trains nothing. `configs/grpo_sol.yaml` loads fp32 and budgets 48 GB for
  weights, gradients and Adam state, plus 16 GB for vLLM. A checkpoint is about 36 GB.
- **Keep the length shaping, keep the KL weight at 0.008.** Both are in the Sol config.
- **Score checkpoints on MRMR, not on the dev reward.** Keep every 100th checkpoint. The eval stays on the
  desktop, since MRMR's index is 34 GB; a merged policy comes back as 7 GB.
- **Every stage resumes.** The job script resumes from the run's last checkpoint on its own, so a requeue or a
  second submit continues the run. The reward-target cache, 40 minutes to rebuild, ships with the data.
- **Prompt length drives memory.** Four images plus CJK text reached 9.7k tokens; the vLLM context is 12,288.

# What we need for Sol, and what is still unknown

Nothing in this section has been tested on Sol. The left column is what the job script assumes today, the right
column is what we need confirmed or supplied before the first submit.

| need | what we assume now | unknown, needed from Sol or the mentor |
|------------------|--------------------------------------------|--------------------------------------------|
| Account and queue | partition `general`, QOS `public`, no `--account` line | the team's allocation name, and the partition, QOS and account lines it can use |
| GPU | 3B, one A100 or H100 with 80 GB; 7B, a 4-GPU node of 80 GB cards (112 GB of fp32 training state, sharded with DeepSpeed ZeRO, plus vLLM) | which 80 GB cards the allocation can reach and the queue wait for a 4-GPU node; a 40 GB A100 does not fit the 3B (48 GB of training state plus 16 GB for vLLM); the ZeRO and multi-GPU vLLM setup for the 7B is not written yet |
| Scratch | about 200 GB for the 3B (19 GB of inputs, three checkpoints of about 36 GB each); about 500 GB with the 7B (checkpoints of about 85 GB, 16 GB of weights in) | the scratch quota and whether it is purged on a schedule |
| GPU hours | 3B, a 300-step run at a 12-hour limit on one card; 7B, 10 to 15 h on four cards; about 250 GPU hours for the 3B first job and variants plus two or three 7B runs | the real time per step on an A100 with all weights updated, which no run has measured yet; the 5090 LoRA run took 3.5 h for 300 steps and updating all weights is slower per step |
| Software | `uv` on a login node with outbound internet, Python 3.12 from `uv.lock` | whether login nodes allow `uv sync` and `rsync` of 19 GB, and whether a `cuda` module has to be loaded |
| Driver | the torch wheel in `uv.lock` is built for CUDA 13.0 | the driver version on the GPU nodes; below 13.0 we move torch to the cu128 wheel, a one-line change in the README |
| Transfer back | 7 GB of merged weights per scored checkpoint, by rsync to the desktop | whether outbound rsync from a login node is allowed at that size; MRMR evaluation cannot move to Sol, since its index is 34 GB and the knowledge images 31 GB |

# Getting started on Sol

Nothing is downloaded on Sol, since compute nodes have no outbound internet. The desktop packs everything.

```bash
# on the desktop, once, about 19 GB
scripts/grpo/sol_pack.sh <asurite>@sol.asu.edu \
    /scratch/<asurite>/CSE576-project /scratch/<asurite>/hf
# on a Sol login node, in the cloned repo
export HF_HOME=/scratch/<asurite>/hf HF_HUB_OFFLINE=1
uv sync --extra train && uv run pytest
sbatch scripts/grpo/sol_train.sbatch            # configs/grpo_sol.yaml, run 3b_full
```

What goes over is the 103,472 training images (9.7 GB), the two jsonl files (175 MB), the caption cache (94 MB),
and the Hugging Face snapshots of Qwen2.5-VL-3B-Instruct (7.1 GB) and Qwen3-Embedding-0.6B (1.2 GB). The job
script asks for one A100 80 GB on the `general` partition, `public` QOS, 8 CPUs, 64 GB of RAM and 12 hours, and
logs to `logs/sol_<job>.log`. It has not run on Sol yet, so three things need a look on the first submit.

1. **Partition, QOS and GPU line** in `scripts/grpo/sol_train.sbatch`, against what the account can use.
2. **The torch build.** `uv.lock` pins the CUDA 13.0 wheel the 5090 needs. If `nvidia-smi` on the node reports a
   driver below CUDA 13.0, torch has to move to the cu128 index, and a `cuda` module may need loading (commented
   line in the script).
3. **The first 100 steps.** The log prints a metrics line per step. `reward` should drift up from about -0.1,
   `reward_std` should stay well above 0, `kl` well below 1, and `completions/mean_length` should come off the
   500-token cap within the first 100 steps. A flat dev reward at step 100 means the learning rate, first.

# Next, in order

1. Run 5 on the desktop, run 3's configuration with the reward scored on the rewrite appended to the original
   query, which a paraphrase cannot satisfy. Design under 8B, 57.3 against 71.3 for the original query, is the
   number to move; BM25 knowledge is the early warning that content terms are being dropped.
2. GRPO on all the weights of the 3B on Sol with the same data and evaluation, once the account and the torch
   build check out; then the 7B on a 4-GPU node with the optimizer state sharded by DeepSpeed ZeRO.
3. A retrieval reward on the StackExchange answer pool if the append-scored reward still diverges from MRMR, then
   the 7B policy.
