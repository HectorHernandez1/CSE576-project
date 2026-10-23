# Running on ASU Sol (one 80 GB card)

Sol gets the finished training set and the model weights from the desktop and trains the full model, RQR's own
setup, where the 5090 can only fit a LoRA. Nothing is downloaded on Sol; the desktop packs everything.
Still untested on Sol as of Oct 20, 2026, but the sbatch script now matches the cluster docs (partition, QOS, GPU
name, driver): see "Getting on Sol" below for what was checked and the first-session checklist. The mentor brief
`reports/2026-10-15-mentor-brief.pdf` lists what we asked the cluster for; most of its unknowns are answered below.

```bash
# on the desktop (on the ASU VPN): ~19 GB total, once
scripts/grpo/sol_pack.sh <asurite>@sol.asu.edu /scratch/<asurite>/CSE576-project /scratch/<asurite>/hf
# on a Sol login node, in the repo cloned under /scratch/<asurite>
export UV_CACHE_DIR=/scratch/$USER/.uv-cache UV_PYTHON_INSTALL_DIR=/scratch/$USER/.uv-python
export HF_HOME=/scratch/$USER/hf HF_HUB_OFFLINE=1
uv sync --extra train && uv run pytest
sbatch scripts/grpo/sol_train.sbatch                                   # configs/grpo_sol.yaml, run 3b_full
sbatch scripts/grpo/sol_train.sbatch --run-name 3b_full_s1 --set grpo.seed=1   # a variant; same flags as 02_train.py
```

What goes over (measured Oct 12, 2026): the 103,472 images that `train.jsonl`/`dev.jsonl` reference (9.7 GB; the
images folder on the desktop holds 13 GB because early uncapped builds left unused files), the two jsonl files
(175 MB), `artifacts/captions/` (94 MB), and the Hugging Face snapshots of Qwen2.5-VL-3B-Instruct (7.1 GB) and
Qwen3-Embedding-0.6B (1.2 GB) into `HF_HOME/hub`. MRMR evaluation runs on Sol as well once `sol_pack_eval.sh` has sent
the queries, indexes and embedders (about 30 GB, see below); the desktop route, copying `runs/grpo/<run>/merged` back
(7 GB) and running `03_eval_policy.sh` there, still works.

`configs/grpo_sol.yaml` differs from `grpo.yaml` in three places, each marked "Sol:" in the file: `policy.lora: null`
(full fine-tuning), fp32 master weights (`model_init_kwargs: {dtype: float32}`; at learning rate 1e-6 a bf16 weight
cannot represent the update, so a pure-bf16 full fine-tune silently does not train), and vLLM at 0.2 of the card.
Budget on 80 GB: 48 GB of weights, gradients and Adam states, a few GB of activations at batch 2 with gradient
checkpointing, 16 GB for vLLM. A checkpoint is ~36 GB, `save_total_limit: 3`. The sbatch script resumes from the
run's last checkpoint by itself when one exists, so a requeue or a second submit continues the run. The run report
and eval scripts work unchanged on `runs/grpo/<run>/` once it is copied back.

## Getting on Sol (researched Oct 20, 2026 from docs.rc.asu.edu; nothing run yet)

**Access.** Every connection to Sol goes through the ASU VPN: `ssh <asurite>@sol.asu.edu`, the web portal
(sol.asu.edu), the dashboard and Voyager all resolve only on the ASU network. Install the Cisco client (AnyConnect /
Secure Client) from sslvpn.asu.edu or MyApps, connect to `sslvpn.asu.edu/2fa` with the ASURITE password and Duo.
Students need no separate VPN request. The *desktop* needs the VPN too, since `sol_pack.sh` rsyncs from it
(Cisco has a Linux client; `openconnect` also works against the same gateway). The Sol account is either a class
account (the instructor requests "academic course support"; `myaccounts` then shows `class` in the QOS column) or
a sponsored research account (requested in Voyager naming a faculty sponsor, who approves it). The first command
after logging in is `myaccounts`: it decides the QOS and account lines below.

**What the docs settled, against what the brief assumed.**

| need | what we assumed | what Sol has (docs, Oct 2026) | change made |
|---|---|---|---|
| partition / QOS | `general` + `public` | `public` is the RC-owned partition (7 days, QOS `public`/`long`/`debug`/`class`); `general` is privately owned nodes and accepts only `grp_*`/`private`/`debug`, so the old header would have been rejected | sbatch uses `-p public -q public` |
| course account | not considered | `-q class -A class_<course>`: 24 h per job, 2 running jobs, 960 GPU-minutes running per user (one card for 16 h), at most 4 GPUs per job | commented in the sbatch; the 12 h 3B job fits, the 7B four-card 10 to 15 h job does not and needs a research account on the `public` QOS |
| GPU line | `--gres=gpu:a100:1`, "or h100" | request with `-G a100:1`; `a100` is the 80 GB card (renamed May 2026; `a100.40gb`, `a100.20gb` are the smaller ones). H100 (6 nodes) and H200 (1 node) sit only in `general`/`htc`, and `htc` caps jobs at 4 h, so on the public QOS the 80 GB A100 is the card. GH200 nodes are aarch64 (`arm` partition): our x86 wheels do not run there | `-G a100:1` |
| driver / torch build | CUDA 13.0 wheel in `uv.lock`, maybe cu128 | driver 615.71.09, CUDA 13.4, since the Oct 15, 2026 maintenance; x86 nodes run Rocky Linux 8.10 (glibc 2.28, fine for manylinux_2_28 wheels) | keep cu130; no cuda module, the wheels carry their CUDA libraries |
| 4-GPU node for the 7B | "a 4-GPU node of 80 GB cards" | A100 nodes are 4x A100 80 GB, 48 cores (2x EPYC 7413), 512 GiB; one whole node is `-N 1 -G a100:4 -c 48 --mem=480G` (3.5 GB is reserved for the OS) | nothing yet; needs the public QOS and the ZeRO config |
| scratch | ~200 GB, purge schedule unknown | 100 TB per user, not backed up, files not *accessed* for 90 days are deleted (weekly emails from day 45, a final warning under 7 days before). Home is 100 GiB | uv cache and managed Python moved to scratch (`UV_CACHE_DIR`, `UV_PYTHON_INSTALL_DIR`); copy finished checkpoints back well inside 90 days |
| GPU hours | ~250 GPU hours to request | nothing to request on the public QOS; priority is fairshare (`myfairshare`) | none |
| software | `uv` on a login node | RC ships `mamba` (`module load mamba/latest`, 2.9.0) and discourages `pip`; its vLLM recipe says not to use `uv` and offers a container instead. Login nodes reach the internet, so the standalone uv binary installs into `~/.local/bin` and `uv sync` builds our pinned env under `/scratch`. Fallback if the wheels fail: a mamba Python 3.12 env with pip inside it, or `apptainer run --nv` with the vllm image | sbatch puts `~/.local/bin` on PATH |
| transfer | rsync of 19 GB in, 7 GB out | rsync "for large files or folders", run from the workstation on the VPN, against `sol.asu.edu`; Globus for very large or many files | none |
| idle GPUs | not considered | since Oct 2026 jobs on the `public`/`class` QOS that leave their GPU idle are cancelled | watch the first job's log if it dies early; the fp32 load is the only GPU-idle stretch |

Still unverified: whether compute nodes reach the internet (the docs never say; RC's own vLLM job downloads weights
from Hugging Face inside the job, so probably yes). Our path does not depend on it.

**First session, in order.**

```bash
# 1. VPN on, then
ssh <asurite>@sol.asu.edu
myaccounts; myfairshare; myquota                       # account/QOS, priority, scratch usage
sinfo -p public -o "%P %a %l %D %G" | head             # the public partition and its GPUs
# 2. uv (login node has internet; ~/.local/bin is on PATH in the sbatch script)
curl -LsSf https://astral.sh/uv/install.sh | sh
mkdir -p /scratch/$USER && cd /scratch/$USER
git clone https://github.com/HectorHernandez1/CSE576-project.git && cd CSE576-project
export UV_CACHE_DIR=/scratch/$USER/.uv-cache UV_PYTHON_INSTALL_DIR=/scratch/$USER/.uv-python
uv sync --extra train && uv run pytest                 # pure-Python tests; vLLM/torch import on the GPU node
# 3. from the desktop (on the VPN), ~19 GB
scripts/grpo/sol_pack.sh <asurite>@sol.asu.edu /scratch/<asurite>/CSE576-project /scratch/<asurite>/hf
# 4. smoke on an interactive card first (htc: 4 h cap, never preempted, short queue)
salloc -p htc -q public -G a100:1 -c 8 --mem=64G -t 0-2
export HF_HOME=/scratch/$USER/hf HF_HUB_OFFLINE=1 VLLM_USE_FLASHINFER_SAMPLER=0
nvidia-smi && uv run python -c "import torch, vllm; print(torch.cuda.get_device_name(), torch.version.cuda)"
uv run python scripts/grpo/02_train.py --config configs/grpo_sol.yaml --smoke
exit
# 5. the real run; add --qos=class --account=class_<course> on a course account
sbatch scripts/grpo/sol_train.sbatch
squeue --me; tail -f logs/sol_mmrqr-grpo_<jobid>.log
```

**Five people on one copy.** The pack goes to Hector's scratch once; the others symlink `data/stackexchange`,
`artifacts/captions`, `data/mrmr` and `artifacts/index` from their own clone and point `HF_HOME` at the shared
`hf/`. The copy must be readable: `chmod o+x /scratch/<hector> /scratch/<hector>/CSE576-project` and
`chmod -R o+rX` on the four directories and `hf/` (or `setfacl -R -m u:<asurite>:rX ...` per person if scratch
honours ACLs). Runs stay in each owner's scratch. The workflow, the run queue and who runs what are in
[team.md](team.md).

**Evaluation on Sol too.** `scripts/grpo/sol_pack_eval.sh` sends, once, what `03_eval_policy.sh` reads: the MRMR
queries, qrels and corpus text, only the images the queries reference (the 31 GB of knowledge corpus images are not
needed, the indexes are prebuilt), `artifacts/index/`, and the 8B and 4B embedders, about 30 GB. Then
`sbatch scripts/grpo/sol_eval.sbatch <run>` scores a finished run on an `htc` A100 and writes its report, and the
numbers are committed from Sol. The merged weights never have to travel. The first eval on Sol should re-score run 3
(`3b_len`, copy its `merged/` over) and land within noise of 67.1 knowledge / 57.3 design before anyone trusts a new
number from there.

Optional: Voyager's MCP server (`https://voyager.rc.asu.edu/api/mcp`, token from Voyager > Keys > New agent
connection, VPN required) lets Claude Code on the Mac read the queue, accounts and scratch usage without a shell.
