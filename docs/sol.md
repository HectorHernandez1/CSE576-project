# Running on ASU Sol (one 80 GB card)

Sol trains all the weights of the 3B (RQR's own setup; the 5090 can only fit a LoRA) and scores the result on MRMR.
One shared copy of the data lives in Hector's scratch, named in `configs/sol.env`; every job script sources
`scripts/grpo/sol_env.sh`, which links that copy and the shared Python env into whichever clone submits the job, so a
teammate's whole setup is clone, `sol_check.sh`, `sbatch` (no `uv sync`; [team.md](team.md)). Weights and MRMR are
downloaded on Sol; the training set is streamed from the desktop through the laptop, because the Linux desktop cannot
join the VPN. The first session ran Oct 23 to 24, 2026 and the acceptance check below passed; runs 6 onward trained
there ([grpo_runs.md](grpo_runs.md)). The commands below are the ones that worked, and the section "Failures so far"
lists what broke and the guard that now catches it.

## First session, in order

```bash
# 1. VPN on the laptop (Cisco client from sslvpn.asu.edu or MyApps; gateway sslvpn.asu.edu/2fa, ASURITE + Duo), then
ssh hehernan@sol.asu.edu
myaccounts; myfairshare; myquota                       # class QOS on the CSE 576 account (seen Oct 23, 2026), priority, scratch
# 2. uv and the repo, under scratch (home is 100 GiB)
curl -LsSf https://astral.sh/uv/install.sh | sh
ssh-keygen -t ed25519 -C "$USER@sol" -f ~/.ssh/id_ed25519 -N "" && cat ~/.ssh/id_ed25519.pub   # private repo: add the key at github.com/settings/ssh/new
mkdir -p /scratch/$USER && cd /scratch/$USER
git clone git@github.com:HectorHernandez1/CSE576-project.git && cd CSE576-project
# configs/sol.env names the shared copy and the shared Python env; nothing to fill in, no uv sync
scripts/grpo/sol_check.sh && . scripts/grpo/sol_env.sh && uv run pytest -q   # first pytest ~20 min on a login node
# 3. weights from Hugging Face (34 GB, ~200 MB/s). Always inside a job: the login node kills the downloader (exit 137)
salloc -p public -q class -c 4 --mem=16G -t 0-4        # compute nodes reach the internet (checked Oct 23, 2026)
scripts/grpo/sol_fetch.sh --no-mrmr; exit              # MRMR can wait until step 7
# 4. the training set, from a second terminal on the laptop (10 GB, one tar stream desktop -> laptop -> Sol)
scripts/grpo/sol_pack.sh <user>@<desktop>:/path/to/CSE576-project <asurite>@sol.asu.edu /scratch/<asurite>/CSE576-project
# 5. smoke on an interactive card (public is the only partition that takes the class QOS)
salloc -p public -q class -G a100:1 -c 8 --mem=64G -t 0-2
. scripts/grpo/sol_env.sh
nvidia-smi && uv run python -c "import torch, vllm; print(torch.cuda.get_device_name(), torch.version.cuda)"
uv run python scripts/grpo/02_train.py --config configs/grpo_sol.yaml --smoke
exit
# 6. run 6 (the scripts default to --qos=class; add --account=class_... only if your default account is another course)
sbatch scripts/grpo/sol_train.sbatch
squeue --me; tail -f logs/sol_mmrqr-grpo_<jobid>.log
# 7. while it trains: MRMR (32 GB, 1 to 4 h, CPU-bound on the knowledge images) and the indexes (~3 GPU-hours)
salloc -p public -q class -c 4 --mem=16G -t 0-6; scripts/grpo/sol_fetch.sh; exit
sbatch scripts/grpo/sol_index.sbatch                  # captions, 8B and 4B indexes, then the no-rewrite row
# 8. when the run has written runs/grpo/3b_full/merged
sbatch scripts/grpo/sol_eval.sbatch 3b_full           # MRMR eval + report into results/grpo/3b_full/; commit it
```

Acceptance check, passed Oct 24, 2026: the no-rewrite row from Sol's own captions and indexes is knowledge 63.6,
theorem 48.2, negation 11.1, design 71.7, traffic 57.0 under the 8B, against the desktop's 63.4 / 48.2 / 11.1 /
71.3 / 56.9: within noise everywhere (1 point on knowledge, theorem and negation, 4 on design and traffic). The
second check, re-scoring run 3's `merged/` on Sol, is still open and worth doing once a card is free.

What to watch in the training log, from the README: `reward` drifting up from about -0.1, `reward_std` well above
0, `kl` well below 1, `completions/mean_length` off the 500-token cap within 100 steps. A flat dev reward at step
100 means the learning rate, first. A job that dies or hits its time limit resubmits itself (up to 4 times) and the next job resumes from the
last checkpoint, so at most 50 steps are lost; `squeue --me` shows the follow-up job.

## Config and memory

### VGPO (TRL)

The full-fine-tune Sol config is `configs/vgpo_trl_sol.yaml`; it keeps VGPO runs under `runs/vgpo/trl/<run>/`.
Claim a VGPO row in the Queue table in `docs/grpo_runs.md` before submission. Use the separate wrappers because the
GRPO Sol wrapper calls `scripts/grpo/02_train.py` and assumes `runs/grpo/`:

```bash
scripts/grpo/sol_check.sh
sbatch scripts/vgpo_trl/sol_train.sbatch --smoke
squeue --me; tail -f logs/sol_vgpo_<jobname>_<jobid>.log
# after a successful smoke:
sbatch scripts/vgpo_trl/sol_train.sbatch
```

The training wrapper resumes checkpoints, preserves steps 100 and 200 for MRMR selection, and submits the VGPO
evaluation wrapper after a clean finish. `sol_eval.sbatch` for GRPO does not handle VGPO's separate output path.
Confirm `artifacts/captions/Qwen2-VL-2B-Instruct/captions.jsonl` includes the StackExchange image hashes; if not,
run `scripts/grpo/01_caption_train_images.py` in an A100 allocation before training. The first VGPO smoke and full training run completed on Sol (full job 123063). After three startup failures, the
corrected evaluation job 206168 completed in 22 minutes and wrote 15 metrics files to
`results/vgpo/trl/vgpo_trl_sol_full/` (five subsets x 4B, 8B, and BM25). The results directory is synced into this checkout; checkpoints remain separately under `runs/vgpo/trl/`.

`configs/grpo_sol.yaml` is run 3's recipe (length penalty 0.05 from 128 tokens, truncated rollouts unmasked, KL weight
0.008) and differs from `grpo.yaml` in the places marked "Sol:" in the file: `policy.lora: null`
(full fine-tuning), RQR's learning rate 1e-6, Adafactor, fp32 master weights (`model_init_kwargs: {dtype: float32}`; at learning rate 1e-6 a bf16 weight
cannot represent the update, so a pure-bf16 full fine-tune silently does not train), and vLLM at 0.2 of the card.
Budget on 80 GB: 48 GB of weights, gradients and Adam states, a few GB of activations at batch 2 with gradient
checkpointing, 16 GB for vLLM, plus the frozen reference model the KL term needs. That sum did not fit with Adam
(the first smoke run OOMed allocating its states), so the optimizer is Adafactor; a checkpoint is then 15 GB,
`save_total_limit: 3`, one every 50 steps. On OOM: batch 1 with 32 accumulation steps, then a bf16 reference model.

## Cluster facts the scripts rely on (docs.rc.asu.edu, Oct 2026)

- **Our accounts (Oct 23, 2026).** Hector's user has course accounts only, QOS `class`, default account the CSE 576
  one; the team is in the same course. Limits: 24 h per job, 2 running jobs, 960 GPU-minutes running per user (one
  card for 16 h, so a 12 h training job plus a 3 h eval fit side by side), at most 4 GPUs per job. The 7B on four
  cards for 10 to 15 h does not fit (4 cards x 4 h is the cap) and needs a faculty-sponsored research account with
  the public QOS. `sacctmgr -nP show assoc user=$USER format=account,qos` prints the untruncated account names.
- **Individual (research) account, how to get one (Sandipan, email of Nov 7, 2026).** Request an "HPC Account" at
  https://docs.rc.asu.edu/voyager-request-account: ask for Sol access with Dr. Gupta as sponsor; if a justification
  is asked for, say you collaborate with a student from the CORAL Lab (Sandipan De) on a research project that needs
  A100 GPUs. Then email Dr. Gupta for the approval with Sandipan in copy; he follows up. **Accounting caution:** once
  the user is tagged with the individual account it is likely to become the default account for every `sbatch`, and
  the usage then lands on the PI's allocation. Test and debug on the class account (`--account=<class account>`,
  `sacctmgr` above prints its name) and use the sponsored account only for the large jobs once the bugs are out;
  our sbatch scripts pass `--qos=class` and inherit the default account, so check `squeue -o "%a"` on the first job
  after the account change. Status Nov 7, 2026: not requested yet.
- **Partition.** The class QOS is accepted only on `public` (7 days for public QOS, 24 h for ours). `htc` and
  `lightwork` take only the public QOS, so eval, smoke and download jobs all go to `public` too. `general` is
  privately owned nodes.
- **GPU.** `-G a100:1` is the 80 GB A100 (`a100.40gb` and `a100.20gb` are the smaller ones). A100 nodes are
  4 cards, 48 cores, 512 GiB, so the 7B's whole node is `-N 1 -G a100:4 -c 48 --mem=480G`. H100/H200 sit only in
  `general` and `htc`; the GH200 nodes are aarch64 and cannot run our wheels.
- **Driver.** 615.71.09, CUDA 13.4, Rocky Linux 8.10 on the x86 nodes: the cu130 torch wheel in `uv.lock` runs as
  is, no cuda module.
- **Scratch.** 100 TB per user, not backed up, files not *accessed* for 90 days are deleted (weekly emails from day
  45). The uv cache and managed Python live there too (`UV_CACHE_DIR`, `UV_PYTHON_INSTALL_DIR`). Home is 100 GiB.
- **Idle GPUs.** Since Oct 2026 a job on the class QOS whose GPU sits idle is cancelled. The fp32 model
  load is the only idle stretch in ours; a job that dies early with no error is this.
- **Software.** RC ships `mamba` and discourages `pip`; we install the standalone `uv` into `~/.local/bin` (the
  sbatch scripts put it on `PATH`) and build the pinned env from `uv.lock` under scratch. Login nodes reach the
  internet and so do compute nodes (checked Oct 23, 2026). Downloads run inside a job: the login node kills the
  Hugging Face downloader (exit 137). `uv run pytest` on a login node takes ~20 min the first time (importing torch
  and vLLM off the shared filesystem), 30 s on the desktop; run it once per clone.
- **Priority.** Nothing to request on the public QOS; it is fairshare (`myfairshare`).

## Failures so far, and what now catches each

Every one of these was a seam between two environments (desktop and Sol, main and a branch, the owner's account and
a teammate's) that nobody checked before relying on it. Each row names the guard that exists now; a new seam gets a
new row *and* a new guard before anyone depends on it.

| date | what failed | why | guard now |
|---|---|---|---|
| Oct 24 | run 6 trained without run 3's length shaping | `grpo_sol.yaml` predated run 3 and nobody diffed the two configs | `test_sol_config_only_differs_from_the_desktop_config_where_documented` |
| Oct 24 | first smoke OOM at the first optimizer step | Adam's states next to the fp32 reference model do not fit in 80 GB | Adafactor in `grpo_sol.yaml`; the memory note there |
| Oct 25 | eval of run 6 died at import on the compute node | uv's hardlinked venv showed different file listings on different BeeGFS nodes | one shared venv built with `UV_LINK_MODE=copy`, never synced in a job (`sol_env.sh`) |
| Oct 25 | eval of run 8 never ran | `--dependency=afterok:<job>` on a training job that resubmits itself under a new id | the training job submits its own eval at a clean finish; no dependency chains |
| Oct 25 | run 8 crashed at step 1 | `--set grpo.learning_rate=5e-6`: PyYAML reads an exponent without a dot as a string | `parse_override_value` + `test_set_override_exponent_numbers_are_floats` |
| Oct 25 | report crashed for every Sol run | `p.get("lora", {}).get("r")` with `lora: null` | `test_render_report_full_fine_tuning_has_no_lora_to_mention` |
| Oct 25 | retrieval smoke imported the wrong code | the shared venv's editable `mmrqr` points at the owner's clone; a branch clone ran main's reward | `sol_env.sh` puts the submitting clone first on `PYTHONPATH`; `sol_check.sh` prints which `mmrqr` imports |
| Oct 25 | the shared copy was readable only in part | `chmod` was run on `hf/` alone | `chmod -R o+rX` on data, artifacts, configs, scripts, hf, venv; `sol_check.sh` checks each path |
| Oct 25 | desktop eval failed at vLLM start-up | another process held 4 GB of the 5090 | `nvidia-smi` before a desktop eval; whisper-server off while evals run |
| Oct 24 | the index job rewrote the README tables from a partial `results/` | `write_status.py` renders whatever a checkout has | removed from the job; the record step pulls first |
| Oct 25 | retrieval smoke died constructing the reward | `--smoke` shrinks the budget to 64 tokens while `length_free_tokens` is 128, which the reward rejects; no smoke had run since the shaping was added | `run.py` scales the free zone to the smoke budget; `test_smoke_budget_is_compatible_with_the_length_penalty` |
| Oct 25 | a crashed job resubmitted itself four times | the wrapper resubmitted on any non-zero exit | resubmission only after a checkpoint exists or on the time-limit signal; never for a smoke |
| Oct 25 | independent review of the pipeline found 17 latent faults of the same classes | nobody but the owner had run anything; every seam was untested | fixed in commits e36604d, 00cc96f, 960c954 (wrapper carries account/time/name, finished-run guard, `--run-name=`, stale links, `--set` surprises, `--resume` guard, pytest path, retrieval cache tag, report); the review is the model for the next one |
| Oct 26 | run 15's two-GPU job died at start-up: `CUDA error: invalid device ordinal` | `sbatch -G a100:2` without `--nodes=1` allocated one A100 on each of two nodes (sg003, sg004); the single process saw one card and `reward.device=cuda:1` pointed at nothing | `#SBATCH --nodes=1` in `sol_train.sbatch`; check `sacct -o AllocTRES,NodeList` when a multi-GPU job misbehaves |
| Oct 26 | a 2-byte file named `0` (content `8`) appears untracked in the clone's root | written during the eval job's first minutes of imports (00:14 to 00:21 for job 66608395; the same at run 9's eval), before vLLM starts; the writer is not found yet | harmless; delete it, do not commit it; still open |
| Nov 3 | the E-VQA build sat silent for many minutes on the landmarks tar, then finished in 50 s on a rerun | a slow CDN connection: the 120 s timeout fires only when *no* bytes arrive, so a trickle never ends; the stream logged nothing until done | the tar stream logs `GB streamed, MB/s` every 256 MB; Ctrl+C and rerun, fetched images are reused (`image_index.jsonl`) |
| Nov 3 | (avoided) the captioner in a teammate's clone would append to the owner's read-only caption cache | `sol_env.sh` links `artifacts/captions` to the shared copy when the clone has none | a clone that captions new images makes its own `artifacts/captions` *before* sourcing `sol_env.sh` (next section) |
| Nov 9 | the first continuation of a finished run (run 30, `--resume` under a new run name) was refused twice, then resumed with no weights loaded | (1) the resume settings check read `config.resolved.json` as the bare config while `run.py` writes `{grpo, smoke}`, and then listed the two `reward.length_floor_*` keys the configs gained after the checkpoint, at 0, as changes; (2) transformers 5.17's `Trainer._load_from_checkpoint` calls `load_state_dict(strict=False)` with the saved names, and `save_pretrained` writes Qwen2.5-VL's original names (`model.layers.*`, `visual.*`) where the module has `model.language_model.*` / `model.visual.*`: every key "missing", only a warning, and the job trained the base model under a step counter at 300 (KL 0.0001 where the run had ended at 0.05) | `test_resume_refuses_changed_settings` (the written shape, `run_name`, a new key at its off value passes, a set one refuses); `patch_resume_loader` in `run.py` loads a full-weight checkpoint through `from_pretrained` and raises on any missing or unexpected key, `test_full_weight_resume_loads_through_from_pretrained_and_refuses_a_partial_match`; and a resumed run's first logged KL must sit in the range it ended at, not near 0 |

**Before a new kind of job is submitted** (new script, new branch, new account, new machine): run it as a smoke
first (`--smoke`), from the clone and account it will really run from, and read the first 50 lines of its log.
`scripts/grpo/sol_check.sh` for a new clone; `uv run pytest` for new code; the drift test for a new config.

## Sharing the copy

Everything above lands in the two paths in `configs/sol.env`, Hector's `/scratch/<asurite>/CSE576-project` and
`/scratch/<asurite>/hf`. Open them once: `chmod o+x /scratch/<asurite> /scratch/<asurite>/CSE576-project` and
`chmod -R o+rX` on `data`, `artifacts`, `configs`, `scripts`, `hf` and the shared venv (done Oct 25, 2026).
From then on `scripts/grpo/sol_env.sh`, sourced by every job
script, links the five data directories into the submitting clone and sets `HF_HOME`; a teammate never copies or
links by hand. Nobody writes into the shared copy; reads refresh its 90-day clock. Runs, results and logs stay in
each owner's clone.

## A teammate's own clone (Nov 2026, from building the E-VQA set)

What Sai's first session added to the steps above. The E-VQA build itself is `scripts/train/03_build_evqa.py`.

- **Cloning the private repo.** Sol's git first tries a graphical password box (`gnome-ssh-askpass ... cannot open
  display`); harmless, `unset SSH_ASKPASS` silences it. Over HTTPS GitHub refuses the account password: use an SSH key
  (step 2 above, `git@github.com:` URL) or a classic token with only the `repo` scope as the password. Save the token
  once with `git config --global credential.helper store` (plain text in `~/.git-credentials`; `chmod 600` it).
  Clone the branch you need with `-b <branch>`: a bare clone gives `main`.
- **`artifacts/` and `data/` are not in a fresh clone** (`.gitignore`). `sol_env.sh` creates them and links the six
  shared folders, but only the ones that do not exist yet. A clone that writes captions (any new training set) makes
  its own cache first, so the captioner never writes into the owner's read-only copy:
  ```bash
  mkdir -p artifacts/captions && cp -r /scratch/hehernan/CSE576-project/artifacts/captions/* artifacts/captions/
  . scripts/grpo/sol_env.sh && ls -la artifacts/ | grep captions   # a directory, not "captions -> ..."
  ```
  Already linked? `rm artifacts/captions` (no trailing slash: removes the link only), then the two lines above.
- **Source `sol_env.sh`, do not execute it**: `. scripts/grpo/sol_env.sh`, once per new shell and inside every
  `salloc`. It only sets variables (shared venv, `HF_HOME`, `PYTHONPATH` = this clone first, offline flags, caches)
  and links data; `./sol_env.sh` would set them in a child shell that exits. `HF_HUB_OFFLINE=1` stops model loading
  from the network only: the E-VQA builder downloads over plain HTTP and works under it.
- **An `salloc` shell is a job.** The prompt changes from `sol-login05` to a node (`sc007`), and fairshare counts the
  held CPUs/GPUs/memory for every minute until `exit`, busy or idle. Chain the exit so the node is released when the
  work ends, or run one command as a job without an interactive shell:
  ```bash
  uv run python scripts/train/03_build_evqa.py pool; exit       # ; exits whether it succeeded or not
  srun -p public -q class -c 8 --mem=32G -t 0-2 bash -c '. scripts/grpo/sol_env.sh && uv run python ...'
  ```
  Start long interactive work inside `tmux` on the login node (`tmux new -s evqa`; detach Ctrl+B D; `tmux attach -t
  evqa`), so a sleeping laptop or a dropped VPN does not kill the job. GPU jobs: prefer `sbatch`, since an idle card on
  the class QOS is cancelled. `squeue --me` lists what you hold; `myquota` shows scratch use (100 TB, 90-day purge).
- **Is a silent job moving?** From a second terminal: `ssh sol.asu.edu`, `ssh <node>` (allowed while you have a job
  there), then compare `grep rchar /proc/<pid>/io` ten seconds apart (`pgrep -u $USER -f <script>` gives the pid).
  Growing by ~100 MB per 10 s is a healthy download; a few MB means a crawling connection (Ctrl+C, rerun); flat means
  stuck.

## Sharing your own clone with named teammates only (Nov 2026)

`scripts/grpo/sol_share.sh <user>...` gives the named users read access to your clone (and pass-through on
`/scratch/$USER`, no listing) with POSIX ACLs: no group change, nothing opened to other Sol users, never write.
Files written later inherit it. `--revoke <user>` takes it back, `--show` lists who has access. Your primary group
(e.g. a research group) keeps whatever access it had; remove it with `chmod -R g-rwx` on the clone if needed.

## Adding a new training set to the shared copy (E-VQA, Nov 2026)

A data set built in a teammate's clone (here Sai's `data/evqa`, built Nov 3–4) reaches everyone the same way the
StackExchange set does: one copy in the shared folder, linked by `sol_env.sh`. A training set needs **its captions
too**: the reward's baseline query and `sample` read them, and every clone's `artifacts/captions` links to the shared
cache, so captions that live only in the builder's own cache are invisible to everyone else (their runs warn "images
without captions" and the baseline reads `[Image 1]`).

1. **The builder opens their copy** (read-only; "others" is every Sol user, fine for public data and captions):
   ```bash
   chmod o+x /scratch/vmanda12 /scratch/vmanda12/CSE576-project /scratch/vmanda12/CSE576-project/data /scratch/vmanda12/CSE576-project/artifacts
   chmod -R o+rX /scratch/vmanda12/CSE576-project/data/evqa /scratch/vmanda12/CSE576-project/artifacts/captions
   ```
2. **The owner of the shared copy (Hector) copies the set and merges the captions** (appends only the sha1s the
   shared cache lacks):
   ```bash
   cp -r /scratch/vmanda12/CSE576-project/data/evqa /scratch/hehernan/CSE576-project/data/
   python3 - <<'EOF'
   import json
   mine = "/scratch/vmanda12/CSE576-project/artifacts/captions/Qwen2-VL-2B-Instruct/captions.jsonl"
   shared = "/scratch/hehernan/CSE576-project/artifacts/captions/Qwen2-VL-2B-Instruct/captions.jsonl"
   have = {json.loads(l)["sha1"] for l in open(shared) if l.strip()}
   new = [l for l in open(mine) if l.strip() and json.loads(l)["sha1"] not in have]
   open(shared, "a").writelines(new); print(f"appended {len(new)} captions")
   EOF
   chmod -R o+rX /scratch/hehernan/CSE576-project/data/evqa /scratch/hehernan/CSE576-project/artifacts/captions
   ```
   Expect about 20,459 appended. Don't run this while a captioning job writes to the shared cache.
3. **Nothing else for teammates:** `sol_env.sh` links `data/evqa` into every clone (added to its link list Nov 4,
   2026; it links only folders the shared copy has, so the line is a no-op until step 2). A clone that already has a
   real `data/evqa` folder (the builder's own) keeps it.
4. **Check from a teammate's clone:** `. scripts/grpo/sol_env.sh` prints `linked data/evqa -> /scratch/hehernan/...`;
   then `wc -l data/evqa/train.jsonl` gives 7000.

Until step 2, a teammate can link the builder's copy by hand before sourcing `sol_env.sh`:
`ln -s /scratch/vmanda12/CSE576-project/data/evqa data/evqa` and
`mkdir -p artifacts && ln -s /scratch/vmanda12/CSE576-project/artifacts/captions artifacts/captions`. Data in a
personal scratch is purged for everyone after 90 days unaccessed, so step 2 is the lasting fix.

## The 7B run (branch `7b-run`, Nov 18, 2026)

Queue rows 14 and 36: the 7B policy trained with GRPO, every weight, on StackExchange and E-VQA mixed half and half,
300 steps, two A100s in one process (`configs/grpo_sol_7b_full_mix.yaml`, whose header has the memory arithmetic).
Siddharth submits it from his own clone and account; the data, the weights and the Python environment are the shared
copy in Hector's scratch.

**Branch `7b-hector` (Nov 21, 2026): Hector runs both seeds himself, cut into jobs of 100 steps.** One 8 h job does
not finish the run (5.8 h of steps, 2.1 h of dev evals, 19 min to the first step), and the class QOS caps a user at
960 GPU-minutes running. `MMRQR_STEPS_PER_JOB=100` (`scripts/grpo/sol_7b.sh --steps-per-job 100`) makes each job train
100 steps past the checkpoint it started from, stop right after that step's dev eval and checkpoint
(`02_train.py --stop-after`, exit status 75) and submit the next job; no step is trained twice. A job is about 3 h
under a 4 h limit, so the two seeds' jobs together are exactly the 960 GPU-minutes and train side by side. A job that
dies or hits its limit still resubmits itself from the last checkpoint as before. From
`/scratch/hehernan/CSE576-7b-hector`:

```bash
scripts/grpo/sol_7b.sh --steps-per-job 100 --no-smoke
scripts/grpo/sol_7b.sh --steps-per-job 100 --no-smoke --seed 1
```

Submitted Nov 21, 2026: job 2165623 (seed 0) and job 2165624 (seed 1); each run's later jobs are submitted by the one before.
Both runs reached step 200 on Nov 21 (jobs 2172109 and 2174050 resumed from checkpoint-100 after 4.5 h and 3.5 h in the
queue). Their last jobs (2201134 and 2201036) then waited more than a day: the class account's fair-share factor for
Hector had fallen to 0.17 after about 20 GPU-hours, with every A100 in use. On Nov 22, with the professor's OK, the same
two jobs were queued a second time on Hector's other class account (`class_cse59827694spring2026`, fair-share 0.94:
jobs 2264419 and 2264420), the first pair left in the queue. `sol_train.sbatch` keeps a run to one job: the job that
starts cancels the run's other jobs, and a job that finds an older one running leaves. The class QOS limits (two
running jobs, 960 GPU-minutes) are per user, across both accounts.
The first submission (jobs 2164141 and 2164142) died in seconds: the job listed the run's checkpoints before there were any,
and `ls` on a missing directory under `set -o pipefail` ended the script. Fixed with a test that runs the job script against
stubbed `uv`, `sbatch` and `squeue` (`test_sol_train_cuts_a_run_into_jobs_at_checkpoints`).
The 3-step test is skipped: the same settings passed on this account in jobs 2084091, 2084092 and 2149727. The jobs
ask for 96 GB of RAM (job 2149727 reached its 64 GB). On `7b-run` the launcher is unchanged (Siddharth's command, one
8 h job at a time); rows 14 and 36 are Hector's now, so nothing is submitted from `7b-run` without asking him.

Both runs finished on Nov 22, 2026 (seed 1 at 20:15, seed 0 at 20:21 MST; jobs 2264420 and 2264419, 2 h 16 min and
2 h 27 min): each resumed from checkpoint-200, moved it to `keep/`, wrote `merged/` (33 GB, fp32) and exited 0, and
each cancelled its older twin on the first class account when it started. To the 5090: a merged 7B policy is 33 GB,
and through the laptop with the desktop on Wi-Fi it took 3.3 h (4 to 6 MB/s; two pulls side by side carried 6 MB/s
against 4 for one). `sol_pull.sh` is one tar stream, which starts over if it breaks, so the big file was pulled by
byte offset instead (`ssh sol "tail -c +$((have+1)) model.safetensors" | ssh desktop "cat >> model.safetensors"`,
repeated until the sizes match), the small files as a tar, then `sha256sum` on both sides. Results:
[grpo_runs.md](grpo_runs.md) "Runs 14 and 36".

**Rows 37 and 38** (`configs/grpo_sol_7b_full_se.yaml`, six jobs of 100 steps per seed), submitted Nov 24, 2026 at 19:15
on the first class account: the 3-step test (job 2364202) passed on Nov 25 (22 min, 75 s a step, peaks 70.9 and 67.4 GiB),
seed 0's first job (2364203) ran steps 1 to 100 that morning (2 h 49 min, peak 78.1 GiB reserved of 79.3 on the first
card) and queued its second (2393930). Seed 1's first job (2364205) waited 24 h (fair-share 0.20 on the first class
account, 0.61 on the second), so on Nov 25 at 19:17 it was queued a second time on `class_cse59827694spring2026` (job
2407928, the same `--comment=mmrqr:7b_full_lr3e-6_s600_seed1`; the first copy stays in the queue and the one that
starts cancels the other). Hector's rule for these two runs (Nov 24): a job goes on the second account only after 24 h
in the queue.

The copy on the second account started first (Nov 25, 23:01, under 4 h in its queue), cancelled 2364205 and ran steps 1
to 100 (2 h 37 min, peaks 73.9 and 69.4 GiB reserved). A job submits its successor on the account it ran on, so seed 1's
second job (2413620) landed on the second account with no wait behind it. Slurm does not let a user change a pending
job's account (`scontrol update ... Account=` is refused), so on Nov 26 at 02:48 the same job was submitted on the first
class account (2437736) and 2413620 cancelled: the 24 h rule holds per job, not per run.

Nov 26, 2026: Hector dropped the 24 h wait for these two runs ("you have to use the second account"). From then on a
waiting job of rows 37 and 38 is queued on both class accounts at once, one copy each, and the copy that starts cancels
the other. First pair under the new rule, at 11:13: seed 0's third job (2452766 on the first account, 2456243 on the
second) and seed 1's third job (2455556 and 2456256). Both runs were at step 200 of 600 (seed 0's second job 2393930
waited 16.5 h on the first account, seed 1's second job 2437736 5.3 h).

Both copies on the second account started within 15 minutes (11:19 and 11:27) and cancelled their twins. From there each
job chained its successor on the second account and the runs finished on it: no first-account copies were added after
Nov 26 14:47, because the ASU VPN on the Mac was down until Nov 27 14:47 and nobody could reach the login node. The
chain needs no one: every job submitted the next.

| steps | seed 0 (`7b_full_lr3e-6_s600`) | wait, run | seed 1 (`7b_full_lr3e-6_s600_seed1`) | wait, run |
|---|---|---|---|---|
| 1 to 100 | 2364203 (first account) | 15 h, 2 h 49 min | 2407928 (second) | 4 h on the second (27.8 h on the first), 2 h 37 min |
| 101 to 200 | 2393930 (first) | 16.5 h, 2 h 43 min | 2437736 (first) | 5.3 h, 2 h 53 min |
| 201 to 300 | 2456243 (second) | 6 min, 4 h 00 min | 2456256 (second) | 13 min, 3 h 50 min |
| 301 to 400 | 2468794 (second) | 6.6 h, 2 h 44 min | 2468847 (second) | 4.1 h, 2 h 51 min |
| 401 to 500 | 2480935 (second) | 3.4 h, 2 h 44 min | 2475399 (second) | 16 min, 2 h 51 min |
| 501 to 600 | 2484531 (second) | 2 min, 2 h 46 min | 2481439 (second) | 3.0 h, 2 h 37 min |

Seed 1 finished Nov 27 at 06:59, seed 0 at 09:26, each with `merged/` (31 GB) and checkpoints 100 to 500 in `keep/`; no
out-of-memory error in 12 jobs (highest peak 78.1 GiB reserved of 79.3 on the first card, job 2364203). The two third
jobs started 7 minutes apart and took 53 and 46 minutes from job start to the policy on the cards, against 17 minutes
for a later job (2468794); both logs show the same times for the caption cache (11:51:58) and the loaded policy
(12:13:04), so the shared scratch stalled, not one job. Seed 0's job ended 2 seconds inside its 4 h limit. A 7B job of
100 steps needs `--time=5:00:00` to survive such a stall. Hector's fair-share on the second class account went from 0.61 (Nov 25) to 0.03 (Nov 27).

```bash
MMRQR_NO_EVAL=1 MMRQR_STEPS_PER_JOB=100 sbatch --parsable --account=class_cse59827694spring2026 -G a100:2 --mem=96G \
  --time=4:00:00 --comment=mmrqr:7b_full_lr3e-6_s600_seed1 scripts/grpo/sol_train.sbatch \
  --config configs/grpo_sol_7b_full_se.yaml --run-name 7b_full_lr3e-6_s600_seed1 --set grpo.seed=1
```

**Hector, once, before anyone submits** (the 7B weights, 16 GB, into the shared `hf/`; compute nodes reach the
internet, the login node kills the download). Done Nov 18, 2026, job 1918914:

```bash
cd /scratch/hehernan/CSE576-project && git fetch origin && git switch 7b-run && git pull
salloc -p public -q class -A class_cse57669240fall2026 -c 4 --mem=16G -t 0-1
scripts/grpo/sol_fetch.sh --7b; exit
```

**Siddharth, on a Sol login node, from the repo root of his clone** (no clone yet: `git clone
https://github.com/HectorHernandez1/CSE576-project.git /scratch/$USER/CSE576-project`, then `cd` into it; `uv` once
with `curl -LsSf https://astral.sh/uv/install.sh | sh`):

```bash
git fetch origin && git switch 7b-run && git pull
scripts/grpo/sol_7b.sh
```

The script prints one line per check and submits nothing while one fails. It then gives Hector read access to the
clone, submits a 3-step test at the real settings (1 h limit) and the 300-step run behind it (`--dependency=afterok`,
8 h limit), both on two A100s and on `class_cse57669240fall2026`, and prints the job ids and the run's path to send to
Hector. The run resumes and resubmits itself like every training job here and does not submit an MRMR evaluation.

- `scripts/grpo/sol_7b.sh status`: the queue, the step, the last 25 steps' reward, KL and length, the latest dev
  eval, errors, and the last lines of the newest log. This is the report to paste to Hector.
- `scripts/grpo/sol_7b.sh --seed 1`: the second seed. It can be queued at any time; Slurm starts it when the first
  run is done, because one run is the class QOS's whole per-user allowance (two cards for 8 h, 960 GPU-minutes
  running). No other GPU job of Siddharth's runs beside it.
- A two-card job waits longer in the queue than a one-card job: Hector's tests waited 3 to 22 h (Nov 19 and 20, 2026).
- Tested on Hector's account from a second clone on this branch, three steps at the real settings (Nov 21, 2026, jobs
  2084091 and 2084092): 69 s a step, 19 min from job start to the first step, peak 70.5 and 67.2 GiB of the two
  79 GiB cards. 300 steps are 5.8 h plus six dev evals, so the run finishes in one 8 h job or needs a second for its
  last steps (it resubmits itself). The run logs each card's weights and memory before the first step and its peak
  at the end (`policy weights (GiB)`, `cuda:N before the first step`, `cuda:N peak during training`).
- How the split was found: with `[11GiB, 24GiB]` the second card held 22.0 GiB of the weights, carried three times
  (weights, gradients, reference copy), and ran out at the first step (jobs 1922148 and 2070661). A card that is not
  the last places its budget minus 2 GiB, so `[15GiB, 24GiB]` places 12.4 GiB on the first card. To try another split
  without editing the file: `--set policy.max_memory=14GiB,24GiB` (no brackets, no spaces).
- Not tested on the 7B yet: a dev eval (every 50 steps) and a resume from a checkpoint.
- Out of memory: the job resubmits itself from the last checkpoint; if it happens before step 50 it stops for good.
  Either way tell Hector and paste `scripts/grpo/sol_7b.sh status`.
- The fallback is the same run through a LoRA on one A100, `scripts/grpo/sol_7b.sh --lora`
  (`configs/grpo_sol_7b_mix.yaml`): smoke job 1918915 passed, two steps at the real settings (job 1920771) took 52 s
  each with a peak near 49 GB.

**Afterwards (Hector):** the trained policy (`runs/grpo/7b_full_mix_titlesec_b04/merged`, 33 GB in fp32) is pulled
from Siddharth's clone to the 5090 with `scripts/grpo/sol_pull.sh` and scored there in both modes.

## Five 7B experiments (Nov 29, 2026, branch `7b-hector`)

Rows 37 and 38 moved the 7B (KL 0.1) and left MRMR knowledge on the untrained 7B. Five runs follow, each rows 37 and 38's
recipe (`configs/grpo_sol_7b_full_se.yaml`) with one change, 300 steps, two seeds, one person per experiment on their
own class allowance (Queue rows 39 to 48 in [grpo_runs.md](grpo_runs.md)):

| letter | run | change | why |
|---|---|---|---|
| A | `7b_full_se_cap1024` | rollout cap 500 → 1,024 tokens (batch 1, 32 accumulation steps) | 64% to 82% of rows 37 and 38's rollouts were cut at 500 tokens; scoring allows 1,024 |
| B | `7b_full_se_len300` | length penalty 0.05 past 300 tokens | the same problem from the other side: the policy is paid to finish inside the cap |
| C | `7b_full_se_append` | `reward.score` append | the reward measures the mode the bar is measured in; never trained on StackExchange |
| D | `7b_full_se_b04` | KL weight 0.008 → 0.04 | the KL rose to 0.1 with spikes while the train reward fell |
| E | `7b_full_se_append_b04` | C and D together | runs 14 and 36's reward and KL at the rate that moves the 7B |

On a Sol login node, in your own clone (ASU VPN on), from your own branch:

```bash
git fetch origin && git switch -c 7b-<your name> origin/7b-hector
scripts/grpo/sol_7b.sh --exp A --name "Your Name"      # your letter; add --dry-run first to see what it will do
scripts/grpo/sol_7b.sh status                          # once or twice a day; paste the output to Hector
```

The one command runs the checks, writes your name into your two Queue rows (one commit on your branch, pushed), queues
a 3-step test (1 h) and both seeds behind it. Each seed is a chain of 4 h jobs on two A100s, 100 steps a job (A: 50
steps in 5 h jobs, so its second seed starts about 2 h after the first), each job submitting the next; the two seeds
are the class QOS's whole allowance (960 GPU-minutes running), so nothing else of yours runs meanwhile. No job scores anything on Sol (`MMRQR_NO_EVAL=1`).

- The claim is a git commit, and a new Sol account has no git name or email: the checks say so and give the two
  `git config --global` lines. Nov 29, 2026: Hector's own submit of B failed there ("unable to auto-detect email
  address") after the rows were edited; the check now comes first, and a failed commit puts the rows back.
- The reward targets are in the shared copy (`artifacts/reward_targets/stackexchange_Qwen3-Embedding-0.6B.npz`, run 6's
  file, md5 `9b7ebc62…`, placed Nov 29, 2026); `sol_env.sh` links the folder into the clone, nothing is embedded.
- Experiment A is the one unmeasured recipe: read the peak memory of the two cards and the seconds per step from the
  3-step test's log and send them to Hector. 50 steps fit a 5 h job up to about 200 s a step (rows 37 and 38: 94 s);
  above that, `scancel` the two training jobs and tell Hector.
- Stop and tell Hector, instead of letting it run: an out-of-memory error; a job that says "not resubmitting"; the mean
  rollout length under 40 tokens (C and E: the one-sentence collapse of runs 22 and 23); the KL above 1 on 20 steps
  in a row (single steps above 1 recover: 15 of them in rows 37 and 38).
- Done: `runs/grpo/<run>/merged` exists for both seeds. Send Hector the two paths and the last `status` output, and
  delete nothing: the launcher has given him read access to the clone, he pulls the two policies (33 GB each) to the
  5090 and scores them there.
- Do not push to `main`, `7b-hector` or `7b-run`, and open no pull request: your branch holds only your claim.


**Rows 41 and 42** (experiment B, `configs/grpo_sol_7b_full_se_len300.yaml`, three jobs of 100 steps per seed), submitted
by Hector on Nov 29, 2026 at 16:34 on the first class account, the one with the higher fair-share that day (0.224
against 0.055 on the second). The 3-step test (job 2703617) passed in 25 min. All six training jobs ran on the first
account, without an out-of-memory error (highest peak 78.2 GiB reserved of 79.3 on the first card, job 2703618):

| steps | seed 0 (`7b_full_se_len300`) | wait, run | seed 1 (`7b_full_se_len300_seed1`) | wait, run |
|---|---|---|---|---|
| 1 to 100 | 2703618 | 31 min (behind the test), 4 h 00 min | 2703619 | 14.4 h, 3 h 04 min |
| 101 to 200 | 2709239 | 35.5 h, 2 h 42 min | 2758314 | 22.4 h, 2 h 46 min |
| 201 to 300 + merge | 2887108 | 33.1 h, 2 h 56 min | 2887153 | 36.0 h, 2 h 47 min |

- Seed 0's first job ended 11 s inside its 4 h limit: scratch stalls slowed single steps to 138 s, the job queued its
  successor at the USR1 signal (20:56) and the step-100 save landed minutes before the limit. A save cut short there
  would have left a checkpoint folder without `trainer_state.json`, which the Trainer's own last-checkpoint pick fails
  on in every restart; a resume now skips such a folder and continues from the newest complete one (f2f1927).
- The waits grew as the account's fair-share fell (0.224 on Nov 29, 0.109 on Dec 1, 0.132 on Dec 2). On Dec 2 at 14:30
  about 300 of the 378 pending A100 jobs were ahead of the two last jobs. Nothing a user can change shortened that: the
  second class account's fair-share was lower (0.113), the class QOS runs only on `public`, and the 4 h limit was left
  alone because 3 of the 16 jobs of 100 steps on rows 37, 38, 41 and 42 until then ran 3 h 49 min or more (a job cut off
  before its checkpoint goes back to the end of the queue). Slurm's start estimates for the two jobs moved between Dec 2 11:20 and Dec 3 05:45 from one
  3-hour check to the next.
- Dec 1, 2026, evening: the Slurm controller did not answer from the login node (`squeue`: "Socket timed out on
  send/recv operation" at 20:32, "Unable to contact slurm controller (connect failure)" at 21:47, `scontrol ping`
  failed too). The two pending jobs were still queued when it answered again.
- The pull on Dec 3: one stream per policy, Sol to the Mac to the desktop with nothing stored on the Mac
  (`ssh sol "tail -c +<bytes the desktop has + 1> model.safetensors" | ssh desktop "cat >> model.safetensors"`, so a
  dropped VPN resumes at the byte it stopped), 72 min and 99 min for 33.2 GB (7.7 and 5.6 MB/s), sha256 equal on Sol
  and the desktop; the small files (`config.resolved.json`, `checkpoints/completions`, the last `trainer_state.json`)
  by tar as in `scripts/grpo/sol_pull.sh`.

**Rows 39 and 40** (experiment A, `configs/grpo_sol_7b_full_se_cap1024.yaml`, six jobs of 50 steps per seed, 5 h limit
each), submitted by Siddharth from his clone (`/scratch/sjain330/CSE576-project`, branch `7b-siddharth`) on his class
allowance. The 3-step test (job 3094461) passed on Dec 3 in 36 min. All twelve training jobs ran without an
out-of-memory error (highest peaks 73.5 GiB allocated and 78.3 reserved of 79.3) at a median 80 to 85 s a step, so
50 steps took about 2 h of a job's 5 h. The times below are read from the job logs (first log line to the log's last
write); Sol's `sacct` does not show another user's jobs, so the queue waits are counted from the previous job's end,
when it queued its successor:

| steps | seed 0 (`7b_full_se_cap1024`) | wait, run | seed 1 (`7b_full_se_cap1024_seed1`) | wait, run |
|---|---|---|---|---|
| 1 to 50 | 3094462 | 15 min (behind the test), 2 h 08 min | 3094466 | behind seed 0's first job, 2 h 04 min |
| 51 to 100 | 3098897 | 2 h 24 min, 2 h 03 min | 3102501 | 3 h 28 min, 2 h 00 min |
| 101 to 150 | 3123831 | 4 h 19 min, 2 h 02 min | 3127739 | 3 h 26 min, 2 h 11 min |
| 151 to 200 | 3133292 | 2 h 36 min, 2 h 01 min | 3137123 | 9 h 15 min, 3 h 10 min |
| 201 to 250 | 3140203 | 12 h 00 min, 2 h 08 min | 3162543 | 21 h 49 min, 2 h 00 min |
| 251 to 300 + merge | 3167536 | 41 h 15 min, 2 h 09 min | 3212528 | 36 h 46 min, 2 h 09 min |

- Compute: 12.5 h of jobs on seed 0 and 13.6 h on seed 1 on two A100s each, about 52 A100-hours for the pair (53 with
  the test).
- The merged `model.safetensors` (33,168,748,432 bytes) was written mode 600, so the read access the launcher gave
  Hector did not reach it; Siddharth ran `chmod -R g+rX runs/grpo/7b_full_se_cap1024*/merged` on Dec 7.
- The pull on Dec 7, as for rows 41 and 42: one resumable stream per policy, Sol to the Mac to the desktop, about 7 MB/s
  (about 75 min a policy), sha256 equal on Sol and the desktop.
