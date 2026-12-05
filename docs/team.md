# Working as a team on Sol (five people, from Oct 22, 2026)

Until now one machine, the desktop, trained every run, scored it on MRMR and rendered the tables. Sol lets five
people train at once, so this page says where things live, how a run is claimed, run, scored and recorded, and
who does what. The cluster facts (VPN, accounts, partitions, scratch) are in [sol.md](sol.md); the training
how-to is the README section "GRPO training of the rewriter".

## Joining (each person, once)

```bash
# VPN on (Cisco client from sslvpn.asu.edu or MyApps; gateway sslvpn.asu.edu/2fa, ASURITE + Duo), then
ssh <asurite>@sol.asu.edu
myaccounts                                             # class QOS, the scripts' default; --account=class_... only if your default account is another course
curl -LsSf https://astral.sh/uv/install.sh | sh
ssh-keygen -t ed25519 -C "$USER@sol" -f ~/.ssh/id_ed25519 -N "" && cat ~/.ssh/id_ed25519.pub   # the repo is private: paste this key at github.com/settings/ssh/new
ssh -T git@github.com                                  # "Hi <you>!" means the key works
mkdir -p /scratch/$USER && cd /scratch/$USER
git clone git@github.com:HectorHernandez1/CSE576-project.git && cd CSE576-project
echo 'export UV_CACHE_DIR=/scratch/$USER/.uv-cache UV_PYTHON_INSTALL_DIR=/scratch/$USER/.uv-python' >> ~/.bashrc && . ~/.bashrc
scripts/grpo/sol_check.sh                              # pre-flight: account, uv, the shared copy, links, imports; prints the next command
. scripts/grpo/sol_env.sh                              # in every login shell before a `uv run` (jobs do it themselves): makes uv run THIS clone's code
sbatch scripts/grpo/sol_train.sbatch --run-name <your row's run> --set key=value    # after claiming the row below
```

## Where things live

- **Code:** this repo, `main`. Each person clones it under their own scratch, `/scratch/<asurite>/CSE576-project`,
  and keeps it on `main` except while a change is on a branch. The Python environment is shared too (`MMRQR_SHARED_VENV`
  in `configs/sol.env`, built once with copied files); jobs use it as is and never sync it.
- **Data, weights, indexes:** one shared copy under Hector's scratch, named in `configs/sol.env` and set up once by
  the first session in [sol.md](sol.md). Nobody else copies or links anything by hand: every job script sources
  `scripts/grpo/sol_env.sh`, which points `HF_HOME` at the shared `hf/` and links `data/stackexchange`,
  `data/mrmr` and `artifacts/{captions,embeddings,index}` from your clone into the shared copy on the first run.
  So joining is: clone, check, `sbatch`; no `uv sync`. Nobody writes into the shared copy; reads refresh its
  90-day purge clock.
- **Runs:** `runs/grpo/<run>/` for GRPO and `runs/vgpo/trl/<run>/` for TRL VGPO in the owner's own scratch
  (checkpoints, 15 GB each for full fine-tuning, `save_total_limit: 3`, plus
  `keep/checkpoint-100` and `-200`, which the job script moves out of the rotation so every 100th checkpoint can be
  scored on MRMR; the dev reward picks the wrong one). Not shared, not in git. After the run is recorded, delete
  `checkpoints/`; keep `merged/` (7 GB) and `keep/` until the run's question is settled. Scratch deletes files
  unread for 90 days anyway.
- **Numbers:** in git. `results/grpo/<run>/` holds the report, curves, examples and every `metrics.json`
  (a few KB each; `.gitignore` keeps them, the rewrites and `run.trec` files stay local). `write_status.py`
  rebuilds the README and `docs/results.md` tables from whatever `results/` a checkout has, so after pulling
  everyone's results the tables are complete on any machine. Two caveats: the README's headline table lists
  only the runs named in `HEADLINE_GRPO_RUNS` in `scripts/eval/write_status.py` (add yours in the results PR;
  `docs/results.md` shows every run), and `STATUS.md`'s running/done list comes from the clone that last ran
  `write_status.py`, so do not worry when it looks stale.

## One run, start to finish

1. **Claim it.** Add a row to the Queue table in [grpo_runs.md](grpo_runs.md): number, run name, your name,
   the hypothesis in one line, the exact `sbatch` command, status `claimed`. Commit that one line straight to
   `main` and push before you submit. The run name is the row's and is never reused; take the next number.
2. **Submit** the command in the row from your clone on a login node. A variant of the Sol config is
   `--run-name <name> --set key=value ...`; a run that needs more is its own yaml, committed, passed with
   `--config`. A `--set` on a *resumed* run is refused unless it only changes `grpo.max_steps`: use a new run name.
   Watch `logs/sol_mmrqr-grpo_<jobid>.log` for what the README says to watch (reward drifting up from
   about -0.1, `reward_std` well above 0, `kl` well below 1, mean completion length coming off the 500-token cap
   within 100 steps). A job that dies or runs into its time limit resubmits itself and continues from the last
   checkpoint (every 50 steps), up to 4 restarts; after that, look at the log before resubmitting by hand.
3. **Score it.** Automatic: a GRPO training job submits `scripts/grpo/sol_eval.sbatch <run>`; a TRL VGPO job submits
   `scripts/vgpo_trl/sol_eval.sbatch <run>`. Both rewrite every MRMR query with the policy; the GRPO wrapper scores
   replace and append mode under the 8B (plus BM25) and replace under the 4B (since Nov 7, 2026; the VGPO wrapper
   still scores replace only). By hand if needed, submit the wrapper matching the run's backend.
4. **Record it.** `git pull` first, then `. scripts/grpo/sol_env.sh && uv run python scripts/eval/write_status.py`
   (CPU, login node is fine; it rebuilds the tables from every `metrics.json` in the checkout, so pull before running
   it, and source `sol_env.sh` so it runs on *your* clone), add a section to
   `grpo_runs.md` in the style of the earlier runs (what changed, what the dev reward did, the MRMR row, what it
   taught us), set the Queue row to `done` with knowledge and design, and commit `results/grpo/<run>/`, the two
   docs and the README tables in one commit: `train: run <n> <name>, <one-line result>`. Push.
5. **Say what you learned** in the team channel in two lines: the number that moved and what you would try next.
   The next claim should follow from it.

Compare against the right baseline: Sol runs (full weights) compare to run 6 `3b_full` (RQR's recipe on full
weights, chosen Oct 25, 2026 after runs 7 and 8 showed the length-shaped variants drift), desktop runs (LoRA) to run 3 `3b_len`. The noise floor is 1 point on knowledge, theorem and negation, 4 on design and traffic; a change
inside it is "no change".

## Code changes

- A change to `mmrqr/`, `scripts/` or `configs/` goes on a branch and a PR; `uv run pytest` green; Hector merges.
  Results-only commits (step 4) go straight to `main`.
- Whoever hits a Sol-specific failure first (OOM, a TRL or vLLM quirk, a wheel) fixes it in the repo with a test
  where one is possible, so the next person does not hit it. Note it in `sol.md`.
- Keep the rules in [development.md](development.md): `configs/*.yaml` are the only place for models, prompts and paths; `train` and
  `rewrite` import `common` only; commits are `<area>: <what changed>`.

## Compute etiquette

- One training job per person at a time; the class QOS enforces it (24 h per job, 2 running jobs, 16 GPU-hours
  running per user, so one 12 h training job and one 3 h eval side by side). Check `squeue --me` before submitting.
- Login nodes are for git, `write_status.py`, `sol_status.sh` and editing; nothing that needs a GPU or hours of CPU.
  They kill heavy processes (the Hugging Face downloader dies at ~1 GB): downloads go in a `salloc` job.
- Since Oct 2026 a job whose GPU sits idle is cancelled; if yours dies early with no error, that is why.
- Priority is fairshare per account (`myfairshare`); five jobs a week is fine, five jobs a day lowers everyone's.

## Who does what (first round)

The Queue in `grpo_runs.md` is the live version; this is the split agreed on Oct 22, 2026.

| person | first run | why it is theirs |
|---|---|---|
| Hector | run 5 `3b_append` on the desktop, then run 6 `3b_full` on Sol | the Sol baseline; proves the Sol path end to end before anyone else submits |
| member 2 | run 10 `3b_full_append`: run 6 with `reward.score=append` | the reward change run 4 asked for, now on full weights |
| member 3 | run 11 `3b_full_s1`: run 6 with `grpo.seed=1` | how much of a 2-point move is seed noise; every later comparison needs this |
| member 4 | the dropped-term penalty in `mmrqr/train/grpo/reward.py` (PR), then run 12 | code first: a term that pays for keeping the question's identifying words; the cheap proxy for the retrieval reward |
| member 5 | the retrieval reward ([retrieval_reward.md](retrieval_reward.md), PR), then run 13 | the reward that ranks the accepted answer among the site's answers; the biggest change and, after runs 4, 7 and 8, the priority |
| Siddharth (branch `7b-run`, Nov 18, 2026) | Queue rows 14 and 36, the 7B with every weight trained on the mixed data | one command, `scripts/grpo/sol_7b.sh` ([sol.md](sol.md) "The 7B run"); two A100s in one process on the class account, 8 h jobs. `--lora` is the one-card fallback |

Members 2 and 3 can submit now: the Sol baseline is run 6 and their commands are one `--set` away from it. Members 4 and 5 start
with the code and a smoke run (`--smoke`), and their runs follow once run 6 has shown the full-weight baseline.
