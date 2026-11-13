# Building the E-VQA training set on Sol (Nov 3, 2026)

What gets built and why: `review/suggestion.md` and `docs/training_set.md` ("E-VQA training set"). The code is
`scripts/train/03_build_evqa.py`, `mmrqr/train/evqa.py` and the `evqa_data` section of `configs/index.yaml`.
The result lands in `data/evqa/` of your clone: `train.jsonl` (~7k questions), `dev.jsonl` (256), `images/`.

The smoke ran clean on Sol on Nov 4, 2026 (300 + 32 questions, every image fetched, 49 MB/s from the landmarks tar).
General Sol habits learned while doing this (git auth, sourcing `sol_env.sh`, `salloc` and fairshare, `; exit`,
`tmux`, checking whether a silent job is moving) are in `docs/sol.md`, "A teammate's own clone".

Start inside `tmux` on the login node (`tmux new -s evqa`) so a dropped VPN does not kill the job. End each run
with `; exit` (`uv run ... pool; exit`) so the node is released when the work is done: an open `salloc` costs
fairshare even when idle. The landmarks tar prints `GB streamed, MB/s` every 256 MB; if those lines stop for
several minutes, Ctrl+C and rerun (fetched images are reused).

## Four catches

1. **The code must be on GitHub first.** Push branch `training-data` before cloning on Sol.
2. **The captioner would write into Hector's caption cache.** `scripts/grpo/sol_env.sh` turns `artifacts/captions`
   into a symlink to Hector's shared copy, which is read-only for everyone else, so captioning fails with a
   permission error. Fix: give your clone its own copy *before* sourcing `sol_env.sh`. It only creates the link when
   the folder is missing. The copy keeps the MRMR captions; the E-VQA captions are added next to them.
3. **Never download on the login node.** It kills large downloads (exit 137, `docs/sol.md`). Every step below runs
   inside `salloc`. `scripts/launch.sh` is the desktop's systemd wrapper and does not apply on Sol.
4. **Scratch deletes files not opened for 90 days.** Fine for a build you train on soon.

## Steps

```bash
# 0. VPN on the laptop (Cisco, sslvpn.asu.edu/2fa), then
ssh <asurite>@sol.asu.edu

# 1. clone the branch into scratch (first time on Sol: install uv and add an SSH key to GitHub, docs/sol.md step 2)
mkdir -p /scratch/$USER && cd /scratch/$USER
git clone -b training-data git@github.com:HectorHernandez1/CSE576-project.git && cd CSE576-project
# already cloned: cd /scratch/$USER/CSE576-project && git fetch && git checkout training-data && git pull

# 2. your own caption cache (catch 2), then the clone check
mkdir -p artifacts/captions && cp -r /scratch/hehernan/CSE576-project/artifacts/captions/* artifacts/captions/
ls -la artifacts/ | grep captions          # must be a directory, not a "->" symlink
scripts/grpo/sol_check.sh

# 3. pool + images: CPU job with network. ~3 GB from the iNaturalist zip, a 2.8 GB stream of the landmarks tar
salloc -p public -q class -c 8 --mem=32G -t 0-6
. scripts/grpo/sol_env.sh
uv run python scripts/train/03_build_evqa.py pool --pool-train 300 --pool-dev 32   # smoke: read the output first
uv run python scripts/train/03_build_evqa.py pool                                  # full; if it dies, rerun: it resumes
exit

# 4. caption the pool, then rank and sample: GPU job
salloc -p public -q class -G a100:1 -c 8 --mem=64G -t 0-6
. scripts/grpo/sol_env.sh
ls -la artifacts/ | grep captions          # still a directory?
uv run python scripts/grpo/01_caption_train_images.py --data-dir data/evqa --files pool_train.jsonl pool_dev.jsonl
uv run python scripts/train/03_build_evqa.py sample
exit
```

The smoke writes a small `pool_*.jsonl` that the full run overwrites. Its images stay in `images/`, and that's harmless.

## What to check when it is done

- `sample` prints a table of rank bins (wanted / available / taken). A bin with `taken` below `wanted` means the
  20k pool had too few questions at those ranks. Raise `evqa_data.pool_train` and rerun `pool`, caption and `sample`.
  Only the new candidates are fetched and captioned.
- `data/evqa/build_summary.json` holds the gold-rank statistics (median rank, R@10, R@200) for the paper.
- `wc -l data/evqa/train.jsonl data/evqa/dev.jsonl` should be ~7,000 and 256.

## Guesses to confirm

- **Job times.** Captioning ~20k images is the slow step, likely a few hours on an A100. Rerun the captioner if
  `salloc` runs out; it skips what is already cached.
- **Interaction with `sol_env.sh`.** The script should leave the copied `artifacts/captions` alone. If it doesn't,
  the other route is to ask Hector to run step 4's captioner from his clone.

## Then

Train with `--set paths.train_data=data/evqa`. The comparison is run 6's recipe at equal steps on StackExchange and on
E-VQA, two seeds each. Claim the rows in the Queue table of `docs/grpo_runs.md` first.
