#!/usr/bin/env bash
# Stream the training set from the desktop to Sol through the laptop. The Linux desktop cannot join the ASU VPN, so
# this runs on the laptop, which can: one tar stream per directory, desktop -> laptop -> Sol, nothing stored on the
# laptop (one stream also avoids the per-file cost of 103k small files over rsync). Weights come from
# scripts/grpo/sol_fetch.sh on Sol, not from here.
#   scripts/grpo/sol_pack.sh <user>@<desktop>:/path/to/CSE576-project <asurite>@sol.asu.edu /scratch/<asurite>/CSE576-project
# Sends data/stackexchange/{train,dev}.jsonl + only the images they reference (103,472 / 9.7 GB on Oct 12, 2026; the
# desktop's images folder holds 13 GB because early uncapped builds left unused files) and artifacts/captions/ (94 MB).
# The laptop must reach the desktop while the VPN is up: ping it first (a full-tunnel VPN cuts off the LAN).
# No resume: a broken stream is rerun from the start.
set -euo pipefail
src=${1:?usage: sol_pack.sh <user@desktop:/repo> <user@sol.asu.edu> <remote repo dir>}
host=${2:?user@sol.asu.edu}
remote=${3:?remote repo dir}
src_host=${src%%:*}; src_repo=${src#*:}

# the files a run reads, listed on the desktop: the two jsonl files and the images they reference
list_py='
import json, sys
paths = {"train.jsonl", "dev.jsonl"}
for split in ("train", "dev"):
    for line in open(f"data/stackexchange/{split}.jsonl"):
        paths.update(im["path"] for im in json.loads(line)["images"])
sys.stdout.write("\n".join(sorted(paths)) + "\n")
print(f"{len(paths) - 2} images referenced", file=sys.stderr)
'
list=$(mktemp)
ssh "$src_host" "cd '$src_repo' && python3 -c '$list_py'" > "$list"

echo "== $src_host:$src_repo/data/stackexchange -> $host:$remote/data/stackexchange"
ssh "$src_host" "cd '$src_repo/data/stackexchange' && tar -cf - -T -" < "$list" \
  | ssh "$host" "mkdir -p '$remote/data/stackexchange' && tar -xf - -C '$remote/data/stackexchange'"
echo "== artifacts/captions"
ssh "$src_host" "cd '$src_repo/artifacts' && tar -cf - captions" \
  | ssh "$host" "mkdir -p '$remote/artifacts' && tar -xf - -C '$remote/artifacts'"
rm -f "$list"
echo "done. On Sol: sbatch scripts/grpo/sol_train.sbatch"
