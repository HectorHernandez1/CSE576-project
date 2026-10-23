#!/usr/bin/env bash
# Copy what a GRPO run needs from the desktop to Sol (nothing is downloaded there: the image host rate-limits, and
# the job runs offline). Run it from the desktop while on the ASU VPN; sol.asu.edu resolves only there.
#   scripts/grpo/sol_pack.sh [--no-weights] <user>@sol.asu.edu /scratch/<user>/CSE576-project [/scratch/<user>/hf]
# Sends: data/stackexchange/{train,dev}.jsonl + the images they reference (not the unused ones from early builds),
# artifacts/captions/, and (without --no-weights) the HF snapshots of the policy and the reward embedder into
# <hf_home>/hub. --no-weights when scripts/grpo/sol_fetch.sh already downloaded the weights on Sol.
# Measured Oct 12, 2026: 103,472 images / 9.7 GB, jsonl 175 MB, captions 94 MB, weights 7.1 GB + 1.2 GB.
#
# From the laptop, when the desktop cannot join the VPN (Oct 2026: the Linux desktop cannot):
#   scripts/grpo/sol_pack.sh --via <user>@<desktop>:/path/to/CSE576-project <user>@sol.asu.edu /scratch/<user>/CSE576-project
# streams desktop -> laptop -> Sol as one tar stream per directory; nothing is stored on the laptop, and one stream
# avoids the per-file cost of 103k small files over rsync. Weights are not sent in this mode (sol_fetch.sh on Sol).
# Needs the laptop to reach the desktop while the VPN is up (ping it first; a full-tunnel VPN cuts off the LAN).
# No resume: a broken stream is rerun from the start (~10 GB).
set -euo pipefail
cd "$(dirname "$0")/../.."
weights=1; via=""
while [[ ${1:-} == --* ]]; do
  case $1 in
    --no-weights) weights=0; shift ;;
    --via) via=$2; shift 2 ;;
    *) echo "unknown flag $1"; exit 2 ;;
  esac
done
host=${1:?usage: sol_pack.sh [--no-weights] [--via user@desktop:/repo] <user@host> <remote repo dir> [remote HF_HOME]}
remote=${2:?remote repo dir}
hf_home=${3:-/scratch/${host%%@*}/hf}
local_hf=${HF_HOME:-$HOME/.cache/huggingface}

# the files a run reads: the two jsonl files and only the images they reference (run in the repo root; prints the list)
list_py='
import json, sys
paths = {"train.jsonl", "dev.jsonl"}
for split in ("train", "dev"):
    for line in open(f"data/stackexchange/{split}.jsonl"):
        paths.update(im["path"] for im in json.loads(line)["images"])
sys.stdout.write("\n".join(sorted(paths)) + "\n")
print(f"{len(paths) - 2} images referenced", file=sys.stderr)
'

if [[ -n $via ]]; then
  via_host=${via%%:*}; via_repo=${via#*:}
  list=$(mktemp)
  ssh "$via_host" "cd '$via_repo' && python3 -c '$list_py'" > "$list"
  echo "== $via_host:$via_repo/data/stackexchange -> (laptop) -> $host:$remote/data/stackexchange"
  ssh "$via_host" "cd '$via_repo/data/stackexchange' && tar -cf - -T -" < "$list" \
    | ssh "$host" "mkdir -p '$remote/data/stackexchange' && tar -xf - -C '$remote/data/stackexchange'"
  echo "== artifacts/captions"
  ssh "$via_host" "cd '$via_repo/artifacts' && tar -cf - captions" \
    | ssh "$host" "mkdir -p '$remote/artifacts' && tar -xf - -C '$remote/artifacts'"
  rm -f "$list"
  echo "done. Weights: scripts/grpo/sol_fetch.sh on Sol. Then: sbatch scripts/grpo/sol_train.sbatch"
  exit 0
fi

list=$(mktemp)
python3 -c "$list_py" > "$list"
echo "== data/stackexchange -> $host:$remote/data/stackexchange"
rsync -a --info=progress2 --files-from="$list" data/stackexchange/ "$host:$remote/data/stackexchange/"
echo "== artifacts/captions"
rsync -a --info=progress2 artifacts/captions/ "$host:$remote/artifacts/captions/"
if (( weights )); then
  echo "== model weights -> $host:$hf_home/hub"
  for m in models--Qwen--Qwen2.5-VL-3B-Instruct models--Qwen--Qwen3-Embedding-0.6B; do
    # refs/ resolves the model name offline; snapshots/ is copied with -L so the symlinks into blobs/ become files
    rsync -a "$local_hf/hub/$m/refs" "$host:$hf_home/hub/$m/"
    rsync -aL --info=progress2 "$local_hf/hub/$m/snapshots" "$host:$hf_home/hub/$m/"
  done
fi
rm -f "$list"
echo "done. On Sol: export HF_HOME=$hf_home HF_HUB_OFFLINE=1; uv sync --extra train; uv run pytest; sbatch scripts/grpo/sol_train.sbatch"
