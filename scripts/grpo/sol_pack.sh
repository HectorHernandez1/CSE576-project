#!/usr/bin/env bash
# Copy what a GRPO run needs from the desktop to Sol (nothing is downloaded there: the image host rate-limits, and
# the job runs offline). Run it from the desktop while on the ASU VPN; sol.asu.edu resolves only there.
#   scripts/grpo/sol_pack.sh [--no-weights] <user>@sol.asu.edu /scratch/<user>/CSE576-project [/scratch/<user>/hf]
# Sends: data/stackexchange/{train,dev}.jsonl + the images they reference (not the unused ones from early builds),
# artifacts/captions/, and (without --no-weights) the HF snapshots of the policy and the reward embedder into
# <hf_home>/hub. --no-weights when scripts/grpo/sol_fetch.sh already downloaded the weights on Sol.
# Measured Oct 12, 2026: 103,472 images / 9.7 GB, jsonl 175 MB, captions 94 MB, weights 7.1 GB + 1.2 GB.
set -euo pipefail
cd "$(dirname "$0")/../.."
weights=1; [[ ${1:-} == --no-weights ]] && { weights=0; shift; }
host=${1:?usage: sol_pack.sh [--no-weights] <user@host> <remote repo dir> [remote HF_HOME]}
remote=${2:?remote repo dir}
hf_home=${3:-/scratch/${host%%@*}/hf}
local_hf=${HF_HOME:-$HOME/.cache/huggingface}

list=$(mktemp)
python3 - "$list" <<'PY'
import json, sys
paths = {"train.jsonl", "dev.jsonl"}
for split in ("train", "dev"):
    for line in open(f"data/stackexchange/{split}.jsonl"):
        paths.update(im["path"] for im in json.loads(line)["images"])
open(sys.argv[1], "w").write("\n".join(sorted(paths)) + "\n")
print(f"{len(paths) - 2} images referenced", file=sys.stderr)
PY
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
