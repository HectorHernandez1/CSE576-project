#!/usr/bin/env bash
# Copy what MRMR evaluation needs from the desktop to Sol, so scripts/grpo/sol_eval.sbatch can score a policy
# there instead of shipping 7 GB of merged weights back per run. Run from the desktop on the ASU VPN, once:
#   scripts/grpo/sol_pack_eval.sh <user>@sol.asu.edu /scratch/<user>/CSE576-project [/scratch/<user>/hf]
# Sends, per MRMR subset: corpus.jsonl, queries.jsonl, qrels.tsv and only the images the *queries* reference
# (the corpus images, 31 GB for knowledge, are not needed: the indexes are prebuilt and the corpus text is captioned);
# artifacts/captions/ and artifacts/index/ (BM25 + dense indexes for every embedder); and the Hugging Face snapshots
# of Qwen3-Embedding-8B and Qwen3-Embedding-4B into <hf_home>/hub. Roughly 30 GB, most of it the two embedders.
set -euo pipefail
cd "$(dirname "$0")/../.."
host=${1:?usage: sol_pack_eval.sh <user@host> <remote repo dir> [remote HF_HOME]}
remote=${2:?remote repo dir}
hf_home=${3:-/scratch/${host%%@*}/hf}
local_hf=${HF_HOME:-$HOME/.cache/huggingface}

list=$(mktemp)
python3 - "$list" <<'PY'
import json, sys
paths, n = set(), 0
for subset in ("knowledge", "theorem", "negation", "design", "traffic"):
    paths.update(f"{subset}/{f}" for f in ("corpus.jsonl", "queries.jsonl", "qrels.tsv"))
    for line in open(f"data/mrmr/{subset}/queries.jsonl"):
        for im in json.loads(line).get("images", []):
            paths.add(f"{subset}/{im['path']}"); n += 1
open(sys.argv[1], "w").write("\n".join(sorted(paths)) + "\n")
print(f"{n} query images referenced", file=sys.stderr)
PY
echo "== data/mrmr (queries, qrels, corpus text, query images) -> $host:$remote/data/mrmr"
rsync -a --info=progress2 --files-from="$list" data/mrmr/ "$host:$remote/data/mrmr/"
echo "== artifacts/captions and artifacts/index"
rsync -a --info=progress2 artifacts/captions/ "$host:$remote/artifacts/captions/"
rsync -a --info=progress2 artifacts/index/ "$host:$remote/artifacts/index/"
echo "== embedder weights -> $host:$hf_home/hub"
for m in models--Qwen--Qwen3-Embedding-8B models--Qwen--Qwen3-Embedding-4B; do
  rsync -a "$local_hf/hub/$m/refs" "$host:$hf_home/hub/$m/"
  rsync -aL --info=progress2 "$local_hf/hub/$m/snapshots" "$host:$hf_home/hub/$m/"
done
rm -f "$list"
echo "done. On Sol: sbatch scripts/grpo/sol_eval.sbatch <run_name>"
