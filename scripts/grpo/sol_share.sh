#!/usr/bin/env bash
# Share this clone on Sol with named teammates only: read and pass-through, never write. Uses POSIX ACLs, so no
# group change and nothing opened to other Sol users. Run from the repo root on a login node:
#   scripts/grpo/sol_share.sh hehernan hjuvale sjain330 ppatra1      # grant
#   scripts/grpo/sol_share.sh --revoke hjuvale                       # take one person's access away
#   scripts/grpo/sol_share.sh --show                                 # who has access now
# Each user gets pass-through (x) on every folder from the clone's parent up to /scratch/$USER: they can reach the
# clone by its path but cannot list those folders. Inside the clone they get read on files and enter on folders (rX), recursively, plus a
# default ACL on every folder so files written later (new runs, logs) are readable too. Your own and your group's
# permissions are left as they are; to keep your group out as well: chmod -R g-rwx on the clone (docs/sol.md).
set -euo pipefail
repo=$(pwd -P)
parent=$(dirname "$repo")
[[ -f "$repo/CLAUDE.md" && -d "$repo/scripts/grpo" ]] || { echo "run from the repo root" >&2; exit 2; }
# Every folder between the clone and your scratch root needs pass-through, not just the nearest one (a clone at
# /scratch/$USER/projects/CSE576-project needs it on projects/ too). Folders above /scratch/$USER belong to the system.
top=$(cd "/scratch/$USER" 2>/dev/null && pwd -P || echo "$parent")
[[ "$parent" == "$top" || "$parent" == "$top"/* ]] || top=$parent   # a clone outside your scratch: its parent only
parents=()
d=$parent
while :; do
  parents+=("$d")
  [[ "$d" == "$top" || "$d" == "/" ]] && break
  d=$(dirname "$d")
done

show() {
  for p in "${parents[@]}" "$repo"; do
    echo "$p:"
    getfacl -p "$p" 2>/dev/null | grep '^user:[^:]' | sed 's/^/  /' || echo "  (no named users)"
  done
}

case "${1:-}" in
  --show) show; exit 0 ;;
  --revoke) shift; mode=revoke ;;
  "") echo "usage: $0 [--revoke | --show] user..." >&2; exit 2 ;;
  *) mode=grant ;;
esac
[[ $# -gt 0 ]] || { echo "no users given" >&2; exit 2; }

# ACLs must be settable on this filesystem; test on a throwaway file first.
probe="$parent/.acl_probe_$$"
touch "$probe"
if ! setfacl -m "u:$USER:r" "$probe" 2>/dev/null; then
  rm -f "$probe"; echo "this filesystem does not accept ACLs; ask Research Computing for a team group instead" >&2; exit 1
fi
rm -f "$probe"

for u in "$@"; do
  id "$u" >/dev/null 2>&1 || { echo "skip $u: no such user on Sol" >&2; continue; }
  if [[ $mode == grant ]]; then
    for p in "${parents[@]}"; do setfacl -m "u:$u:x" "$p"; done           # pass through, no listing
    setfacl -R -m "u:$u:rX" "$repo"                                        # read files, enter folders
    find "$repo" -type d -exec setfacl -d -m "u:$u:rX" {} +                # files created later inherit it
    echo "granted $u: pass-through on ${parents[*]}, read on $repo"
  else
    for p in "${parents[@]}"; do setfacl -x "u:$u" "$p" 2>/dev/null || true; done
    setfacl -R -x "u:$u" "$repo" 2>/dev/null || true
    find "$repo" -type d -exec setfacl -d -x "u:$u" {} + 2>/dev/null || true
    echo "revoked $u"
  fi
done
echo "now:"; show
