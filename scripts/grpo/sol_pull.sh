#!/usr/bin/env bash
# Bring a finished Sol run's merged policy to the desktop, through the laptop (the desktop cannot join the VPN):
# one tar stream Sol -> laptop -> desktop, nothing stored on the laptop. The desktop can then score it on MRMR with
# scripts/grpo/03_eval_policy.sh <run> while Sol's queue is slow, and its results/grpo/<run>/ are committed as usual.
#   scripts/grpo/sol_pull.sh <run_name> <asurite>@sol.asu.edu /scratch/<asurite>/CSE576-project <user>@<desktop>:/path/to/CSE576-project
# A merged full-fine-tune policy is ~14 GB (fp32); 20 to 40 min at the speeds seen Oct 2026. Also brings
# runs/grpo/<run>/config.resolved.json, checkpoints/completions and the last checkpoint's trainer_state.json (small) so
# the run report (04_report_run.py: log history + completions) can be rendered there.
set -euo pipefail
run=${1:?usage: sol_pull.sh <run_name> <user@sol.asu.edu> <remote repo dir> <user@desktop:/repo>}
sol=${2:?user@sol.asu.edu}
remote=${3:?remote repo dir}
dst=${4:?user@desktop:/repo}
dst_host=${dst%%:*}; dst_repo=${dst#*:}

ssh "$sol" "test -d '$remote/runs/grpo/$run/merged'" || { echo "no merged policy at $sol:$remote/runs/grpo/$run/merged"; exit 1; }
echo "== $sol:$remote/runs/grpo/$run/{merged,config.resolved.json,checkpoints/completions,checkpoints/checkpoint-*/trainer_state.json} -> $dst_host:$dst_repo/runs/grpo/$run"
ssh "$sol" "cd '$remote/runs/grpo/$run' && tar -cf - merged config.resolved.json \$( [ -d checkpoints/completions ] && echo checkpoints/completions ) \$(ls -d checkpoints/checkpoint-*/trainer_state.json 2>/dev/null | sort -V | tail -n 1)" \
  | ssh "$dst_host" "mkdir -p '$dst_repo/runs/grpo/$run' && tar -xf - -C '$dst_repo/runs/grpo/$run'"
ssh "$dst_host" "du -sh '$dst_repo/runs/grpo/$run/merged'"
echo "done. On the desktop: scripts/launch.sh eval_$run scripts/grpo/03_eval_policy.sh $run"
