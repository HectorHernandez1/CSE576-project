#!/usr/bin/env bash
# One screen of Sol status for this project: your queue, your fairshare, and for every GRPO training log the step,
# the last 25 steps' mean reward / KL / length, the latest dev eval and any error. Run on a login node:
#   scripts/grpo/sol_status.sh            # every mmrqr-grpo log under logs/
#   scripts/grpo/sol_status.sh 66510556   # one job
cd "$(dirname "$0")/../.."
echo "== queue ($(date '+%F %H:%M'))"
squeue --me -o "%.10i %.14j %.3t %.11M %.12L %R"
echo "== fairshare"
myfairshare 2>/dev/null | tail -n +1
echo "== training runs"
if [[ $# -gt 0 ]]; then logs=(); for j in "$@"; do logs+=(logs/sol_mmrqr-grpo_"$j".log); done; else logs=(logs/sol_mmrqr-grpo_*.log); fi
for log in "${logs[@]}"; do
  [[ -f $log ]] || continue
  python3 - "$log" <<'PY'
import re, sys, os
log = sys.argv[1]; txt = open(log, errors="replace").read()
job = re.search(r"grpo_(\d+)\.log", log).group(1)
run = (re.search(r"^run=(\S+)", txt, re.M) or re.search(r"run (\S+) ->", txt))
run = run.group(1) if run else "?"
rows = [dict(re.findall(r"'([^']+)': '([^']*)'", m)) for m in re.findall(r"\{'loss'[^}]*\}", txt)]
rows = [r for r in rows if "reward" in r]
errs = len(re.findall(r"Traceback|OutOfMemoryError|CANCELLED|Killed", txt))
done = "merged policy:" in txt
line = f"job {job} {run}: step {len(rows)}"
if rows:
    w = rows[-25:]
    mean = lambda k: sum(float(r[k]) for r in w) / len(w)
    line += (f" | last {len(w)}: reward {mean('reward'):+.3f} std {mean('reward_std'):.3f} kl {mean('kl'):.4f}"
             f" len {mean('completions/mean_length'):.0f} clipped {mean('completions/clipped_ratio'):.2f}")
ev = [dict(re.findall(r"'([^']+)': '([^']*)'", m)) for m in re.findall(r"\{'eval_[^}]*\}", txt)]
ev = [e for e in ev if "eval_reward" in e]
if ev:
    e = ev[-1]
    line += f" | dev eval #{len(ev)}: reward {float(e['eval_reward']):+.3f} len {float(e.get('eval_completions/mean_length', 0)):.0f}"
if errs: line += f" | ERRORS: {errs}"
if done: line += " | FINISHED (merged policy written)"
print(line)
PY
done
