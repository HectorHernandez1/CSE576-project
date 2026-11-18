#!/usr/bin/env bash
# The 7B GRPO run on Sol in one command (Queue row 14, configs/grpo_sol_7b_mix.yaml: the 7B with a LoRA on StackExchange
# and E-VQA mixed half and half, 300 steps). From the repo root of your clone on a Sol login node:
#   git fetch origin && git switch 7b-run && git pull
#   scripts/grpo/sol_7b.sh               # checks, then a 3-step smoke and the 300-step run queued behind it (seed 0)
#   scripts/grpo/sol_7b.sh status        # queue, step, reward, KL, length, errors: paste the output to Hector
#   scripts/grpo/sol_7b.sh --seed 1      # the second seed; it can run beside seed 0 (run it after the first command)
#   scripts/grpo/sol_7b.sh --dry-run     # print the sbatch commands and the checks, submit nothing
# Options: --time H:MM:SS (default 8:00:00), --no-smoke, --force (submit a run this clone already started).
# What it does: checks the branch, the class account, uv, the shared data and the 7B weights in Hector's scratch
# (configs/sol.env); gives Hector read access to this clone (sol_share.sh), so he can pull the trained policy to the
# 5090 for MRMR scoring; submits the smoke (1 h limit) and the training job with --dependency=afterok on it, so a
# failed smoke cancels the run instead of burning its hours. Every job goes on the CSE 576 class account. The
# training job is one A100 for 8 h: a 2-step test at the real settings (Nov 18, 2026, job 1920771) took 52 s a step
# and peaked near 49 GB of the card's 80, so 300 steps and their six dev evals need about 6 h. Two 8 h jobs are the
# class QOS's whole per-user allowance (960 GPU-minutes running), so both seeds fit side by side and nothing else of
# yours runs beside them. A job resumes from its last checkpoint and resubmits itself if it dies or runs out of time
# (sol_train.sbatch), and it does not submit an MRMR evaluation (MMRQR_NO_EVAL=1: scoring is on the 5090).
set -euo pipefail
cd "$(dirname "$0")/../.."
cfg=configs/grpo_sol_7b_mix.yaml
account=class_cse57669240fall2026      # the CSE 576 class account, passed explicitly: a default account may be another course
owner=hehernan                         # gets read access to this clone
branch=7b-run
seed=0; dry=0; smoke=1; cmd=submit; limit=8:00:00; force=0
usage() { sed -n '2,10p' "$0" | sed 's/^# \{0,1\}//'; exit 2; }
while (( $# )); do
  case $1 in
    status)     cmd=status ;;
    --seed)     seed=${2:?--seed needs a number}; shift ;;
    --time)     limit=${2:?--time needs H:MM:SS}; shift ;;
    --dry-run)  dry=1 ;;
    --no-smoke) smoke=0 ;;
    --force)    force=1 ;;
    *)          usage ;;
  esac
  shift
done
[[ $seed =~ ^[0-9]+$ ]] || { echo "--seed takes a number" >&2; exit 2; }
base=$(sed -n 's/^run_name: *//p' "$cfg")
run=$base; extra=()
if (( seed != 0 )); then run="${base}_seed$seed"; extra=(--run-name "$run" --set "grpo.seed=$seed"); fi

if [[ $cmd == status ]]; then
  scripts/grpo/sol_status.sh
  log=$(ls -t logs/sol_mmrqr-*.log 2>/dev/null | head -1 || true)
  if [[ -n $log ]]; then echo "== last lines of $log"; tail -n 15 "$log"; fi
  exit 0
fi

ok=1; pass() { echo "  ok   $1"; }; fail() { echo "  FAIL $1"; ok=0; }
echo "== checks"
now=$(git branch --show-current 2>/dev/null || true)
if [[ $now == "$branch" ]]; then pass "branch $branch"; else fail "on branch '${now:-?}', not $branch: git fetch origin && git switch $branch && git pull"; fi
if command -v sbatch >/dev/null; then pass "sbatch found"; else fail "no sbatch: run this on a Sol login node"; fi
if command -v uv >/dev/null || [[ -x $HOME/.local/bin/uv ]]; then pass "uv installed"; else fail "uv missing: curl -LsSf https://astral.sh/uv/install.sh | sh"; fi
if sacctmgr -nP show assoc user="$USER" format=account 2>/dev/null | grep -qx "$account"; then pass "account $account"
else fail "your user is not on $account (sacctmgr -nP show assoc user=\$USER format=account): tell Hector"; fi
set -a; . configs/sol.env; set +a
w="$MMRQR_SHARED_HF/hub/models--Qwen--Qwen2.5-VL-7B-Instruct"
if compgen -G "$w/snapshots/*/config.json" >/dev/null && compgen -G "$w/snapshots/*/*.safetensors" >/dev/null; then pass "7B weights readable: $w"
else fail "the 7B weights are not in the shared copy ($w): Hector runs scripts/grpo/sol_fetch.sh --7b in his clone"; fi
for p in "$MMRQR_SHARED_HF/hub/models--Qwen--Qwen3-Embedding-0.6B" "$MMRQR_SHARED/data/stackexchange/train.jsonl" \
         "$MMRQR_SHARED/data/evqa/train.jsonl" "$MMRQR_SHARED/artifacts/captions" "$MMRQR_SHARED_VENV/bin/python"; do
  if [[ -r $p ]]; then pass "readable: $p"; else fail "cannot read $p: tell Hector"; fi
done
if [[ -d runs/grpo/$run/merged ]]; then fail "runs/grpo/$run/merged exists: this run is finished (the second seed: --seed 1)"; fi
# One job per run: the submit below tags the job with the run's name (squeue %k), and a run this clone has started
# leaves runs/grpo/<run>/ behind. A job that died for good (its log says "not resubmitting"): --force.
if queued=$(squeue --me -h -o "%i %T %k" 2>/dev/null | grep -E " mmrqr:$run\$"); then
  fail "run $run is already in the queue: $(echo "$queued" | tr '\n' ';')"
elif [[ -d runs/grpo/$run && ! -d runs/grpo/$run/merged ]] && (( ! force )); then
  fail "runs/grpo/$run exists: this clone already started the run (scripts/grpo/sol_7b.sh status); if its job is gone for good, add --force"
fi
wait_for=""                        # a smoke already in the queue (the other seed's submit): this run waits for it too
if (( smoke )) && [[ -d runs/grpo/${base}_smoke/merged ]]; then smoke=0; pass "the smoke run passed before (runs/grpo/${base}_smoke/merged): not repeated"
elif (( smoke )) && wait_for=$(squeue --me -h -n mmrqr-smoke -o %i 2>/dev/null | head -1) && [[ -n $wait_for ]]; then
  smoke=0; pass "smoke job $wait_for is in the queue: this run starts after it passes"
fi

sb=(sbatch --parsable --account="$account")
smoke_cmd=("${sb[@]}" --time=1:00:00 --job-name=mmrqr-smoke scripts/grpo/sol_train.sbatch --config "$cfg" --smoke)
train_tail=(scripts/grpo/sol_train.sbatch --config "$cfg" ${extra[@]+"${extra[@]}"})
if (( dry )); then
  echo "== dry run, nothing submitted"
  (( smoke )) && echo "${smoke_cmd[*]}"
  echo "MMRQR_NO_EVAL=1 ${sb[*]} --time=$limit$( (( smoke )) || [[ -n $wait_for ]] && echo " --dependency=afterok:${wait_for:-<smoke job>} --kill-on-invalid-dep=yes") ${train_tail[*]}"
  exit 0
fi
if (( ! ok )); then echo "fix the FAIL lines first; nothing was submitted."; exit 1; fi

if [[ $USER != "$owner" ]]; then
  echo "== read access for $owner on this clone (he pulls the trained policy from it)"
  scripts/grpo/sol_share.sh "$owner" || echo "  sharing failed; the run is submitted anyway, tell Hector"
fi

echo "== submit"
mkdir -p logs
dep=()
[[ -n $wait_for ]] && dep=(--dependency=afterok:"$wait_for" --kill-on-invalid-dep=yes)
if (( smoke )); then
  sid=$("${smoke_cmd[@]}"); sid=${sid%%;*}
  echo "  smoke job $sid (3 steps, log logs/sol_mmrqr-smoke_$sid.log)"
  dep=(--dependency=afterok:"$sid" --kill-on-invalid-dep=yes)
fi
jid=$(MMRQR_NO_EVAL=1 "${sb[@]}" --time="$limit" --comment="mmrqr:$run" ${dep[@]+"${dep[@]}"} "${train_tail[@]}"); jid=${jid%%;*}
echo "  training job $jid: run $run, $limit, log logs/sol_mmrqr-grpo_$jid.log$( (( ${#dep[@]} )) && echo ' (starts after the smoke passes)')"
echo
echo "Send Hector the job id(s) above and this path: $(pwd -P)/runs/grpo/$run"
echo "To see how it is going: scripts/grpo/sol_7b.sh status"
