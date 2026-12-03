#!/usr/bin/env bash
# The five 7B experiments of Nov 29, 2026 (Queue rows 39 to 48, docs/sol.md "Five 7B experiments"): on a Sol login
# node, from your own branch off 7b-hector, one command claims your two Queue rows, queues a 3-step test and queues
# both seeds behind it:
#   git fetch origin && git switch -c 7b-<your name> origin/7b-hector
#   scripts/grpo/sol_7b.sh --exp A --name "Your Name"   # A, B, C, D or E: the letter Hector gave you
#   scripts/grpo/sol_7b.sh status                       # how it is going: paste the output to Hector
#   scripts/grpo/sol_7b.sh --exp A --dry-run            # print the checks and the sbatch commands, submit nothing
# The letter picks the config (configs/grpo_sol_7b_full_se_<tag>.yaml: rows 37 and 38's recipe with one change, 300
# steps) and the job size (100 steps in 4 h a job; A, whose steps are slower, 50 in 5 h). --seed N submits one seed only.
#
# The 7B GRPO run on Sol in one command (Queue row 14, configs/grpo_sol_7b_full_mix.yaml: every weight of the 7B
# trained on StackExchange and E-VQA mixed half and half, 300 steps, two A100s). From the repo root of your clone on a
# Sol login node:
#   git fetch origin && git switch 7b-run && git pull
#   scripts/grpo/sol_7b.sh               # checks, then a 3-step test and the 300-step run queued behind it (seed 0)
#   scripts/grpo/sol_7b.sh status        # queue, step, reward, KL, length, errors: paste the output to Hector
#   scripts/grpo/sol_7b.sh --seed 1      # the second seed; queue it any time, Slurm starts it when seed 0 is done
#   scripts/grpo/sol_7b.sh --dry-run     # print the sbatch commands and the checks, submit nothing
# Options: --time H:MM:SS (default 8:00:00), --no-smoke, --force (submit a run this clone already started),
# --config FILE (another full-weight 7B recipe on the same two cards; its run_name names the run and its 3-step test:
#   scripts/grpo/sol_7b.sh --config configs/grpo_sol_7b_full_se.yaml --steps-per-job 100     # rows 37 and 38),
# --lora (the adapter-only run on one A100, configs/grpo_sol_7b_mix.yaml: the fallback, tested Nov 18, 2026),
# --steps-per-job N (cut the run into jobs of N steps, each ending at a checkpoint and submitting the next; the
# time limit then defaults to 4:00:00, so two runs share the class allowance and both seeds train side by side).
# Hector's run (branch 7b-hector, Nov 21, 2026), both seeds, three jobs of 100 steps each:
#   scripts/grpo/sol_7b.sh --steps-per-job 100 --no-smoke
#   scripts/grpo/sol_7b.sh --steps-per-job 100 --no-smoke --seed 1
# 100 steps are about 3 h: 15 to 19 min to the first step, 115 min of steps, two dev evals of 21 min (measured Nov 21,
# 2026, job 2149727, which also resumed from a checkpoint: 729 tensors, the peaks unchanged at 70.5 and 67.2 GiB).
# What it does: checks the branch, the class account, uv, the shared data and the 7B weights in Hector's scratch
# (configs/sol.env); gives Hector read access to this clone (sol_share.sh), so he can pull the trained policy to the
# 5090 for MRMR scoring; submits the 3-step test (1 h limit) and the training job with --dependency=afterok on it, so
# a failed test cancels the run instead of burning its hours. Every job goes on the CSE 576 class account.
# The training job is two A100s for 8 h, the class QOS's whole per-user allowance (960 GPU-minutes running): nothing
# else of yours runs beside it, and a second seed waits in the queue until the first is done. Measured Nov 21, 2026
# (jobs 2084091 and 2084092, 3 steps at the real settings): 69 s a step, 19 min from job start to the first step,
# peak 70.5 and 67.2 GiB of the two 79 GiB cards. 300 steps are 5.8 h plus six dev evals: the run may need a second
# 8 h job for its last steps. A job resumes from its last checkpoint (every 50 steps) and resubmits itself if it dies
# or runs out of time (sol_train.sbatch), and it does not submit an MRMR evaluation (MMRQR_NO_EVAL=1: scoring is on
# the 5090). The 3-step test of the full-weight run is the run itself cut to 3 steps (the same memory as the real
# thing, which --smoke's larger batch of short rollouts is not); --lora keeps the usual --smoke.
set -euo pipefail
cd "$(dirname "$0")/../.."
cfg=configs/grpo_sol_7b_full_mix.yaml; gpus=2       # every weight, two A100s; --lora: the adapter-only run, one A100
account=class_cse57669240fall2026      # the CSE 576 class account, passed explicitly: a default account may be another course
owner=hehernan                         # gets read access to this clone
branch=7b-hector                       # this branch; Siddharth's is 7b-run
mem=96G                                # job 2149727 reached its 64 GB of RAM (a resume holds the checkpoint on the CPU)
seed=0; dry=0; smoke=1; cmd=submit; limit=""; force=0; per_job=""; exp=""; name=""; seed_set=0; claim=0
self=scripts/grpo/sol_7b.sh; rows=${MMRQR_QUEUE:-docs/grpo_runs.md}     # MMRQR_QUEUE: another Queue file (the tests)
usage() { sed -n '2,22p' "$0" | sed 's/^# \{0,1\}//'; exit 2; }
while (( $# )); do
  case $1 in
    status)     cmd=status ;;
    --seed)     seed=${2:?--seed needs a number}; seed_set=1; shift ;;
    --exp)      exp=${2:?--exp needs a letter, A to E}; shift ;;
    --name)     name=${2:?--name needs your name}; shift ;;
    --lora)     cfg=configs/grpo_sol_7b_mix.yaml; gpus=1 ;;
    --config)   cfg=${2:?--config needs a file}; shift ;;
    --steps-per-job) per_job=${2:?--steps-per-job needs a number}; shift ;;
    --time)     limit=${2:?--time needs H:MM:SS}; shift ;;
    --dry-run)  dry=1 ;;
    --no-smoke) smoke=0 ;;
    --force)    force=1 ;;
    *)          usage ;;
  esac
  shift
done
[[ $seed =~ ^[0-9]+$ ]] || { echo "--seed takes a number" >&2; exit 2; }
# --exp: one of the five single-change experiments. The letter picks the config and the job size; without --seed the
# command runs itself once per seed, and seed 1's submit finds seed 0's 3-step test in the queue and waits for it.
if [[ -n $exp ]]; then
  case $exp in
    # A: 1,024-token rollouts at a batch of 1, slower steps of unmeasured length: jobs of 50 steps with 5 h each, an
    # hour more than 50 steps at twice rows 37 and 38's 94 s; a job that times out before its checkpoint gains nothing
    A|a) tag=cap1024; : "${per_job:=50}"; : "${limit:=5:00:00}" ;;
    B|b) tag=len300 ;;
    C|c) tag=append ;;
    D|d) tag=b04 ;;
    E|e) tag=append_b04 ;;
    *)   echo "--exp takes A, B, C, D or E" >&2; exit 2 ;;
  esac
  cfg=configs/grpo_sol_7b_full_se_$tag.yaml; gpus=2; : "${per_job:=100}"
  if (( ! seed_set )) && [[ $cmd == submit ]]; then
    fwd=(--exp "$exp" --steps-per-job "$per_job")
    [[ -n $name ]] && fwd+=(--name "$name")
    [[ -n $limit ]] && fwd+=(--time "$limit")
    (( dry )) && fwd+=(--dry-run)
    (( force )) && fwd+=(--force)
    (( smoke )) || fwd+=(--no-smoke)
    bash "$self" "${fwd[@]}" --seed 0
    if (( dry )); then bash "$self" "${fwd[@]}" --seed 1 --no-smoke      # a dry run has no queue to find the test in
    else bash "$self" "${fwd[@]}" --seed 1; fi
    exit 0
  fi
fi
[[ -f $cfg ]] || { echo "no config $cfg" >&2; exit 2; }
[[ -z $per_job || $per_job =~ ^[1-9][0-9]*$ ]] || { echo "--steps-per-job takes a number of steps" >&2; exit 2; }
every=$(sed -n 's/^ *save_steps: *\([0-9]*\).*/\1/p' "$cfg")
if [[ -n $per_job ]] && (( per_job % every )); then echo "--steps-per-job must be a multiple of the checkpoint interval ($every steps)" >&2; exit 2; fi
[[ -n $limit ]] || { if [[ -n $per_job ]]; then limit=4:00:00; else limit=8:00:00; fi; }
chunk=(); [[ -n $per_job ]] && chunk=("MMRQR_STEPS_PER_JOB=$per_job")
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
if [[ -n $exp ]]; then   # an experiment runs from the runner's own 7b-* branch (Hector's own may be 7b-hector)
  if [[ $now == 7b-* && ( $USER == "$owner" || ( $now != 7b-hector && $now != 7b-run ) ) ]]; then pass "branch $now"
  else fail "on branch '${now:-?}': make your own branch first: git fetch origin && git switch -c 7b-<your name> origin/7b-hector"; fi
  # The two Queue rows of the experiment are claimed before any job (docs/team.md): --name writes the owner and
  # "claimed" into them, commits and pushes, once; seed 1's submit finds them claimed.
  if grep -q "^| [0-9]* | \`$base\` | open (experiment" "$rows"; then
    if [[ -n $name ]]; then
      claim=1; pass "Queue rows of $base are open: claimed for $name before the jobs go in"
      # the claim is a commit, and a new Sol account has no git name or email (Nov 29, 2026: Hector's own had none)
      if [[ -n $(git config user.name || true) && -n $(git config user.email || true) ]]; then pass "git name and email set"
      else fail "git has no name or email here, and the claim is a commit: git config --global user.name \"Your Name\" && git config --global user.email \"<your GitHub email>\""; fi
    else fail "the Queue rows of $base have no owner yet: add --name \"Your Name\""; fi
  elif grep -q "^| [0-9]* | \`$base\` | " "$rows"; then pass "Queue rows of $base are claimed"
  else fail "no Queue row for $base in $rows: is this branch cut from origin/7b-hector?"; fi
elif [[ $now == "$branch" ]]; then pass "branch $branch"; else fail "on branch '${now:-?}', not $branch: git fetch origin && git switch $branch && git pull"; fi
if command -v sbatch >/dev/null; then pass "sbatch found"; else fail "no sbatch: run this on a Sol login node"; fi
if command -v uv >/dev/null || [[ -x $HOME/.local/bin/uv ]]; then pass "uv installed"; else fail "uv missing: curl -LsSf https://astral.sh/uv/install.sh | sh"; fi
if sacctmgr -nP show assoc user="$USER" format=account 2>/dev/null | grep -qx "$account"; then pass "account $account"
else fail "your user is not on $account (sacctmgr -nP show assoc user=\$USER format=account): tell Hector"; fi
set -a; . configs/sol.env; set +a
w="$MMRQR_SHARED_HF/hub/models--Qwen--Qwen2.5-VL-7B-Instruct"
if compgen -G "$w/snapshots/*/config.json" >/dev/null && compgen -G "$w/snapshots/*/*.safetensors" >/dev/null; then pass "7B weights readable: $w"
else fail "the 7B weights are not in the shared copy ($w): Hector runs scripts/grpo/sol_fetch.sh --7b in his clone"; fi
shared=("$MMRQR_SHARED_HF/hub/models--Qwen--Qwen3-Embedding-0.6B" "$MMRQR_SHARED/data/stackexchange/train.jsonl"
        "$MMRQR_SHARED/data/evqa/train.jsonl" "$MMRQR_SHARED/artifacts/captions" "$MMRQR_SHARED_VENV/bin/python")
# reward targets kept in the shared copy (the five experiments): sol_env.sh links artifacts/reward_targets into the clone
tc=$(sed -n 's/^ *targets_cache: *\([^ ]*\).*/\1/p' "$cfg")
[[ $tc == artifacts/* ]] && shared+=("$MMRQR_SHARED/$tc")
for p in "${shared[@]}"; do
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

sb=(sbatch --parsable --account="$account" -G "a100:$gpus")
(( gpus > 1 )) && sb+=(--mem="$mem")
smoke_cmd=("${sb[@]}" --time=1:00:00 --job-name=mmrqr-smoke scripts/grpo/sol_train.sbatch --config "$cfg")
if (( gpus > 1 )); then smoke_cmd+=(--run-name "${base}_smoke" --set grpo.max_steps=3 grpo.eval_strategy=no)   # the real settings, 3 steps
else smoke_cmd+=(--smoke); fi
train_tail=(scripts/grpo/sol_train.sbatch --config "$cfg" ${extra[@]+"${extra[@]}"})
if (( dry )); then
  echo "== dry run, nothing submitted"
  (( claim )) && echo "would claim the Queue rows of $base for $name: one commit on $now, pushed"
  (( smoke )) && echo "MMRQR_NO_EVAL=1 ${smoke_cmd[*]}"
  echo "MMRQR_NO_EVAL=1 ${chunk[*]+${chunk[*]} }${sb[*]} --time=$limit$( (( smoke )) || [[ -n $wait_for ]] && echo " --dependency=afterok:${wait_for:-<smoke job>} --kill-on-invalid-dep=yes") ${train_tail[*]}"
  exit 0
fi
if (( ! ok )); then echo "fix the FAIL lines first; nothing was submitted."; exit 1; fi

if [[ $USER != "$owner" ]]; then
  echo "== read access for $owner on this clone (he pulls the trained policy from it)"
  bash scripts/grpo/sol_share.sh "$owner" || echo "  sharing failed; the run is submitted anyway, tell Hector"
fi

if (( claim )); then
  echo "== claim the Queue rows of $base ($rows): commit, push"
  WHO=$name BR=$now BASE=$base perl -pi -e \
    's/^(\| \d+ \| `\Q$ENV{BASE}\E(?:_seed1)?` \| )open \(experiment \w\)( \|.*\| )open \|$/$1$ENV{WHO} (Sol, branch `$ENV{BR}`)$2claimed |/' "$rows"
  git commit -q -m "train: experiment $(echo "$exp" | tr a-e A-E) ($base, both seeds) claimed by $name on branch $now" -- "$rows" \
    || { git checkout -q -- "$rows" 2>/dev/null || true      # the rows go back to open: a second try must claim again
         echo "  git commit failed, nothing was submitted and the Queue rows are as they were: fix the git error above, then run this again" >&2; exit 1; }
  git push -q -u origin HEAD || echo "  the push failed (the claim is committed here): run git push -u origin HEAD, and tell Hector"
fi

echo "== submit"
mkdir -p logs
dep=()
[[ -n $wait_for ]] && dep=(--dependency=afterok:"$wait_for" --kill-on-invalid-dep=yes)
if (( smoke )); then
  sid=$(MMRQR_NO_EVAL=1 "${smoke_cmd[@]}"); sid=${sid%%;*}
  echo "  test job $sid (3 steps, log logs/sol_mmrqr-smoke_$sid.log)"
  dep=(--dependency=afterok:"$sid" --kill-on-invalid-dep=yes)
fi
jid=$(env MMRQR_NO_EVAL=1 ${chunk[@]+"${chunk[@]}"} "${sb[@]}" --time="$limit" --comment="mmrqr:$run" ${dep[@]+"${dep[@]}"} "${train_tail[@]}"); jid=${jid%%;*}
[[ -n $per_job ]] && echo "  cut into jobs of $per_job steps: each stops at its checkpoint and submits the next (squeue --me shows it)"
echo "  training job $jid: run $run, $gpus A100 for $limit, log logs/sol_mmrqr-grpo_$jid.log$( (( ${#dep[@]} )) && echo ' (starts after the 3-step test passes)')"
echo
echo "Send Hector the job id(s) above and this path: $(pwd -P)/runs/grpo/$run"
echo "To see how it is going: scripts/grpo/sol_7b.sh status"
