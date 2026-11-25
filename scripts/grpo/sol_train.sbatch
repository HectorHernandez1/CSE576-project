#!/usr/bin/env bash
# GRPO on ASU Sol. From the repo root on Sol:
#   sbatch scripts/grpo/sol_train.sbatch                       # configs/grpo_sol.yaml, run_name 3b_full
#   sbatch scripts/grpo/sol_train.sbatch --run-name 3b_full_s1 --set grpo.seed=1      # a variant of the base config
#   sbatch scripts/grpo/sol_train.sbatch --config configs/my_run.yaml                  # or a full config of its own
#   sbatch -G a100:2 -t 7:00:00 scripts/grpo/sol_train.sbatch --run-name 3b_full_r8b \
#       --set reward.embedder=Qwen/Qwen3-Embedding-8B reward.device=cuda:1 ...      # a big reward embedder on a second card
# Resumes from the run's last checkpoint when one exists (configs/grpo_sol.yaml saves one every 50 steps, keeps 3),
# and resubmits itself when it dies or runs into its time limit (up to 4 restarts), so a failed job costs at most
# the steps since the last checkpoint, never the run. The mentor's rule: never start from the beginning.
# A clean finish submits the run's MRMR evaluation (sol_eval.sbatch); MMRQR_NO_EVAL=1 in the environment skips that.
# A run longer than one job may take (the class QOS caps a user at 960 GPU-minutes running: two cards for 8 h) is cut
# at checkpoints with MMRQR_STEPS_PER_JOB=N in the environment: each job trains N steps past the checkpoint it
# started from, stops right after that checkpoint and its dev eval, and submits the next job. No step is trained
# twice, and the jobs can be short enough for two runs to share the allowance (two cards for 4 h each).
# Claim the run in docs/grpo_runs.md ("Queue") before submitting; docs/team.md has the team workflow.
# Before the first submit: docs/sol.md "First session" (uv sync, sol_fetch.sh for the weights, sol_pack.sh for the data).
#
#SBATCH --job-name=mmrqr-grpo
#SBATCH --partition=public           # the only partition that takes the class QOS (htc and lightwork do not)
#SBATCH --qos=class                  # our accounts are course accounts: 24 h per job, 2 running jobs, 960 GPU-minutes running per user
#                                    # the default account is the CSE 576 class account; if yours differs: sbatch --account=class_... 
#SBATCH -G a100:1                    # one 80 GB A100 (`a100` is the 80 GB card since May 2026; `a100.40gb` is the 40 GB one)
#SBATCH --nodes=1                    # one process: with -G a100:2 Slurm otherwise hands out one card on each of two nodes
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00              # the 5090 LoRA run took ~3.5 h for 300 steps; full FT on an A100 is slower
#SBATCH --output=logs/sol_%x_%j.log
#SBATCH --signal=B:USR1@600          # 10 min before the time limit, so the job can resubmit itself (see below)
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}"
args=("$@"); nargs=$#

. scripts/grpo/sol_env.sh                            # env + links to the shared data copy (configs/sol.env)
# No cuda module: the wheels in uv.lock carry their CUDA 13 libraries and Sol's driver (CUDA 13.4) runs them.

cfg=configs/grpo_sol.yaml
for ((i = 1; i <= $#; i++)); do [[ ${!i} == --config ]] && j=$((i + 1)) && cfg=${!j}; done
run=$(uv run python -c "import sys,yaml; print(yaml.safe_load(open('$cfg'))['run_name'])")
named=0; smoke=0
for ((i = 1; i <= $#; i++)); do
  case ${!i} in
    --run-name)   j=$((i + 1)); run=${!j}; named=1 ;;
    --run-name=*) run=${!i#--run-name=}; named=1 ;;
    --smoke)      smoke=1 ;;
  esac
done
(( smoke && ! named )) && run="${run}_smoke"      # 02_train.py appends _smoke the same way
if [[ -d runs/grpo/$run/merged && -z ${MMRQR_FORCE:-} ]]; then
  echo "runs/grpo/$run/merged exists: the run is finished. New run: --run-name; redo it anyway: MMRQR_FORCE=1 sbatch ..."; exit 0
fi
resume=()
if ls "runs/grpo/$run/checkpoints/checkpoint-"* >/dev/null 2>&1; then resume=(--resume); fi
# the submitter's account, time limit and job name carry over to the jobs this one submits (a teammate whose default
# account is another course would otherwise lose the run after its first job)
own=(--account="${SLURM_JOB_ACCOUNT:-}" --job-name="${SLURM_JOB_NAME:-mmrqr-grpo}")
[[ -n ${SLURM_GPUS_ON_NODE:-} ]] && own+=(-G "a100:${SLURM_GPUS_ON_NODE}")   # a 2-GPU job resubmits as a 2-GPU job
limit=$(squeue -h -j "${SLURM_JOB_ID:-0}" -o %l 2>/dev/null); [[ -n $limit ]] && own+=(--time="$limit")
[[ -n ${SLURM_MEM_PER_NODE:-} ]] && own+=(--mem="${SLURM_MEM_PER_NODE}M")       # and with the memory it was given
tag=$(squeue -h -j "${SLURM_JOB_ID:-0}" -o %k 2>/dev/null); [[ $tag == mmrqr:* ]] && own+=(--comment="$tag")
# One job per run. A run may sit in the queue twice (Nov 22, 2026: the 7B's last jobs waited a day on one class account
# and were queued again on the second): the job that starts first cancels the run's other jobs, and a job that finds
# an older job of its run already running leaves. The run's name is the tag sol_7b.sh gives the job (squeue %k).
if [[ $tag == mmrqr:* && -n ${SLURM_JOB_ID:-} ]]; then
  twins=$(squeue --me -h -o "%i %t %k" 2>/dev/null | awk -v me="$SLURM_JOB_ID" -v tag="$tag" '$1 != me && $3 == tag {print $1, $2}')
  older=$(awk -v me="$SLURM_JOB_ID" '$2 == "R" && $1 + 0 < me + 0 {print $1}' <<<"$twins" | head -1)
  if [[ -n $older ]]; then echo "job $older is already running $tag: leaving the run to it"; exit 0; fi
  drop=$(awk '{print $1}' <<<"$twins" | xargs)
  if [[ -n $drop ]]; then echo "this job runs $tag: cancelling its other jobs ($drop)"; scancel $drop || true; fi
fi
last_checkpoint() {   # the newest checkpoint's step, 0 when there is none (`ls` fails then, and pipefail is on)
  local n; n=$( { ls -d "runs/grpo/$run/checkpoints/checkpoint-"* 2>/dev/null || true; } | sed 's/.*checkpoint-//' | sort -n | tail -1)
  echo "${n:-0}"
}
began_at=$(last_checkpoint)
stop=()
[[ -n ${MMRQR_STEPS_PER_JOB:-} ]] && (( ! smoke )) && stop=(--stop-after "$MMRQR_STEPS_PER_JOB")

# Self-resubmission: when the trainer dies (crash, OOM, node failure) or Slurm signals the time limit, submit the same
# job again; it resumes from the last checkpoint. Stops once merged/ exists (the run finished) or after 4 restarts.
restarts=${MMRQR_RESTARTS:-0}
resubmitted=0
resubmit() {
  local why=$1
  [[ $resubmitted == 1 ]] && return
  if [[ -d runs/grpo/$run/merged ]]; then echo "$why; merged/ exists, the run is finished, not resubmitting"; return; fi
  if (( smoke )); then echo "$why; a smoke run is not resubmitted"; return; fi
  if [[ $why != *USR1* ]] && ! ls runs/grpo/$run/checkpoints/checkpoint-* >/dev/null 2>&1; then
    echo "$why before the first checkpoint: a config or code error, not a transient; fix it and resubmit by hand (not resubmitting)"; return
  fi
  if (( restarts >= 4 )); then echo "$why; already restarted $restarts times, giving up: look at the log"; return; fi
  resubmitted=1
  echo "$why; resubmitting (restart $((restarts + 1)) of 4), the next job resumes from the last checkpoint"
  sbatch --export=ALL,MMRQR_RESTARTS=$((restarts + 1)) --dependency=afterany:"${SLURM_JOB_ID:-0}" "${own[@]}" scripts/grpo/sol_train.sbatch ${args[@]+"${args[@]}"}
}
trap 'resubmit "time limit in 10 min (USR1)"' USR1

nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
echo "run=$run resume=${resume[*]:-no} from_step=$began_at steps_per_job=${MMRQR_STEPS_PER_JOB:-all} restarts=$restarts args=${args[*]-}"
set +e
uv run python scripts/grpo/02_train.py --config "$cfg" ${resume[@]+"${resume[@]}"} ${stop[@]+"${stop[@]}"} ${args[@]+"${args[@]}"} &
child=$!
# Keep every 100th checkpoint (the mentor's rule: score checkpoints on MRMR, the dev reward picks the wrong one).
# save_total_limit keeps only the last 3, so checkpoint-100 would be deleted at step 250: move every 100th one
# (100 and 200 of a 300-step run, 100 to 500 of a 600-step run) into keep/ once a later checkpoint exists (a rename on
# the same filesystem; the trainer resumes from checkpoints/ and never looks there, so the newest checkpoint stays: a
# job cut at step 100 leaves it for the next job to resume from).
( while kill -0 $child 2>/dev/null; do
    for d in "runs/grpo/$run/checkpoints/checkpoint-"*00; do
      c=${d##*checkpoint-}
      if [[ -d $d && -f $d/trainer_state.json && ! -e runs/grpo/$run/keep/checkpoint-$c ]] && (( $(last_checkpoint) > c )); then
        sleep 120   # let the save finish
        mkdir -p "runs/grpo/$run/keep" && mv "$d" "runs/grpo/$run/keep/checkpoint-$c" && echo "kept checkpoint-$c in runs/grpo/$run/keep/"
      fi
    done
    for _ in $(seq 60); do kill -0 $child 2>/dev/null || break; sleep 5; done   # ~5 min between looks, exits with the trainer
  done ) < /dev/null &
wait $child; status=$?
while kill -0 $child 2>/dev/null; do wait $child; status=$?; done   # wait again if a trapped signal interrupted it
echo "trainer exited with status $status"
if (( status == 75 )); then     # --stop-after: this job's steps are done and saved (02_train.py STOPPED_EARLY)
  now_at=$(last_checkpoint)
  if (( now_at > began_at )); then
    if [[ $resubmitted == 1 ]]; then   # the time-limit signal came first: its job is the next job, a second would train beside it
      echo "steps $began_at to $now_at done; the job submitted at the time-limit signal resumes from checkpoint-$now_at"; exit 0
    fi
    echo "steps $began_at to $now_at done; submitting the next job, which resumes from checkpoint-$now_at"
    sbatch --export=ALL,MMRQR_RESTARTS="$restarts" --dependency=afterany:"${SLURM_JOB_ID:-0}" "${own[@]}" scripts/grpo/sol_train.sbatch ${args[@]+"${args[@]}"}
    exit 0
  fi
  echo "the trainer stopped early without a new checkpoint (still checkpoint-$now_at): not submitting the next job, look at the log"
  exit 1
fi
(( status != 0 )) && resubmit "trainer exited with status $status"
# A clean finish submits the run's MRMR evaluation itself (docs/team.md step 3). A dependency chain submitted up front
# (afterok on this job id) breaks whenever this job resubmits itself, since the new job has another id.
if (( status == 0 && ! smoke )) && [[ -d runs/grpo/$run/merged && -z ${MMRQR_NO_EVAL:-} ]]; then
  echo "submitting the MRMR evaluation of $run"
  sbatch --account="${SLURM_JOB_ACCOUNT:-}" scripts/grpo/sol_eval.sbatch "$run"
fi
exit $status
