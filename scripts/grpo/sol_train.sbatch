#!/usr/bin/env bash
# GRPO on ASU Sol. From the repo root on Sol:
#   sbatch scripts/grpo/sol_train.sbatch                       # configs/grpo_sol.yaml, run_name 3b_full
#   sbatch scripts/grpo/sol_train.sbatch --run-name 3b_full_s1 --set grpo.seed=1      # a variant of the base config
#   sbatch scripts/grpo/sol_train.sbatch --config configs/my_run.yaml                  # or a full config of its own
# Resumes from the run's last checkpoint when one exists (configs/grpo_sol.yaml saves one every 50 steps, keeps 3),
# and resubmits itself when it dies or runs into its time limit (up to 4 restarts), so a failed job costs at most
# the steps since the last checkpoint, never the run. The mentor's rule: never start from the beginning.
# A clean finish submits the run's MRMR evaluation (sol_eval.sbatch); MMRQR_NO_EVAL=1 in the environment skips that.
# Claim the run in docs/grpo_runs.md ("Queue") before submitting; docs/team.md has the team workflow.
# Before the first submit: docs/sol.md "First session" (uv sync, sol_fetch.sh for the weights, sol_pack.sh for the data).
#
#SBATCH --job-name=mmrqr-grpo
#SBATCH --partition=public           # the only partition that takes the class QOS (htc and lightwork do not)
#SBATCH --qos=class                  # our accounts are course accounts: 24 h per job, 2 running jobs, 960 GPU-minutes running per user
#                                    # the default account is the CSE 576 class account; if yours differs: sbatch --account=class_... 
#SBATCH -G a100:1                    # one 80 GB A100 (`a100` is the 80 GB card since May 2026; `a100.40gb` is the 40 GB one)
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
for ((i = 1; i <= $#; i++)); do [[ ${!i} == --run-name ]] && j=$((i + 1)) && run=${!j}; done
resume=()
if ls "runs/grpo/$run/checkpoints/checkpoint-"* >/dev/null 2>&1; then resume=(--resume); fi

# Self-resubmission: when the trainer dies (crash, OOM, node failure) or Slurm signals the time limit, submit the same
# job again; it resumes from the last checkpoint. Stops once merged/ exists (the run finished) or after 4 restarts.
restarts=${MMRQR_RESTARTS:-0}
resubmitted=0
resubmit() {
  local why=$1
  [[ $resubmitted == 1 ]] && return
  if [[ -d runs/grpo/$run/merged ]]; then echo "$why; merged/ exists, the run is finished, not resubmitting"; return; fi
  if (( restarts >= 4 )); then echo "$why; already restarted $restarts times, giving up: look at the log"; return; fi
  resubmitted=1
  echo "$why; resubmitting (restart $((restarts + 1)) of 4), the next job resumes from the last checkpoint"
  sbatch --export=ALL,MMRQR_RESTARTS=$((restarts + 1)) scripts/grpo/sol_train.sbatch ${args[@]+"${args[@]}"}
}
trap 'resubmit "time limit in 10 min (USR1)"' USR1

nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
echo "run=$run resume=${resume[*]:-no} restarts=$restarts args=${args[*]-}"
set +e
uv run python scripts/grpo/02_train.py --config "$cfg" ${resume[@]+"${resume[@]}"} ${args[@]+"${args[@]}"} &
child=$!
# Keep every 100th checkpoint (the mentor's rule: score checkpoints on MRMR, the dev reward picks the wrong one).
# save_total_limit keeps only the last 3, so checkpoint-100 would be deleted at step 250: move 100 and 200 into
# keep/ as they appear (a rename on the same filesystem; the trainer resumes from checkpoints/ and never looks there).
( while kill -0 $child 2>/dev/null; do
    for c in 100 200; do
      d="runs/grpo/$run/checkpoints/checkpoint-$c"
      if [[ -d $d && -f $d/trainer_state.json && ! -e runs/grpo/$run/keep/checkpoint-$c ]]; then
        sleep 120   # let the save finish
        mkdir -p "runs/grpo/$run/keep" && mv "$d" "runs/grpo/$run/keep/checkpoint-$c" && echo "kept checkpoint-$c in runs/grpo/$run/keep/"
      fi
    done
    sleep 300
  done ) &
wait $child; status=$?
while kill -0 $child 2>/dev/null; do wait $child; status=$?; done   # wait again if a trapped signal interrupted it
echo "trainer exited with status $status"
(( status != 0 )) && resubmit "trainer exited with status $status"
# A clean finish submits the run's MRMR evaluation itself (docs/team.md step 3). A dependency chain submitted up front
# (afterok on this job id) breaks whenever this job resubmits itself, since the new job has another id.
if (( status == 0 )) && [[ -d runs/grpo/$run/merged && -z ${MMRQR_NO_EVAL:-} ]]; then
  echo "submitting the MRMR evaluation of $run"
  sbatch scripts/grpo/sol_eval.sbatch "$run"
fi
exit $status
