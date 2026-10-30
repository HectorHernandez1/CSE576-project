#!/usr/bin/env bash
# TRL VGPO on Sol. From the repo root on Sol:
#   sbatch scripts/vgpo_trl/sol_train.sbatch --smoke
#   sbatch scripts/vgpo_trl/sol_train.sbatch
#   sbatch scripts/vgpo_trl/sol_train.sbatch --run-name vgpo_trl_sol_seed1 --set grpo.seed=1
# Resumes from the latest checkpoint, resubmits on timeout/transient failure, preserves checkpoints 100/200,
# and submits the matching VGPO evaluation after a clean full run.
#SBATCH --job-name=mmrqr-vgpo
#SBATCH --partition=public
#SBATCH --qos=class
#SBATCH -G a100:1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=logs/sol_vgpo_%x_%j.log
#SBATCH --signal=B:USR1@600
set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}"
args=("$@")
. scripts/grpo/sol_env.sh

cfg=configs/vgpo_trl_sol.yaml
for ((i = 1; i <= $#; i++)); do [[ ${!i} == --config ]] && j=$((i + 1)) && cfg=${!j}; done
run=$(uv run python -c "import yaml; print(yaml.safe_load(open('$cfg'))['run_name'])")
named=0; smoke=0
for ((i = 1; i <= $#; i++)); do
  case ${!i} in
    --run-name)   j=$((i + 1)); run=${!j}; named=1 ;;
    --run-name=*) run=${!i#--run-name=}; named=1 ;;
    --smoke)      smoke=1 ;;
  esac
done
(( smoke && ! named )) && run="${run}_smoke"
if [[ -d runs/vgpo/trl/$run/merged && -z ${MMRQR_FORCE:-} ]]; then
  echo "runs/vgpo/trl/$run/merged exists: finished; use a new --run-name or MMRQR_FORCE=1"; exit 0
fi
resume=()
if ls "runs/vgpo/trl/$run/checkpoints/checkpoint-"* >/dev/null 2>&1; then resume=(--resume); fi
own=(--account="${SLURM_JOB_ACCOUNT:-}" --job-name="${SLURM_JOB_NAME:-mmrqr-vgpo}")
[[ -n ${SLURM_GPUS_ON_NODE:-} ]] && own+=(-G "a100:${SLURM_GPUS_ON_NODE}")
limit=$(squeue -h -j "${SLURM_JOB_ID:-0}" -o %l 2>/dev/null); [[ -n $limit ]] && own+=(--time="$limit")

restarts=${MMRQR_RESTARTS:-0}
resubmitted=0
resubmit() {
  local why=$1
  [[ $resubmitted == 1 ]] && return
  [[ -d runs/vgpo/trl/$run/merged ]] && { echo "$why; merged/ exists, run finished"; return; }
  (( smoke )) && { echo "$why; smoke run is not resubmitted"; return; }
  if [[ $why != *USR1* ]] && ! ls "runs/vgpo/trl/$run/checkpoints/checkpoint-"* >/dev/null 2>&1; then
    echo "$why before first checkpoint; inspect the log, not resubmitting"; return
  fi
  (( restarts >= 4 )) && { echo "$why; restart limit reached"; return; }
  resubmitted=1
  sbatch --export=ALL,MMRQR_RESTARTS=$((restarts + 1)) --dependency=afterany:"${SLURM_JOB_ID:-0}" \
    "${own[@]}" scripts/vgpo_trl/sol_train.sbatch "${args[@]}"
}
trap 'resubmit "time limit in 10 min (USR1)"' USR1

nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
echo "VGPO run=$run resume=${resume[*]:-no} restarts=$restarts args=${args[*]-}"
set +e
uv run python scripts/vgpo_trl/02_train.py --config "$cfg" ${resume[@]+"${resume[@]}"} ${args[@]+"${args[@]}"} &
child=$!
( while kill -0 "$child" 2>/dev/null; do
    for c in 100 200; do
      d="runs/vgpo/trl/$run/checkpoints/checkpoint-$c"
      if [[ -d $d && -f $d/trainer_state.json && ! -e runs/vgpo/trl/$run/keep/checkpoint-$c ]]; then
        sleep 120
        mkdir -p "runs/vgpo/trl/$run/keep" && mv "$d" "runs/vgpo/trl/$run/keep/checkpoint-$c"
        echo "kept checkpoint-$c in runs/vgpo/trl/$run/keep/"
      fi
    done
    for _ in $(seq 60); do kill -0 "$child" 2>/dev/null || break; sleep 5; done
  done ) < /dev/null &
wait "$child"; status=$?
while kill -0 "$child" 2>/dev/null; do wait "$child"; status=$?; done
echo "trainer exited with status $status"
(( status != 0 )) && resubmit "trainer exited with status $status"
if (( status == 0 && ! smoke )) && [[ -d runs/vgpo/trl/$run/merged && -z ${MMRQR_NO_EVAL:-} ]]; then
  sbatch --account="${SLURM_JOB_ACCOUNT:-}" scripts/vgpo_trl/sol_eval.sbatch "$run"
fi
exit "$status"
