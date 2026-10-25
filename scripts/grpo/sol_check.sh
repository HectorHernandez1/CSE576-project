#!/usr/bin/env bash
# Pre-flight for a teammate's clone on Sol: everything a job needs, checked before the first sbatch. Run from the
# repo root on a login node after `git clone`; it prints one line per check and the sbatch command to run next.
#   scripts/grpo/sol_check.sh
cd "$(dirname "$0")/../.."
ok=1; pass() { echo "  ok   $1"; }; fail() { echo "  FAIL $1"; ok=0; }
echo "== account"
if myaccounts 2>/dev/null | awk 'NR>2' | grep -q "class"; then pass "class QOS on $(myaccounts | awk 'NR==3{print $2}')"; else fail "no class account in myaccounts: ask Hector / the instructor"; fi
echo "== uv"
if command -v uv >/dev/null || [ -x "$HOME/.local/bin/uv" ]; then pass "uv installed"; else fail "uv missing: curl -LsSf https://astral.sh/uv/install.sh | sh"; fi
echo "== shared copy (configs/sol.env)"
set -a; . configs/sol.env; set +a
for d in "$MMRQR_SHARED/data/stackexchange/train.jsonl" "$MMRQR_SHARED/data/mrmr/knowledge/queries.jsonl" "$MMRQR_SHARED/artifacts/captions" "$MMRQR_SHARED/artifacts/index" "$MMRQR_SHARED_HF/hub/models--Qwen--Qwen2.5-VL-3B-Instruct" "$MMRQR_SHARED_VENV/bin/python"; do
  if [ -r "$d" ]; then pass "readable: $d"; else fail "cannot read $d (ask Hector to chmod -R o+rX it)"; fi
done
echo "== environment (links the shared data into this clone, sets HF_HOME and the shared venv)"
if . scripts/grpo/sol_env.sh >/dev/null 2>&1; then pass "sol_env.sh sourced; HF_HOME=$HF_HOME"; else fail "sol_env.sh failed (see above)"; fi
for d in data/stackexchange data/mrmr artifacts/captions artifacts/index; do [ -e "$d" ] && pass "linked $d -> $(readlink -f $d)" || fail "$d missing"; done
echo "== python imports from the shared env (slow the first time, a few minutes)"
if uv run python -c "import torch, trl, vllm, mmrqr.train.grpo.run" 2>/dev/null; then pass "torch, trl, vllm, mmrqr import"; else fail "imports failed: run 'uv run python -c \"import torch, trl, vllm\"' to see why"; fi
echo
mkdir -p logs runs
if (( ok )); then
  echo "all good. Before any 'uv run' in a login shell: '. scripts/grpo/sol_env.sh' (jobs do it themselves)."
  echo "Claim a Queue row in docs/grpo_runs.md, then from this directory:"
  echo "  sbatch scripts/grpo/sol_train.sbatch --run-name <row's run name> --set <row's settings>"
  echo "  squeue --me; tail -f logs/sol_mmrqr-grpo_<jobid>.log; scripts/grpo/sol_status.sh"
else
  echo "fix the FAIL lines first (docs/team.md, Joining)."
fi
