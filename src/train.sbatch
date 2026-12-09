#!/bin/bash
#SBATCH --job-name=rf-train
#SBATCH --account=eecs542f26s001_class
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=5
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
#
# Unattended training chain for either stage of src/train.py.
#
#   sbatch [--account=...] src/train.sbatch <run> <total_steps> [train.py args...]
#
#   sbatch src/train.sbatch sf_loo 400000 --exclude motorica                    # stage 1
#   sbatch src/train.sbatch bridge_loo 100000 --bridge-from runs/sf_loo/last.pt # stage 2
#
# One-hour jobs backfill far sooner than long ones, so each job trains until
# shortly before its wall limit and hands off to a successor queued with
# afterany BEFORE training starts. The chain therefore survives a crash, an OOM,
# a node failure or a timeout, resuming from the last checkpoint. The successor
# is submitted under this job's own account, and every argument is replayed.
#
# Two guards stop runaways: a job that starts at the step target exits without a
# successor, and a job that finds no progress since the previous job stops.
#
# To stop by hand: scancel the queued successor, or  touch runs/<run>/STOP
set -uo pipefail
JOB_START=$(date +%s)
R=$(cd "$(dirname "$(scontrol show job "$SLURM_JOB_ID" | sed -n 's/^ *Command=\([^ ]*\).*/\1/p')")/.." && pwd)
RUN=${1:?run name}; TOTAL_STEPS=${2:?total steps}; shift 2
source /sw/lmod/lmod/init/bash; module load python/3.11.5
cd "$R"; PY="$R/.venv/bin/python"
OUT="runs/$RUN"; mkdir -p "$OUT" logs

LIMIT=$(squeue -h -j "$SLURM_JOB_ID" -o %l)
LIMIT_S=$($PY -I -c "
try:
    v = [int(x) for x in '$LIMIT'.replace('-', ':').split(':')][::-1]
    print(int(sum(x*m for x, m in zip(v, [1, 60, 3600, 86400]))))
except ValueError:
    print(3600)
")
DEADLINE=$(( JOB_START + LIMIT_S - 360 ))      # stop 6 min before the wall, for the last checkpoint
step_of() {
  $PY -I -c "
import os, torch
p = '$OUT/last.pt'
s = torch.load(p, map_location='cpu', weights_only=False) if os.path.exists(p) else {}
print(s.get('progress', s.get('bridge_step', s.get('step', 0))))
" 2>/dev/null || echo 0
}
START_STEP=$(step_of)
echo "=== $(hostname) | run=$RUN | account=$SLURM_JOB_ACCOUNT | limit=$LIMIT | target=$TOTAL_STEPS | start step $START_STEP | args: ${*:-none} | $(date)"
[ -f "$OUT/STOP" ] && { echo "STOP file present; chain ends here."; exit 0; }
[ "$START_STEP" -ge "$TOTAL_STEPS" ] && { echo "already at $START_STEP / $TOTAL_STEPS; training complete."; exit 0; }
MARK="$OUT/.last_start_step"
if [ -f "$MARK" ] && [ "$START_STEP" -le "$(cat "$MARK")" ]; then
  echo "no progress since the previous job started ($(cat "$MARK")); stopping chain. Inspect logs/."; exit 0
fi
echo "$START_STEP" > "$MARK"
NEXT=$(sbatch --parsable --account="$SLURM_JOB_ACCOUNT" --partition="$SLURM_JOB_PARTITION" --time="$LIMIT" --dependency=afterany:"$SLURM_JOB_ID" \
       "$R/src/train.sbatch" "$RUN" "$TOTAL_STEPS" "$@")
echo "successor queued: $NEXT"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
$PY -I src/train.py --out-dir "$OUT" --steps "$TOTAL_STEPS" --deadline "$DEADLINE" "$@"
END_STEP=$(step_of)
echo "=== step $START_STEP -> $END_STEP / $TOTAL_STEPS | $(date) ==="
[ "$END_STEP" -ge "$TOTAL_STEPS" ] && { echo "target reached; cancelling successor $NEXT"; scancel "$NEXT" 2>/dev/null || true; }
exit 0
