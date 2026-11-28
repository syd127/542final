#!/bin/bash
#SBATCH --job-name=rf-language
#SBATCH --account=eecs504s001w26_class
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=5
#SBATCH --mem=40G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
#
# Unattended chain that fine-tunes the language-model prior (src/language.py).
#
#   sbatch src/language.sbatch <tag> <total_steps> <generator checkpoint> [finetune args...]
#
#   sbatch src/language.sbatch bridge_loo 10000 runs/bridge_loo/last.pt --exclude motorica
#
# The first job reads the generator's latent actions for every training window
# (packed/codes_<tag>.npy) if they are not there yet, then fine-tunes. Same
# hand-off design as train.sbatch: one-hour jobs, successor queued up front.
#
# To stop by hand: scancel the queued successor, or  touch runs/lm_<tag>/STOP
set -uo pipefail
JOB_START=$(date +%s)
R=$(cd "$(dirname "$(scontrol show job "$SLURM_JOB_ID" | sed -n 's/^ *Command=\([^ ]*\).*/\1/p')")/.." && pwd)
TAG=${1:?codes tag}; TOTAL_STEPS=${2:?total steps}; GEN=${3:?generator checkpoint}; shift 3; RUN="lm_$TAG"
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
print(s.get('step', 0))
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
NEXT=$(sbatch --parsable --account="$SLURM_JOB_ACCOUNT" --time="$LIMIT" --dependency=afterany:"$SLURM_JOB_ID" \
       "$R/src/language.sbatch" "$TAG" "$TOTAL_STEPS" "$GEN" "$@")
echo "successor queued: $NEXT"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
[ -f "data/processed/unified/packed/codes_$TAG.npy" ] || $PY -I src/language.py codes --ckpt "$GEN" --tag "$TAG"
$PY -I src/language.py finetune --codes "$TAG" --out "$OUT" --steps "$TOTAL_STEPS" --deadline "$DEADLINE" "$@"
END_STEP=$(step_of)
echo "=== step $START_STEP -> $END_STEP / $TOTAL_STEPS | $(date) ==="
[ "$END_STEP" -ge "$TOTAL_STEPS" ] && { echo "target reached; cancelling successor $NEXT"; scancel "$NEXT" 2>/dev/null || true; }
exit 0
