#!/bin/bash
#SBATCH --job-name=rf-motiongpt
#SBATCH --partition=gpu
#SBATCH --gres=gpu:v100:1
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
set -euo pipefail
: "${RF_CHECKOUT:?Set RF_CHECKOUT to the evaluation checkout}"
: "${MOTIONGPT_OUT:?Set MOTIONGPT_OUT under HOME}"
: "${RF_PRIOR:?Set RF_PRIOR to the verified RhythmFlow prior checkpoint}"
base="$HOME/rhythmflow-542final"
mg="$HOME/baselines/motiongpt"
py="$HOME/.venvs/rhythmflow-motiongpt/bin/python"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLCONFIGDIR="$MOTIONGPT_OUT/mpl"
mkdir -p "$MOTIONGPT_OUT"
if test ! -f "$MOTIONGPT_OUT/plan.csv"; then
  "$py" -B "$RF_CHECKOUT/experiments/external/ext_prompt.py" plan \
    --source "$base/eval/67022732/prompt/prompt.csv" --out "$MOTIONGPT_OUT/plan.csv"
fi
"$py" -B "$RF_CHECKOUT/experiments/external/ext_motiongpt.py" --upstream "$mg/repo" \
  --checkpoint "$mg/official-checkpoint" --text-model "$mg/flan-t5-base" \
  --normalization "$mg/normalization" --mdm-source "$HOME/baselines/mdm/repo" \
  --plan "$MOTIONGPT_OUT/plan.csv" --out "$MOTIONGPT_OUT/motion"
"$py" -B "$RF_CHECKOUT/experiments/external/ext_prompt.py" score --model motiongpt --plan "$MOTIONGPT_OUT/plan.csv" \
  --motion "$MOTIONGPT_OUT/motion" --data "$base/data/processed/unified" --prior "$RF_PRIOR" --out "$MOTIONGPT_OUT/results"
