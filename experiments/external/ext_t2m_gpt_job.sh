#!/bin/bash
#SBATCH --job-name=rf-t2m-gpt
#SBATCH --partition=gpu
#SBATCH --gres=gpu:v100:1
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
set -euo pipefail
: "${RF_CHECKOUT:?Set RF_CHECKOUT to the evaluation checkout}"
: "${T2M_OUT:?Set T2M_OUT to a fresh or resumable directory under HOME}"
: "${RF_PRIOR:?Set RF_PRIOR to the verified RhythmFlow prior checkpoint}"
base="$HOME/rhythmflow-542final"
t2m="$HOME/baselines/t2m-gpt"
py="$HOME/.venvs/rhythmflow-t2m-gpt/bin/python"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLCONFIGDIR="$T2M_OUT/mpl"
mkdir -p "$T2M_OUT"
if test ! -f "$T2M_OUT/plan.csv"; then
  "$py" -B "$RF_CHECKOUT/experiments/external/ext_prompt.py" plan \
    --source "$base/eval/67022732/prompt/prompt.csv" --out "$T2M_OUT/plan.csv"
fi
"$py" -B "$RF_CHECKOUT/experiments/external/ext_t2m_gpt.py" --upstream "$t2m/repo" \
  --pretrained "$t2m/pretrained" --normalization "$t2m/normalization" --clip-cache "$t2m/clip" \
  --plan "$T2M_OUT/plan.csv" --out "$T2M_OUT/motion"
"$py" -B "$RF_CHECKOUT/experiments/external/ext_prompt.py" score --model t2m_gpt --plan "$T2M_OUT/plan.csv" \
  --motion "$T2M_OUT/motion" --data "$base/data/processed/unified" --prior "$RF_PRIOR" --out "$T2M_OUT/results"
