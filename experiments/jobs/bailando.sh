#!/bin/bash
#SBATCH --job-name=rf-bailando
#SBATCH --partition=gpu
#SBATCH --gres=gpu:v100:1
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
set -euo pipefail
: "${RF_CHECKOUT:?Set RF_CHECKOUT to the evaluation checkout}"
: "${BAILANDO_OUT:?Set BAILANDO_OUT under HOME}"
base="$HOME/rhythmflow-542final"
source="$HOME/baselines/bailando"
py="$HOME/.venvs/rhythmflow-bailando/bin/python"
adapter="$RF_CHECKOUT/experiments/external/ext_bailando.py"
plan="$base/eval/targeted-4826a6f.B2PJd4/music_plan/beat_plan.csv"
data="$base/data/processed/unified"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLCONFIGDIR="$BAILANDO_OUT/mpl"
mkdir -p "$BAILANDO_OUT"
if [[ "${1:-music}" == tokenizer ]]; then
  "$py" -B "$adapter" tokenizer --upstream "$source/repo" --checkpoints "$source/experiments" \
    --archive "$base/eval/67022732/motion/motion.csv" --data "$data" --out "$BAILANDO_OUT/results" --device cpu
  exit
fi
"$py" -B "$adapter" features --upstream "$source/repo" --plan "$plan" --features "$source/features" \
  --audio "$HOME/baselines/edge/audio/data/raw/aist_music/wav/wav"
"$py" -B "$adapter" generate --upstream "$source/repo" --checkpoints "$source/experiments" \
  --plan "$plan" --features "$source/features" --motion "$BAILANDO_OUT/motion"
"$py" -B "$adapter" score --plan "$plan" --data "$data" --motion "$BAILANDO_OUT/motion" --out "$BAILANDO_OUT/results"
