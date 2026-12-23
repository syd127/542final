#!/bin/bash
#SBATCH --job-name=rf-width-smoke
#SBATCH --account=eecs542f26s001_class
#SBATCH --partition=gpu
#SBATCH --gres=gpu:v100:1
#SBATCH --time=00:10:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
# Runs a small smoke test by default; set RF_WIDTH_SMOKE=0 and --time=01:00:00 for the full study.
set -euo pipefail
: "${RF_CHECKOUT:?Set RF_CHECKOUT}"
: "${RF_WIDTH_OUT:?Set a fresh output directory under HOME}"
source /sw/lmod/lmod/init/bash
module load ffmpeg/7.1.0
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR="$HOME/.cache/rhythmflow-mpl"
cd "$RF_CHECKOUT"
extra=()
if [[ "${RF_WIDTH_SMOKE:-1}" == 1 ]]; then extra+=(--smoke); fi
if [[ -n "${RF_WIDTH_GAP:-}" ]]; then extra+=(--execution-gap "$RF_WIDTH_GAP"); fi
if [[ -n "${RF_WIDTH_REUSE:-}" ]]; then extra+=(--reuse-smoke "$RF_WIDTH_REUSE"); fi
"$HOME/.venvs/rhythmflow-542final/bin/python" -B experiments/sensitivity/noise_width.py \
  --data "$HOME/rhythmflow-542final/data/processed/unified" \
  --ckpt /gpfs/accounts/eecs542f26s001_class_root/eecs542f26s001_class/hnyu/542final/weights/generator.pt \
  --manifest "$HOME/rhythmflow-542final/eval/contribution-noise-width-v1/plan/noise_width_assignment.csv" \
  --out "$RF_WIDTH_OUT" --device cuda --steps 5 --batch-size 16 "${extra[@]}"
