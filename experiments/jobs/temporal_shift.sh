#!/bin/bash
#SBATCH --job-name=rf-temporal-smoke
#SBATCH --account=eecs542f26s001_class
#SBATCH --partition=gpu
#SBATCH --gres=gpu:v100:1
#SBATCH --time=00:10:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
# Runs a small smoke test by default; set RF_TEMPORAL_SMOKE=0 for the full study.
set -euo pipefail
: "${RF_CHECKOUT:?Set RF_CHECKOUT}"
: "${RF_TEMPORAL_OUT:?Set fresh HOME output directory}"
source /sw/lmod/lmod/init/bash
module load ffmpeg/7.1.0
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR="$HOME/.cache/rhythmflow-mpl"
cd "$RF_CHECKOUT"
extra=()
if [[ "${RF_TEMPORAL_SMOKE:-1}" == 1 ]]; then extra+=(--smoke); fi
if [[ -n "${RF_TEMPORAL_REUSE:-}" ]]; then extra+=(--reuse-smoke "$RF_TEMPORAL_REUSE"); fi
if [[ -n "${RF_TEMPORAL_BOUNDARY:-}" ]]; then extra+=(--boundary-replay "$RF_TEMPORAL_BOUNDARY"); fi
"$HOME/.venvs/rhythmflow-542final/bin/python" -B experiments/sensitivity/temporal_shift.py \
  --data "$HOME/rhythmflow-542final/data/processed/unified" \
  --audio-root "$HOME/rhythmflow-542final/data/processed" \
  --ckpt /gpfs/accounts/eecs542f26s001_class_root/eecs542f26s001_class/hnyu/542final/weights/generator.pt \
  --manifest "$HOME/rhythmflow-542final/eval/targeted-4826a6f.B2PJd4/music_plan/beat_plan.csv" \
  --out "$RF_TEMPORAL_OUT" --device cuda --steps 5 "${extra[@]}"
