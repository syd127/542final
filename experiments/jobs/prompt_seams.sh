#!/bin/bash
#SBATCH --job-name=rf-prompt-seam-smoke
#SBATCH --account=eecs542f26s001_class
#SBATCH --partition=gpu
#SBATCH --gres=gpu:v100:1
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
# Runs a small smoke test by default; set RF_SEAM_SMOKE=0 for the full study.
set -euo pipefail
: "${RF_CHECKOUT:?Set RF_CHECKOUT}"
: "${RF_SEAM_OUT:?Set a fresh HOME output directory}"
source /sw/lmod/lmod/init/bash
module load ffmpeg/7.1.0
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR="$HOME/.cache/rhythmflow-mpl"
cd "$RF_CHECKOUT"
extra=()
if [[ "${RF_SEAM_SMOKE:-1}" == 1 ]]; then extra+=(--smoke); fi
if [[ -n "${RF_SEAM_REUSE:-}" ]]; then extra+=(--reuse-smoke "$RF_SEAM_REUSE"); fi
weights=/gpfs/accounts/eecs542f26s001_class_root/eecs542f26s001_class/hnyu/542final/weights
"$HOME/.venvs/rhythmflow-542final/bin/python" -B experiments/sensitivity/prompt_seams.py \
  --data "$HOME/rhythmflow-542final/data/processed/unified" \
  --generator "$weights/generator.pt" --prior "$weights/prior.pt" \
  --phi-model "$weights/Phi-4-mini-instruct" \
  --manifest "$HOME/rhythmflow-542final/eval/contribution-prompt-seams-v2/plan/prompt_seam_assignment.csv" \
  --out "$RF_SEAM_OUT" --steps 5 "${extra[@]}"
