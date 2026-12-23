#!/bin/bash
#SBATCH --job-name=rf-c2eval
#SBATCH --partition=gpu_mig40
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --output=logs/%x-%j.out
# Evaluate one stage-1 checkpoint: correct / wrong / no actions and
# cross-body transfer on the test split, then bootstrap summaries.
#   sbatch --account=... experiments/jobs/tokenizer_compare.sbatch <run>
set -uo pipefail
RUN=${1:?run}
cd "${SLURM_SUBMIT_DIR:?submit from the repository root}"
source /sw/lmod/lmod/init/bash; module load python/3.11.5
OUT=eval/$RUN; mkdir -p eval
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MPLCONFIGDIR=${SLURM_TMPDIR:-/tmp}/mpl-$SLURM_JOB_ID
echo "=== $RUN | $(hostname) | $(date)"
.venv/bin/python -I experiments/evaluation/eval_motion.py --device cuda --ckpt runs/$RUN/last.pt --split test \
    --parts motion wrong_motion transfer --skip-sampling-diagnostics --windows 2 --batch-size 16 --out $OUT \
  && .venv/bin/python -I experiments/evaluation/eval_summary.py $OUT
echo "=== done rc=$? $(date)"
