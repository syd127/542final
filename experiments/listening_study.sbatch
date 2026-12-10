#!/bin/bash
#SBATCH --job-name=rf-study
#SBATCH --account=eecs542f26s001_class
#SBATCH --partition=standard
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?submit from the repository root}"
source /sw/lmod/lmod/init/bash; module load python/3.11.5 ffmpeg/6.0.0
export OMP_NUM_THREADS=4
.venv/bin/python -I experiments/listening_study.py build --out results/study
.venv/bin/python -I experiments/listening_study.py page --out results/study
ls results/study/videos | wc -l
