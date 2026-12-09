#!/bin/bash
#SBATCH --job-name=rf-tok
#SBATCH --account=eecs542f26s001_class
#SBATCH --partition=gpu_mig40
#SBATCH --gpus=1
#SBATCH --cpus-per-task=5
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
# One-hour job: train the reconstruction tokenizer until shortly before the wall.
#   sbatch src/tokenizer.sbatch <run> <steps> [tokenizer.py args...]
set -uo pipefail
R=$(cd "$(dirname "$(scontrol show job "$SLURM_JOB_ID" | sed -n 's/^ *Command=\([^ ]*\).*/\1/p')")/.." && pwd)
RUN=${1:?run}; STEPS=${2:?steps}; shift 2
source /sw/lmod/lmod/init/bash; module load python/3.11.5
cd "$R"; mkdir -p runs/$RUN logs
echo "=== $(hostname) | run=$RUN | account=$SLURM_JOB_ACCOUNT | $(date)"; nvidia-smi -L
.venv/bin/python -I src/tokenizer.py --out-dir runs/$RUN --steps $STEPS --deadline $(( $(date +%s) + 3600 - 420 )) "$@"
