#!/bin/bash
#SBATCH --job-name=rf-mdm
#SBATCH --partition=gpu
#SBATCH --gres=gpu:v100:1
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
set -euo pipefail
: "${RF_CHECKOUT:?Set RF_CHECKOUT to the evaluation checkout}"
: "${MDM_OUT:?Set MDM_OUT under HOME}"
: "${RF_PRIOR:?Set RF_PRIOR to the verified RhythmFlow prior checkpoint}"
base="$HOME/rhythmflow-542final"
mdm="$HOME/baselines/mdm"
py="$HOME/.venvs/rhythmflow-mdm/bin/python"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLCONFIGDIR="$MDM_OUT/mpl"
export XDG_CACHE_HOME="$mdm/cache"
mkdir -p "$MDM_OUT"
if test ! -f "$MDM_OUT/plan.csv"; then
  "$py" -B "$RF_CHECKOUT/experiments/external/ext_prompt.py" plan \
    --source "$base/eval/67022732/prompt/prompt.csv" --out "$MDM_OUT/plan.csv"
fi
"$py" -B "$RF_CHECKOUT/experiments/external/ext_mdm.py" \
  --upstream "$mdm/repo" --checkpoint "$mdm/checkpoints/humanml_enc_512_50steps/model000750000.pt" \
  --plan "$MDM_OUT/plan.csv" --out "$MDM_OUT/motion"
"$py" -B "$RF_CHECKOUT/experiments/external/ext_prompt.py" score --model mdm --plan "$MDM_OUT/plan.csv" \
  --motion "$MDM_OUT/motion" --data "$base/data/processed/unified" --prior "$RF_PRIOR" --out "$MDM_OUT/results"
