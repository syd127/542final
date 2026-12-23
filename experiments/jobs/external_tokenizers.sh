#!/bin/bash
#SBATCH --job-name=rf-tokenizer
#SBATCH --partition=standard
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
set -euo pipefail
: "${RF_CHECKOUT:?Set RF_CHECKOUT to the evaluation checkout}"
: "${TOKENIZER_OUT:?Set TOKENIZER_OUT under HOME}"
model="${1:?Expected t2m_gpt or motiongpt}"
base="$HOME/rhythmflow-542final"
case "$model" in
  t2m_gpt)
    external="$HOME/baselines/t2m-gpt"
    checkpoint="$external/pretrained/VQVAE/net_last.pth"
    ;;
  motiongpt)
    external="$HOME/baselines/motiongpt"
    checkpoint="$external/official-checkpoint"
    ;;
  *) exit 2 ;;
esac
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
"$HOME/.venvs/rhythmflow-542final/bin/python" -B "$RF_CHECKOUT/experiments/external/ext_tokenizers.py" \
  --model "$model" --data "$base/data/processed/unified" --archive "$base/eval/67022732/motion/motion.csv" \
  --upstream "$external/repo" --preprocessing "$HOME/baselines/mdm/repo" \
  --template "$HOME/baselines/motiongpt/humanml-reference.npy" \
  --normalization "$external/normalization" --checkpoint "$checkpoint" --out "$TOKENIZER_OUT"
