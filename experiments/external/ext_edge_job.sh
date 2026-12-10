#!/bin/bash
#SBATCH --job-name=rf-edge
#SBATCH --partition=gpu
#SBATCH --gres=gpu:v100:1
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
set -euo pipefail
: "${RF_CHECKOUT:?Set RF_CHECKOUT to the RhythmFlow checkout}"
: "${EDGE_OUT:?Set EDGE_OUT to a fresh output directory under HOME}"
: "${RF_BASE:?Set RF_BASE to the RhythmFlow runtime directory}"
: "${EDGE_HOME:?Set EDGE_HOME to the staged EDGE directory}"
py="$HOME/.venvs/rhythmflow-edge/bin/python"
plan="$RF_BASE/eval/targeted-4826a6f.B2PJd4/music_plan/beat_plan.csv"
adapter="$RF_CHECKOUT/experiments/external/ext_edge.py"
export CUDA_DEVICE_ORDER=PCI_BUS_ID OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
# experiments/ holds the shared eval modules; ext_edge.py is hash-pinned in the EDGE audit, so it stays unedited.
export PYTHONPATH="$EDGE_HOME/pytorch3d-official:$EDGE_HOME/jukemirlib:$EDGE_HOME/jukebox:$RF_CHECKOUT/experiments"
export MPLCONFIGDIR="$EDGE_OUT/mpl" WANDB_MODE=disabled
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
mkdir -p "$EDGE_OUT"
sha256sum -c "$EDGE_HOME/checkpoint.sha256"
"$py" -B -c 'from jukebox.prior.prior import SimplePrior; from unidecode import unidecode'
"$py" -B "$adapter" plan --plan "$plan"
smoke=()
if [[ "${EDGE_SMOKE:-0}" == 1 ]]; then smoke+=(--smoke); fi
"$py" -B "$adapter" features --plan "$plan" --features "$EDGE_HOME/features" \
  --audio "$EDGE_HOME/audio/data/raw/aist_music/wav/wav" "${smoke[@]}"
"$py" -B "$adapter" generate --plan "$plan" --features "$EDGE_HOME/features" \
  --checkpoint "$EDGE_HOME/checkpoint.pt" --upstream "$EDGE_HOME/repo" --motion "$EDGE_OUT/motion" "${smoke[@]}"
if [[ "${EDGE_SMOKE:-0}" == 1 ]]; then exit 0; fi
"$py" -B "$adapter" score --plan "$plan" --data "$RF_BASE/data/processed/unified" \
  --motion "$EDGE_OUT/motion" --out "$EDGE_OUT/results"
