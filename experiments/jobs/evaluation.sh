#!/bin/bash
# Submit from the checkout root with one GPU. Arguments set the environment/data root.
set -uo pipefail
RF=${1:-"$HOME/rhythmflow-542final"}
PY=${2:-"$HOME/.venvs/rhythmflow-542final/bin/python"}
RUN="$RF/eval/${SLURM_JOB_ID:?submit this script with sbatch}"
DATA="$RF/data/processed/unified"
mkdir -p "$RUN"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export MPLCONFIGDIR="${SLURM_TMPDIR:-/tmp}/rhythmflow-mpl-$SLURM_JOB_ID"

"$PY" -I -c 'import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.cuda.get_device_name())' || exit
printf 'stage\tstatus\tseconds\n' > "$RUN/stages.tsv"
failed=0

stage() {
    local name=$1 start=$SECONDS status
    shift
    "$@" > "$RUN/$name.log" 2>&1
    status=$?
    printf '%s\t%s\t%s\n' "$name" "$status" "$((SECONDS - start))" >> "$RUN/stages.tsv"
    printf '%s exit=%s (%ss)\n' "$name" "$status" "$((SECONDS - start))"
    if [ "$status" -ne 0 ]; then
        failed=1
        tail -25 "$RUN/$name.log"
    fi
    return "$status"
}

if stage prompt-smoke "$PY" -I experiments/evaluation/eval_prompt.py --device cuda --data "$DATA" \
    --out "$RUN/prompt-smoke" --split val --max-seqs 1 --windows 1 --batch-size 2 --seeds 0 \
    --steps 2 --no-planner --no-sweep; then
    stage prompt "$PY" -I experiments/evaluation/eval_prompt.py --device cuda --data "$DATA" \
        --out "$RUN/prompt" --windows 1 --batch-size 8
fi
stage motion "$PY" -I experiments/evaluation/eval_motion.py --device cuda --data "$DATA" \
    --out "$RUN/motion" --windows 2 --batch-size 16
stage beats "$PY" -I experiments/evaluation/eval_beats.py --device cuda --data "$DATA" \
    --out "$RUN/beats" --windows 5 --mix 0.1 0.2 0.3
stage summary "$PY" -I experiments/evaluation/eval_summary.py "$RUN"
exit "$failed"
