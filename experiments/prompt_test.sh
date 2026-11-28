#!/bin/bash
# End-to-end prompt tests: does the measured motion follow the words?
#   sbatch --account=<acct> --partition=gpu --gpus=1 --mem=40G --time=01:00:00 experiments/prompt_test.sh
source /sw/lmod/lmod/init/bash; module load python/3.11.5
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"   # submit from the repository root
G=".venv/bin/python -I src/generate.py"
run() { echo; echo "################ $*"; $G "$@" 2>&1 | grep -v -i "warn\|rope_param\|Loading weights"; }
for seed in 0 1; do
run "house dance, very fast" --seconds 8 --seed $seed --out results/prompt_test/house_fast_$seed.npz
run "house dance, very slowly" --seconds 8 --seed $seed --out results/prompt_test/house_slow_$seed.npz
run "hip-hop dance, covering a lot of ground" --seconds 8 --seed $seed --out results/prompt_test/hiphop_travel_$seed.npz
run "hip-hop dance, staying in one spot" --seconds 8 --seed $seed --out results/prompt_test/hiphop_spot_$seed.npz
done
run "walking forwards, zombie style, very low to the ground" --seconds 8 --skeleton lafan1 --out results/prompt_test/zombie_low.npz
run "krump dance, very fast, limbs stretched wide" --seconds 8 --skeleton motorica --out results/prompt_test/krump_motorica.npz
run "a tired robot warming up, then dancing hard" --plan --seconds 8 --out results/prompt_test/robot_plan.npz

# The same kinds of prompt with the two training-free strength knobs turned up.
for tg in 1 3; do for ag in 1 2.5; do
  [ "$tg" = 1 ] && [ "$ag" = 1 ] && continue
  for p in "house dance, very fast" "house dance, very slowly" "krump dance, very fast, limbs stretched wide" "hip-hop dance, limbs tucked in, very low to the ground"; do
    run "$p" --seconds 8 --seed 0 --text-guidance $tg --action-guidance $ag --out "results/prompt_test/g_${tg}_${ag}_$(echo $p | tr ' ,' '__' | cut -c1-24).npz"
  done
done; done
