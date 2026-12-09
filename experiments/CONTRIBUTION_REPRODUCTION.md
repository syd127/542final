# Reproducing validated contribution evaluations

A/B/C inference is completed. Do not resubmit the recorded jobs. This document
separates CPU reanalysis from archival GPU commands. No training is involved.
Use HOME storage; class storage is read-only. All output directories must be fresh.

## Environment and CPU tests

```bash
cd "$HOME/rhythmflow-542final/external-baseline-review.f1W9Rb/checkout"
source /sw/lmod/lmod/init/bash
module load ffmpeg/7.1.0
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR="$HOME/.cache/rhythmflow-contribution-mpl"
py="$HOME/.venvs/rhythmflow-542final/bin/python"
base="$HOME/rhythmflow-542final"
review_out=$(mktemp -d "$base/eval/contribution-cpu-review.XXXXXX")
CUDA_VISIBLE_DEVICES= "$py" -B -m unittest discover -s experiments -p 'test*.py' -v
CUDA_VISIBLE_DEVICES= "$py" -B experiments/contribution_stitching_audit.py \
  --data "$base/data/processed/unified" --out "$review_out/stitching.json"
git diff --check
```

Expected regression count: 30 (nine original plus 21 contribution tests).
The synthetic integration audit checks actual skeleton geometry, not model quality.
The verified inference environment was torch 2.6.0+cu124 on a Tesla V100-PCIE-16GB.
No CPU audit command launches inference.

## Frozen protocols and checkpoints

- Generator EMA step 254000 / bridge step 100000:
  SHA-256 ae8034cc69bb68a8d421f268b9b573c8fcb7b45a24f8b4fab8327afa3be95445.
- Prior step 10000:
  SHA-256 63e2b25707bc9e580748b0b0d139270838c0483981009a8af26a2781912d28bf.
- Read-only checkpoint directory:
  /gpfs/accounts/eecs542f26s001_class_root/eecs542f26s001_class/hnyu/542final/weights.
- A manifest: eval/contribution-noise-width-v1/plan/noise_width_assignment.csv;
  SHA-256 321566078ab90b52ca79de13efef7860a88729e2b38354f0c58fd1568b852982.
- B manifest: eval/contribution-prompt-seams-v2/plan/prompt_seam_assignment.csv;
  SHA-256 f2b3c95bf0c8252a6e254d5f5655e72f3c0d57339bf26e99bb3f9663aa10f522.
- C manifest: eval/targeted-4826a6f.B2PJd4/music_plan/beat_plan.csv;
  SHA-256 acb1a1e2e8aa4d515d02cd812fb8d744ea6e1f7ce64d23c0e2206aeb860ab3f4.
- Source base: c014b848b34537057bc48462864aa93286555a74; exact draft
  B/C inference-script hashes, packed input hashes, and Phi snapshot hashes are in
  released run metadata under docs/evaluation/contributions.

## A: CPU audit and statistics

```bash
CUDA_VISIBLE_DEVICES= "$py" -B experiments/contribution_audit_width.py \
  --run "$base/eval/contribution-noise-width-v1" \
  --archive "$base/eval/67022732/motion/lafan.csv" --out "$review_out/width-audit.json"
CUDA_VISIBLE_DEVICES= "$py" -B experiments/contribution_noise_width_summary.py \
  --metrics "$base/eval/contribution-noise-width-v1/merged-v1/noise_width_metrics.csv" \
  --diversity "$base/eval/contribution-noise-width-v1/merged-v1/noise_width_diversity.csv" \
  --assignment "$base/eval/contribution-noise-width-v1/plan/noise_width_assignment.csv" \
  --out "$review_out/width-statistics"
```

Expected 107,136 metric rows and 35,712 diversity rows, 2,232 windows per gap,
13 LaFAN1 Subject 5 sequences, gaps 5/15/30/45, seeds 0/1/2, four initializations,
null actions, five Euler steps. Ordinary metrics balance source sequences;
NPSS retains spectral-power weighting through ratios of numerator/denominator
sums. Paired NPSS resamples the same complete source clusters on both sides.
Do not pool these summaries with historical window-weighted seed-0 means.

Albergo reference: https://proceedings.mlr.press/v235/albergo24a.html, Section 4.1,
PDF page 6; verified PDF SHA-256
73fc7ee05b91afa0dc363c267e94c02952722aeb9040da050b0ffd86c038c02d.
The binary initialization is inspired, not a trained-model reproduction.
The hand ramp uses sqrt(min(distance,59)/59); absolute scales are not RMS-matched.
Stored curve fit provenance is unresolved. See width_specification.csv.

## B: CPU audit and statistics

```bash
CUDA_VISIBLE_DEVICES= "$py" -B experiments/contribution_audit_prompt.py \
  --run "$base/eval/contribution-prompt-seams-v2/rotation-full-v1" \
  --data "$base/data/processed/unified" --out "$review_out/prompt-audit.json"
CUDA_VISIBLE_DEVICES= "$py" -B experiments/contribution_prompt_seams_summary.py \
  --summary "$base/eval/contribution-prompt-seams-v2/rotation-full-v1/prompt_seam_summary.csv" \
  --stages "$base/eval/contribution-prompt-seams-v2/rotation-full-v1/prompt_seam_stage_metrics.csv" \
  --expected-prompts 32 --out "$review_out/prompt-statistics"
```

Expected 288 summaries / 1,440 stage rows, 32 distinct authored scenarios,
five stages, five fixed body assignments, three seeds and three stitching methods.
Each clip is 284 frames at 30 FPS. Overwriting/crossfade share independently
sampled proposals; bridge shares the first proposal and conditions later windows.
Crossfade uses native local-rotation SLERP/root LERP over four frames, preserving
bone lengths. Original world-joint crossfade remains a separate diagnostic.
Summary seams include entry/exit; stage seam diagnostics are exit-only.
All five dials use per-dataset training quantiles, unlike historical global
non-level calibration. CSV labels retain v1; only the frozen v2 population is primary.

The audit reports 30 missing earlier nonzero-seed raw trajectories rather than
regenerating them; all 288 metric rows are present. It checks 258 saved trajectories.
The seed-0 representative comparison is HOME-only at
contribution-prompt-seams-v2/previews-primary-v1/prompt00_comparison.mp4.

## C: boundary-safe CPU audit and statistics

```bash
CUDA_VISIBLE_DEVICES= "$py" -B experiments/contribution_audit_boundary.py \
  --run "$base/eval/contribution-temporal-boundary-v2/full-v1" \
  --out "$review_out/temporal-cache-audit.json"
CUDA_VISIBLE_DEVICES= "$py" -B experiments/contribution_audit_temporal_statistics.py \
  --run "$base/eval/contribution-temporal-boundary-v2" \
  --out "$review_out/temporal-statistical-audit.json"
CUDA_VISIBLE_DEVICES= "$py" -B experiments/contribution_temporal_summary.py \
  --run "$base/eval/contribution-temporal-boundary-v2/full-v1" \
  --scoring-support unwrapped_suffix --subset matched \
  --out "$review_out/temporal-primary"
```

Repeat the final CPU summary into fresh directories for --subset all and/or
--scoring-support both_segments to reproduce the other three sensitivity tables.
There are 1,200 corrected metric rows (600 per support), 8,160 reused residual
rows, 20 sequences / 68 windows / three seeds / shifts 15 and 30; matched donor
subset 16 sequences / eight tracks. Only two sequences / one track retain finite
beat association after the unchanged beat event rule. No correlation is reported.
The original full-v1 whole-window synchronization/acceleration remains diagnostic.
All 60 corrective joint/audio NPZ caches are retained in HOME for CPU reuse.

## CPU figures and compact exports

```bash
CUDA_VISIBLE_DEVICES= "$py" -B experiments/contribution_figures.py \
  --width "$review_out/width-statistics/noise_width_aggregate.csv" \
  --seams "$review_out/prompt-statistics/prompt_seam_aggregate.csv" \
  --out "$review_out/figures"
CUDA_VISIBLE_DEVICES= "$py" -B experiments/contribution_temporal_figure.py \
  --table "$review_out/temporal-primary/temporal_aggregate.csv" --out "$review_out/figures"
CUDA_VISIBLE_DEVICES= "$py" -B experiments/contribution_export.py \
  --base "$base/eval" --out "$review_out/compact"
CUDA_VISIBLE_DEVICES= "$py" -B experiments/contribution_export_temporal.py \
  --base "$base/eval" --out "$review_out/compact/temporal"
```

PDF is vector; PNG is 300 DPI. Released B filenames are aliases of
prompt_seam_control and prompt_seam_attribute_hits. Exports intentionally omit
raw motion/audio, model weights, environments, caches and logs. Compact audit
and plan metadata additionally copied for release are identified in the manifest.
All new statistical intervals use 1,000 draws, seed 2026, no multiplicity correction.

## Archival inference commands: do not rerun completed jobs

The three contribution_*_job.sh scripts document the completed resource setup
(single 16 GB V100, HOME outputs). They default to smoke mode. Full evaluation
required RF_WIDTH_SMOKE=0, RF_SEAM_SMOKE=0 or RF_TEMPORAL_SMOKE=0, respectively,
and explicit fresh RF_*_OUT and RF_CHECKOUT. A used RF_WIDTH_GAP=5/15/30/45;
all runs reused completed smoke outputs via RF_*_REUSE. C boundary correction
used RF_TEMPORAL_BOUNDARY pointing to the original full-v1, skipping all base
references and reusing valid residuals. See accounting for actual job IDs and
runtimes. No inference or training command is part of the CPU reproduction above.

Measured complete A gap shards took 633–656 allocated seconds each; corrected
B full allocation 323 seconds; C corrective full 71 seconds plus 23-second smoke.
These measurements include startup and are not hardware-independent guarantees.
All recorded contribution allocations together total 3,436 GPU-seconds.

## Paper and Overleaf review gate

Do not run synchronization until the user independently reviews and approves
scientific paper revisions. No paper files changed in this release. No authenticated
Overleaf clone is available on Great Lakes. After approval and actual paper revision,
the user's Mac workflow is:

```bash
cd ~/Code/542final
git switch main
git pull --ff-only
git -C ~/Code/542final-overleaf pull --ff-only
bash scripts/sync-paper.sh push ~/Code/542final-overleaf
git -C ~/Code/542final-overleaf diff --cached --check
git -C ~/Code/542final-overleaf diff --cached
```

Compile and review the synchronized source before committing/pushing Overleaf;
see docs/paper-workflow.md. This workflow has not been executed here. GitHub's
paper build triggers on paper/workflow changes, not this evaluation-only release.

## Release serialization

The HOME inference/statistical artifacts retain their original bytes. Git CSV
release copies use LF line endings to pass whitespace checks; all parsed rows
match the source artifacts exactly. Source and release hashes are distinct in
export provenance and the release manifest. Original CRLF publication copies
are additionally archived at HOME eval/contribution-release-original-crlf-v1.tar.gz.
Bootstrap byte-identity claims compare original HOME tables to original HOME
replays, not normalized Git copies. Frozen assignment hashes identify the HOME
source CSV; the Git copy has LF line endings and its own manifest hash.
