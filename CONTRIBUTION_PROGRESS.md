# RhythmFlow contribution progress and resumption record

## Current state

A, B, C and Contribution 2 evidence audit are complete within the documented
inference-only scope. All GPU jobs are terminal, no new inference is required.
This file supersedes the earlier active-B/pending-C checkpoint. LaTeX scientific
claims and Overleaf remain unchanged until independent review. No training or
fine-tuning occurred. See CONTRIBUTION_EVIDENCE.md for all final numeric tables.

## Verified paths

- HOME checkout: /home/hnyu/rhythmflow-542final/external-baseline-review.f1W9Rb/checkout
- Source base: c014b848b34537057bc48462864aa93286555a74
- Python: /home/hnyu/.venvs/rhythmflow-542final/bin/python
- Data: /home/hnyu/rhythmflow-542final/data/processed/unified
- Evaluation root: /home/hnyu/rhythmflow-542final/eval
- Read-only generator: /gpfs/accounts/eecs542f26s001_class_root/eecs542f26s001_class/hnyu/542final/weights/generator.pt
- Read-only prior: /gpfs/accounts/eecs542f26s001_class_root/eecs542f26s001_class/hnyu/542final/weights/prior.pt

Generator SHA-256 ae8034cc69bb68a8d421f268b9b573c8fcb7b45a24f8b4fab8327afa3be95445;
prior SHA-256 63e2b25707bc9e580748b0b0d139270838c0483981009a8af26a2781912d28bf.
Generator step 254000, bridge step 100000, EMA; prior step 10000.
No independently verified Stage 1 EMA is available.

## Completed artifacts (paths relative to evaluation root)

| Scope | Primary artifacts | Validated counts / outcome |
| --- | --- | --- |
| A | contribution-noise-width-v1/plan, merged-v1, statistics-v1, figures-v2 | 107,136 metrics; 35,712 diversity rows; 13 sequences; all gaps; hand ramp wins gap-5 L2P pointwise, not universal stored-curve superiority |
| B | contribution-prompt-seams-v2/plan, rotation-smoke-v1, rotation-full-v1, statistics-v1 | 288 summaries; 1,440 stages; 32 distinct prompts; bone-preserving crossfade; bridge smoother but only 27.9% target hits |
| B raw audit | contribution-prompt-seams-v2/independent-trajectory-audit-v1.json | 258 saved trajectories checked; 30 earlier nonzero-seed raw trajectories unavailable, metrics complete |
| B representative | contribution-prompt-seams-v2/previews-primary-v1/prompt00_comparison.mp4 | CPU-rendered three-method CFR, 284 frames, 30 FPS, 9.466667 seconds; HOME only |
| C original | contribution-temporal-shift-v1/plan, full-v1, source | 2,856 original trajectories; 8,160 valid residual rows; wrapped music metrics retained as diagnostics |
| C correction | contribution-temporal-boundary-v2/plan.json, smoke-v1, full-v1 | 2,040 necessary shifted-control replays; 1,200 corrected scores; 60 saved NPZ caches for CPU reuse |
| C statistics | contribution-temporal-boundary-v2/statistics-{primary,segments}-{matched,all}-v1 | Both temporal supports and donor subsets; four byte-identical replays; association unavailable: 2 sequences, 1 track |
| C CPU audit | contribution-temporal-boundary-v2/cpu-score-replay-audit-v1.json, independent-statistical-audit-v1.json | Zero cache-score difference; 2,304 point estimates reproduced within 1.78e-15 |
| Codes | contribution-code-statistics-v2 | Nominal bitrate and descriptive cache entropy; builder checkpoint unverified |
| Accounting | contribution-gpu-accounting-final-v1 | 3,436 allocated GPU-seconds, all jobs terminal |
| Tests | contribution-final-cpu-tests-v1.txt | 30 tests pass: 9 original + 21 contribution tests |
| Historical notes | contribution-final-document-history-v1; contribution-handover-20261209T223347Z | Earlier audit/progress and immutable handover archive preserved |

## Terminal Slurm records

| Job | State | GPU seconds |
| --- | --- | --- |
| 691463 | COMPLETED | 45 |
| 691891 | COMPLETED | 640 |
| 693162 | COMPLETED | 633 |
| 693164 | COMPLETED | 647 |
| 693165 | COMPLETED | 656 |
| 691945 | COMPLETED | 205 |
| 694571 | CANCELLED by 114513902 | 0 |
| 694994 | COMPLETED | 111 |
| 694995 | COMPLETED | 323 |
| 694767 | COMPLETED | 15 |
| 699535 | COMPLETED | 67 |
| 702807 | COMPLETED | 23 |
| 703293 | COMPLETED | 71 |

Total 0.954444 allocated GPU-hours on a single 16 GB V100; not accelerator-active
time, and not the entire project's historical GPU use. No job should be resubmitted.

## Release and resumption instructions

Repository-facing data are under docs/evaluation/contributions; new PDF/PNG
figures under docs/evaluation/figures/contribution_*. Raw data, weights, videos,
proposal arrays, caches, Slurm logs and handover archives remain HOME-only.
Original checkpoints and historical result directories are unchanged.

1. Read CONTRIBUTION_EVIDENCE.md and CONTRIBUTION_IMPLEMENTATION_AUDIT.md.
2. Use experiments/CONTRIBUTION_REPRODUCTION.md for CPU-only reanalysis into
   fresh directories; do not overwrite existing runs or resubmit jobs.
3. Review the release manifest and complete staged diff; preserve teammate commits.
4. Publish only the validated source, compact tables, figures and English evaluation
   documentation. No paper revision is included in this release.
5. After independent scientific review, decide whether to revise paper claims.
   Overleaf synchronization is pending and must use the established Mac workflow;
   no authenticated Overleaf clone exists in this HOME checkout.

Unresolved: stored curve fit ancestry, code-cache builder hash, Stage 1 EMA,
longer-motion C beat association, Qin local seam comparison and SAN/R2ET training.
No additional training is authorized; these are limitations/future work, not hidden
incomplete rows of the completed A/B/C evaluations.
