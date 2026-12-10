# External baseline results

The [external baseline protocol](external_baselines.md) records checkpoint hashes, sample keys, matched controls, and protocol differences. The external comparisons use published checkpoints and the RhythmFlow evaluation metrics.

## Prompt conditioning

The pooled hit rates below use 139 fixed source windows, seeds 0–2, and the subset requesting each dial. Each external model has 417 requested rows per prompt form. Intervals are pointwise 95% sequence-clustered bootstrap CIs. Missing short clips are excluded from the effective numerator and denominator. The figure and CSV retain the matched four RhythmFlow controls.

| Model | Prompt | Energy | Travel | Level | Reach | Upper/lower |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| RhythmFlow no text | control | 31.7 [24.3, 38.0] | 23.6 [18.8, 28.8] | 13.8 [10.1, 17.5] | 36.6 [29.4, 44.3] | 30.6 [25.2, 36.6] |
| RhythmFlow Phi text | control | 49.7 [41.3, 57.7] | 69.6 [63.8, 75.7] | 33.7 [27.3, 39.4] | 37.5 [30.4, 45.0] | 40.8 [34.8, 47.2] |
| RhythmFlow caption-only retrieval | control | 51.3 [42.3, 60.3] | 62.1 [53.7, 70.6] | 29.3 [22.9, 36.0] | 45.0 [37.2, 52.8] | 39.9 [33.3, 46.5] |
| RhythmFlow oracle actions | control | 45.3 [37.0, 54.0] | 72.2 [64.4, 79.6] | 35.7 [28.6, 43.4] | 40.8 [33.7, 48.2] | 39.6 [33.3, 45.9] |
| MDM | verbatim | 15.3 [10.7, 20.7] | 18.1 [11.0, 25.6] | 24.9 [18.5, 31.3] | 23.9 [18.8, 29.4] | 22.5 [16.2, 28.8] |
| MDM | rephrased | 14.0 [9.0, 19.0] | 18.1 [11.0, 25.3] | 16.5 [11.8, 21.2] | 25.2 [19.7, 30.8] | 20.1 [15.3, 25.2] |
| T2M-GPT | verbatim | 40.4 [32.7, 48.5] | 31.7 [24.3, 39.5] | 18.5 [12.8, 24.9] | 12.9 [8.7, 17.2] | 26.1 [20.3, 31.8] |
| T2M-GPT | rephrased | 29.7 [22.3, 37.0] | 27.5 [20.7, 34.6] | 23.7 [17.0, 30.8] | 21.4 [15.2, 27.7] | 23.6 [18.0, 30.0] |
| MotionGPT | verbatim | 33.0 [26.3, 40.3] | 32.5 [25.7, 39.3] | 24.6 [17.8, 31.3] | 23.9 [19.1, 29.0] | 21.0 [15.9, 26.1] |
| MotionGPT | rephrased | 28.0 [21.3, 35.7] | 35.6 [29.1, 42.7] | 23.4 [17.5, 29.6] | 18.0 [12.6, 22.8] | 24.2 [18.8, 29.6] |

Values are percentages. [Absolute hit rates figure](figures/external_prompt_hit_rates.pdf) · [Paired Phi comparison figure](figures/external_prompt_paired.pdf) · [Per-dataset statistics and finite denominators](external_prompt.csv) · [Trajectory coverage](external_prompt_coverage.csv).

All six external model/form combinations have lower pooled point estimates than Phi across the five dials. The paired travel intervals exclude zero for all six comparisons. On the paired rephrasing comparison, T2M-GPT reach improves by 9.1 pp [2.4, 15.9] and energy declines by 10.3 pp [3.0, 18.2]. MotionGPT reach declines by 6.8 pp [1.3, 12.9]. Rephrasing yields no consistent improvement. These are cross-domain results using HumanML3D checkpoints and 22-joint outputs. In particular, level depends on dataset-specific rank calibration and body/floor conventions. The historical GT-dial retrieval arm remains diagnostic.

## AIST++ music conditioning

The full external comparison uses the fixed AIST++ assignments from run 2811: 20 test sequences, 68 source windows, ten own tracks, and BPM/beat-count-matched donor tracks where available. EDGE job 158153 scored 120 rows (two audio conditions × three seeds × 20 sequences); 119 trajectories were generated in the full job and one verified smoke trajectory from job 124426 was reused. The full plan has 16 `matched`, two `nearest_valid`, and two `insufficient_interior_beats` sequences. The primary table filters to `donor_fallback=matched`, leaving 16 sequences and eight own-track clusters. Track-cluster bootstrap intervals use 1,000 percentile draws with seed 2026; sequence-cluster intervals are a sensitivity analysis. The crossover is the own-conditioned motion's own-minus-swapped beat-lock contrast minus the same contrast for swapped-conditioned motion. Acceleration ratio is relative to matched real motion; absolute acceleration is reported in cm/frame². Brackets are pointwise 95% CIs.

| Model | Bounce crossover [95% CI] | Foot crossover [95% CI] | Body crossover [95% CI] | Rows / sequences / track clusters | Own-arm acceleration ratio [95% CI] | Own-arm acceleration (cm/frame²) [95% CI] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| RhythmFlow mix 0.2 (run 2811) | 0.164 [-0.039, 0.386] | 0.082 [-0.051, 0.277] | 0.019 [-0.038, 0.075] | 48 / 16 / 8 | 2.577 [0.830, 5.063] | 0.863 [0.703, 1.042] |
| EDGE (job 158153) | 0.233 [-0.127, 0.569] | 0.253 [-0.022, 0.570] | 0.102 [-0.007, 0.203] | 48 / 16 / 8 | 6.260 [1.575, 12.303] | 1.797 [1.541, 2.128] |
| Bailando (job 119228) | -0.006 [-0.158, 0.149] | 0.115 [-0.122, 0.379] | -0.033 [-0.233, 0.149] | 16 / 16 / 8 | 1.018 [0.301, 2.092] | 0.337 [0.219, 0.473] |

| Paired difference | Bounce-lock crossover [95% CI] | Own-arm acceleration ratio [95% CI] | Own-arm acceleration (cm/frame²) [95% CI] |
| --- | ---: | ---: | ---: |
| EDGE minus RhythmFlow | 0.069 [-0.372, 0.389] | 3.683 [0.765, 7.387] | 0.934 [0.740, 1.133] |
| EDGE minus Bailando | 0.238 [-0.151, 0.630] | 5.242 [1.268, 10.243] | 1.460 [1.159, 1.757] |

All nine track-cluster within-model bounce, foot, and body crossover intervals include zero, and both paired bounce-crossover differences include zero. Under sequence clustering, the bounce-crossover intervals are RhythmFlow 0.164 [0.006, 0.339], EDGE 0.233 [-0.061, 0.494], and Bailando -0.006 [-0.153, 0.158]; the positive RhythmFlow interval therefore depends on the cluster unit. Neither paired bounce-crossover difference establishes a difference between EDGE and its comparators. EDGE has higher own-arm acceleration than either comparator on track-cluster intervals, indicating rougher generated motion under this metric. The primary paired EDGE analyses use 48 seed rows across 16 sequences and eight tracks; Bailando is deterministic and contributes only 16 original rows per arm. Repeated seed labels used to pair Bailando with stochastic rows do not represent additional independent Bailando samples. The per-row [EDGE metrics](external_edge_metrics.csv), [coverage table](external_edge_coverage.csv), and [machine-readable provenance audit](external_edge_audit.json) record all assignments and missing scores. The [music figure](figures/external_music_sync_roughness.pdf) plots crossover, acceleration ratio and absolute acceleration. The [aggregate CSV](external_music.csv) also includes all-assignment and sequence-cluster sensitivity results.

The audio contracts differ: EDGE uses the native Jukebox frontend and 5-second overlapping windows; RhythmFlow uses beat-shaped noise and fixed source actions; Bailando uses native audio features, fixed initialization codes, and greedy decoding. The released Bailando actor-critic configuration used target test music during its training stage. These are metric-matched test comparisons, not identical conditioning protocols. All EDGE rows are scored against both aligned own and donor tracks at the manifest's source start and 30 fps. Two sequences with fewer than six interior beats have undefined lock metrics and are excluded from lock-specific estimates; acceleration remains available. Perceptual musicality remains untested.

## Reproduction

Run the paired prompt and music audits on the saved inference CSVs, pass their outputs to `experiments/external/ext_publish_tables.py`, then run `experiments/external/ext_baseline_figures.py` against the resulting aggregate tables. Existing tokenizer and LaFAN1 comparison tables are [here](external_tokenizers.csv) and [here](external_lafan1.csv), respectively.
