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

The primary table uses the own-track bootstrap on the BPM- and beat-count-matched subset of run 2811. The crossover equals own-minus-swapped lock for own-conditioned motion minus that same difference for swapped-conditioned motion. Own-arm acceleration is relative to matched real motion. Brackets are pointwise 95% CIs.

| Model | Bounce-lock crossover | Valid source sequences / tracks | Own-arm acceleration ratio |
| --- | ---: | ---: | ---: |
| RhythmFlow mix 0.2 | 0.164 [-0.039, 0.386] | 16 / 8 | 2.577 [0.830, 5.063] |
| Bailando | -0.006 [-0.158, 0.149] | 16 / 8 | 1.018 [0.301, 2.092] |

Bailando's crossover interval includes zero. Its paired crossover difference versus RhythmFlow is −0.169 [−0.377, 0.062]. Its correctly conditioned acceleration is lower by 0.527 cm/frame² [0.352, 0.705] on paired own-track clusters. The released Bailando actor-critic configuration uses target test music during its training stage. Its audio-only inputs, fixed initialization codes, and greedy decoding differ from RhythmFlow's source-action-conditioned beat-shaped noise. These comparisons describe synchronization and second differences under the evaluated settings. Perceptual musicality remains untested.

The [music figure](figures/external_music_sync_roughness.pdf) and [full aggregate CSV](external_music.csv) report paired absolute metrics, own/swapped contrasts and source-sequence sensitivity analyses. EDGE music evaluation remains pending. This release includes no EDGE metric rows.

## Reproduction

Run the paired prompt and music audits on the saved inference CSVs, pass their outputs to `experiments/ext_publish_tables.py`, then run `experiments/ext_baseline_figures.py` against the resulting aggregate tables. Existing tokenizer and LaFAN1 comparison tables are [here](external_tokenizers.csv) and [here](external_lafan1.csv), respectively.
