# Contribution publication figures

All figures are new paths, preserving historical publication assets. Each is
vector PDF plus 300-DPI PNG; English labels use consistent typography/colors.
Shading/error bars are pointwise 95% clustered bootstrap intervals (1,000 draws,
seed 2026), without multiplicity adjustment. No learned-feature FID/FMD is plotted.

| Figure | Caption / conditions / data source | Interpretation |
| --- | --- | --- |
| [Noise fidelity PNG](../figures/contribution_noise_width_fidelity.png), [PDF](../figures/contribution_noise_width_fidelity.pdf) | LaFAN1 Subject 5 fixed-checkpoint initialization sensitivity: L2P/L2Q, power-weighted NPSS and handcrafted articulation spectrum across gaps 5/15/30/45; null actions; 107,136 metric rows; 13 sequence clusters. noise_width_aggregate.csv | Hand ramp is slightly better at five-frame L2P; the stored curve has lower L2P at longer tested gaps. Not matched-training superiority. Log axes are labeled. |
| [Noise quality PNG](../figures/contribution_noise_width_quality.png), [PDF](../figures/contribution_noise_width_quality.pdf) | MPJPE, seam acceleration, whole-clip acceleration and seed diversity from the same A protocol; 35,712 diversity rows; same source CSV | Width affects fidelity, roughness and diversity; scale is not RMS-matched. All observed-frame landing errors are zero and tabulated. |
| [Prompt seams PNG](../figures/contribution_prompt_seams.png), [PDF](../figures/contribution_prompt_seams.pdf) | Overwrite, rotation SLERP/root LERP crossfade and bridge; 32 prompts, three seeds, four-frame overlap, 284 frames at 30 FPS; 288 summaries, prompt-cluster CIs. prompt_seam_aggregate.csv | Bridge improves measured seams over these fixed baselines; absolute target adherence remains low. |
| [Prompt attributes PNG](../figures/contribution_prompt_attributes.png), [PDF](../figures/contribution_prompt_attributes.pdf) | Five explicit stage-target dials, same B population and paired conditioning; per-dataset training quantiles. prompt_seam_aggregate.csv | Separate dials expose limitations; not a general language-faithfulness test or the historical prompt protocol. |
| [Temporal boundary PNG](../figures/contribution_temporal_boundary.png), [PDF](../figures/contribution_temporal_boundary.pdf) | Coupled versus position-aligned shift, alpha 0.2, 15/30 frames; nonwrapped articulation residual and continuous-suffix acceleration; matched 16 sequences / 8 tracks, 48 seed rows per condition. temporal/primary-matched_temporal_aggregate.csv | Absolute-position intervention changes temporal sensitivity. Beat-association estimate unavailable (2 sequences, 1 track); no causal claim. |

Reproduce A/B with experiments/contribution_figures.py and C with
experiments/contribution_temporal_figure.py; exact commands and source paths are
in experiments/CONTRIBUTION_REPRODUCTION.md. The release filenames for B are
aliases of prompt_seam_control and prompt_seam_attribute_hits, with unchanged
PDF/PNG bytes. Existing 14 publication figure groups are not regenerated.
