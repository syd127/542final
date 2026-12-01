# Targeted test evaluation supplement

These aggregate results come from Great Lakes run **2811**, which used inference commit `4826a6f59fcce7bdde69716bf2dd0dc4a487a6d0`. [The final evaluation summary](../../FINAL_EVALUATION_SUMMARY.md) specifies the frozen samples, checkpoints, expected output counts and reproduction commands. [The provenance audit](../../EVALUATION_PROVENANCE.md) describes checkpoint and preprocessing evidence.

## Statistical tables

| Table | Aggregate rows | Scope |
| --- | ---: | --- |
| [Caption retrieval](retrieval.csv) | 270 | Requested-dial hit rates and paired contrasts with archived Phi text, no-text and oracle arms. The archived `retrieval_gt_dial` arm used ground-truth dials and remains a diagnostic. |
| [Motion reconstruction](motion.csv) | 370 | Paired motion fidelity, code recovery, articulation spectra, roughness and noise-seed diversity. Wrong-action contrasts include donor-specific and pooled estimates. |
| [Cross-skeleton transfer](transfer.csv) | 520 | Per-dial Spearman correlations and paired effects across all eight source-to-target cells, including simulations with each wrong donor and the CPU direct-retarget control. |
| [Music conditioning](music.csv) | 2,244 | All-plan and matched-only effects, including AIST++ sequence-cluster sensitivity, FineDance family strata and the three beat-noise mixes. |

`source_run` identifies the condition or result provenance. In the retrieval table, `reference_run` identifies the archived comparison arm. The other paired tables use controls generated or scored under run 2811. `n_rows` is the number of candidate observations in the contrast or arm, `n_valid` is the number contributing a finite value or paired effect, `n_sequences` counts distinct source sequences, and `n_units` counts bootstrap clusters. In transfer, counts are source windows per arm even when combining donor-specific correlations. Deterministic retarget rows use seed -1 and pair to their source window. The `pairing_key` column describes the join, including fields used only by the wrong-donor arms. `bootstrap_unit` identifies the resampling unit. Hit rates are fractions in the CSVs.

Intervals are pointwise 95% percentile bootstrap intervals, with 1,000 draws and seed 2026. AIST++ music uses own-track clustering for the primary analysis. Other datasets and the AIST++ sensitivity analysis use original source sequences. Shared transfer targets and reused donors can induce dependence across clusters. The four CSVs are byte-identical to the locally audited aggregates. The release contains summary statistics and derived plots. Dataset files, sample identifiers, captions, per-window predictions and raw media remain local.

## Figures

[Vector PDF](retrieval_motion_effects.pdf)

![Paired hit-rate and spectral-distance effects with pointwise confidence intervals](retrieval_motion_effects.png)

**Figure 1. Caption retrieval and articulation spectra.** The left panel compares caption-only retrieval with archived Phi text on the same windows and explicit dial requests. The right panel compares wrong-action with correct-action articulation spectra, pooling the three reviewed donor assignments within source sequences. Lower spectral distance indicates closer normalized frequency power.

[Vector PDF](matched_music_effects.pdf)

![Matched music crossover and acceleration effects with pointwise confidence intervals](matched_music_effects.png)

**Figure 2. Beat specificity and motion roughness.** The left panel compares own-track versus swapped-track noise using the difference between own- and swapped-track bounce lock on each trajectory. The right panel compares own-track noise with ordinary noise on absolute acceleration. Both panels use the matched subset and the primary cluster unit for each dataset. The panels use different control conditions.

The matched Stage 1 keyframe comparison remains pending an independently verified Stage 1 EMA checkpoint. The articulation scores use handcrafted spectral features. Perceptual musicality and learned-feature FID/FMD remain unevaluated.
