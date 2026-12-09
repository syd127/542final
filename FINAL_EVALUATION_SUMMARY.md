# RhythmFlow final evaluation status

Archived inference run **67022732** remains immutable. The CPU correction bundle is at `$HOME/rhythmflow-542final/eval/evaluation-67022732-cpu-corrections-v1`. All 44 original artifacts in the pre-correction inventory matched their recorded SHA-256 hashes. The checkpoints also matched their recorded hashes. The CPU correction preceded targeted GPU inference in Slurm job 2811. The new run used existing weights with no training or fine-tuning. The pre-correction report is preserved as `historical_report_original.md` in the bundle.

## Status

| Scope | Status | Evidence or next result |
| --- | --- | --- |
| Archived test evaluation | Historical inference | Original checkpoint-tagged rows and confidence intervals remain available. The prior four evaluation jobs completed in archived accounting. The two historical GPU allocations total 1,184 seconds. |
| Retrieval | Verified GPU inference | 139 original captions, 417 seed assignments and 417 generated windows audited. Archived retrieval is relabeled `retrieval_gt_dial` in copied tables. |
| Motorica provenance | CPU-replayed and partially unresolved | Packed normalization and prior audio fits replay exactly. Dial quantiles agree within tolerance with Motorica included. Historical bridge fit, builder commits, code cache ancestry and training logs remain unverified. |
| Keyframes | Implemented, CPU-verified and recomputed | Checkpoint–sampler guard, main versus diagnostic tables and estimated absolute seam acceleration from existing rows. A matched Stage 1 Gaussian comparison is blocked by the missing verified checkpoint. |
| Wrong donors | Verified GPU inference | Wrong-action motion, corrected transfer and tempo-matched music outputs passed pairing and assignment validation. |
| Visuals | CPU-verified | Six CFR MP4 previews each contain 60 frames, exactly 2 seconds of video and sample-exact audio. |
| Distribution | Recomputed and verified | Archived handcrafted metrics and preview spectra remain available. Run 2811 adds test-wide correct, wrong and no-action articulation spectra and seed diversity. Learned-feature FID/FMD remains unavailable. |

The targeted inference checkout was clean at published commit `4826a6f59fcce7bdde69716bf2dd0dc4a487a6d0`. The [release tables and figures](docs/evaluation/README.md) contain aggregate results for this run.

<a id="checkpoints-and-reference-protocol"></a>

## Experimental Setup

- Generator `weights/generator.pt` SHA-256 `ae8034cc69bb68a8d421f268b9b573c8fcb7b45a24f8b4fab8327afa3be95445`. EMA, Stage 1 step 254000, bridge step 100000, and `exclude=["motorica"]`.
- Prior `weights/prior.pt` SHA-256 `63e2b25707bc9e580748b0b0d139270838c0483981009a8af26a2781912d28bf`. Step 10000, LoRA rank 16, cache tag `bridge_loo`, and the same exclusion. Caption-only retrieval requires the cache and generator, with no Phi forward pass.
- Test sequences for AIST++, FineDance, Motorica, LaFAN1 and 100STYLE are 20 / 19 / 14 / 13 / 73. The archive has 278 motion windows, 139 caption windows, 386 source/target pairs per transfer method, 2,232 Subject 5 windows per LaFAN1 gap and 50 beat sequences. Most generators used 5 Euler NFE, 60 frames at 30 fps and seeds 0/1/2 where indicated below. Paired noise keys use source sequence ID, start frame and noise seed.
- The [provenance audit](EVALUATION_PROVENANCE.md) records exact fit counts, file hashes, replay evidence and unverified links. Both checkpoint settings exclude Motorica from gradient training. Packed normalization nevertheless includes Motorica. The validation selector can include 1,503 Motorica windows. The evidence supports the checkpoint configuration wording only.

## Baseline Comparisons

| Task | Local RhythmFlow controls | External comparison | Evidence |
| --- | --- | --- | --- |
| Motion tokenization | Correct-action reconstruction on AIST++ | Bailando VQ-VAE, MotionGPT tokenizer, T2M-GPT VQ-VAE | Local CPU evaluation on the same 40 windows. Compare within each joint space and report bitrate. |
| Keyframe in-betweening | LaFAN1 bridge, SLERP, zero velocity | Qin Two-Stage Transformers, Δ-Interpolator, Harvey TGcomplete | Author-reported L2P comparisons. Local seam measurements remain separate. |
| Text-to-motion | No text, Phi, caption-only retrieval, oracle actions | MDM, MotionGPT, T2M-GPT with verbatim and rephrased captions | Local inference on the 139 caption windows. See the per-dial finite pair denominators. |
| Music-to-dance | AIST++ own/swapped beat-shaped noise and ordinary noise | EDGE and Bailando own/swapped music | Local inference complete. EDGE uses its Jukebox frontend; Bailando uses test-music-exposed actor-critic weights. |
| Cross-skeleton transfer | Correct, wrong, no-action and same-body controls, direct joint-name retargeting | SAN and R2ET | Future work requiring compatible rigs and user-approved training. |

[External baseline results and figures](docs/evaluation/external_baseline_results.md) · [Checkpoint provenance and reproduction](docs/evaluation/external_baselines.md)

## Quantitative Results

<a id="targeted-test-evaluation"></a>

### Targeted test evaluation

Slurm job **2811** completed all five approved inference experiments using source commit `4826a6f59fcce7bdde69716bf2dd0dc4a487a6d0`. Results are under `$HOME/rhythmflow-542final/eval/targeted-4826a6f.B2PJd4`. The run used the checkpoints and test split documented above. The matched Stage 1 Gaussian sampler comparison remains pending verification of a separate Stage 1 EMA checkpoint.

| Experiment | Verified output rows | Noise seeds | Additional assignment settings | Stage wall time |
| --- | ---: | --- | --- | ---: |
| Caption-only retrieval | 417 (139 windows × 3) | 0, 1, 2 | Archived captions, assigned train donors, same target skeleton | 65 s |
| Wrong-action reconstruction with spectra | 2,502 (278 × 3 × 3) | 0, 1, 2 | Action donor seeds 101/202/303 | Shared 63 s |
| Correct and no-action motion with spectra | 1,668 fidelity + 1,112 diversity | 0, 1, 2 | Diversity compares seeds 1 and 2 with seed 0 using existing trajectories | Shared 63 s |
| Cross-skeleton transfer | 2,702 (386 × 7), including 386 CPU retarget rows | 0 | Donor seeds 101/202/303, target assignment seed 111 | 35 s |
| BPM and beat-count matched music | 1,250 sequence-level metric rows from 50 sequences and 218 source windows | 0, 1, 2 | Track seed 404, mix 0.1/0.2/0.3 | 147 s |

The targeted RhythmFlow evaluation used 316 allocated V100 seconds (0.0878 GPU-hours). The separate external baseline suite used 1,586 allocated GPU-seconds (0.4406 GPU-hours) across seven jobs, including 37 seconds for a failed EDGE attempt; six jobs succeeded and used 1,549 seconds (0.4303 GPU-hours). Full EDGE job 158153 used one V100 for 409 seconds. The external suite totals are allocated time, not measured accelerator utilization. The targeted 16 GB Tesla V100 allocation reported sampled maximum `gres/gpumem=1084M` and maximum `gres/gpuutil=76` for its batch step. These are accounting samples. The five outputs contain 9,651 total metric rows. Frozen assignments and checkpoint metadata match the reviewed values. The row audit found zero duplicate or unmatched required keys and zero nonfinite spectral distances. Contact skating is undefined for 12 rows in each correct/none arm and 36 wrong-action rows. The two AIST++ window groups with insufficient interior beats have undefined lock metrics. Captions without an explicitly requested dial are excluded from that dial's hit rate.

All new intervals are pointwise 95% percentile intervals from 1,000 bootstrap draws with seed 2026. Repeated draws stay within their original source sequence. AIST++ music uses own-track clusters as the primary analysis and reports sequence clustering as a sensitivity analysis. Across the tables, repeated targets, action donors or swapped tracks may induce dependence across clusters. Report estimates with this limitation and treat individual intervals as unadjusted for multiple comparisons.

### Caption-only retrieval

The new retrieval baseline uses caption text and eligible training donors. The three archived model arms and the GT-dial diagnostic use identical source windows, requested attributes and noise keys. Table entries are sequence-weighted. The final column is paired on `dataset,sequence_id,start,seed`, with each dial evaluated only when requested.

| Dial | Valid pairs / sequences | Caption-only hit rate, % [95% CI] | Archived Phi text, % | Archived Phi no text, % | Archived oracle, % | Caption-only minus Phi text, pp [95% CI] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Energy | 300 / 100 | 51.3 [42.3, 60.3] | 49.7 | 31.7 | 45.3 | 1.7 [-4.7, 8.3] |
| Travel | 309 / 103 | 62.1 [53.7, 70.6] | 69.6 | 23.6 | 72.2 | -7.4 [-16.2, 1.9] |
| Level | 297 / 99 | 29.3 [22.9, 36.0] | 33.7 | 13.8 | 35.7 | -4.4 [-10.8, 2.0] |
| Reach | 309 / 103 | 45.0 [37.2, 52.8] | 37.5 | 36.6 | 40.8 | 7.4 [2.3, 12.6] |
| Updown | 333 / 111 | 39.9 [33.3, 46.5] | 40.8 | 30.6 | 39.6 | -0.9 [-7.5, 5.4] |

The reach contrast favors caption-only retrieval in its pointwise interval. The travel, level and updown point estimates favor Phi text, and their intervals include zero. The energy interval also includes zero. The results do not establish a general advantage for caption-only retrieval. The archived oracle reach rate of 40.8% also indicates that exact action inputs alone offer limited reach control under this protocol. These experiments cannot isolate a single cause among action representation, decoding and dial calibration. The archived GT-dial diagnostic is retained separately in `retrieval.csv`.

### Action reconstruction and articulation spectra

Wrong-action contrasts match `dataset,sequence_id,start,seed,donor_seed`, using the same correct/none control for each wrong donor draw. Seed and donor effects are averaged inside each sequence. Correct-minus-none uses the same key without donor seed. Within a window the spectral metric compares the normalized root-relative articulation power distributions on their frequency grid using Wasserstein-1 in Hz.

| Dataset | Wrong-action pairs / sequences | Wrong minus correct MPJPE, cm [95% CI] | Wrong minus none MPJPE, cm [95% CI] | Wrong minus correct spectra, Hz [95% CI] | Correct minus none spectra, Hz [95% CI] |
| --- | ---: | ---: | ---: | ---: | ---: |
| AIST++ | 360 / 20 | 23.24 [14.91, 32.46] | 9.01 [3.73, 14.88] | -0.006 [-0.030, 0.017] | -0.010 [-0.046, 0.026] |
| FineDance | 342 / 19 | 15.16 [11.96, 18.64] | 4.81 [3.19, 6.65] | 0.025 [0.005, 0.048] | -0.039 [-0.073, -0.005] |
| Motorica | 252 / 14 | 17.29 [14.93, 19.77] | 5.01 [1.87, 8.23] | -0.002 [-0.025, 0.022] | -0.029 [-0.058, -0.001] |
| LaFAN1 | 234 / 13 | 90.56 [77.71, 103.34] | 19.74 [12.70, 26.81] | 0.064 [0.029, 0.103] | -0.047 [-0.080, -0.008] |
| 100STYLE | 1314 / 73 | 76.53 [70.41, 82.12] | 21.17 [16.71, 25.78] | 0.092 [0.075, 0.110] | -0.061 [-0.076, -0.045] |

Correct-action and no-action MPJPE agree with the archived results at the displayed two-decimal precision. Pooled wrong-action MPJPE remains higher than both controls under the corrected donor assignments. The donor-specific wrong-minus-none intervals include zero for LaFAN1 at donor seed 101 and Motorica at donor seed 303. The new wrong-action values are 43.04 / 33.31 / 37.59 / 117.72 / 92.14 cm in table order. The older wrong-action numbers below use the archived single donor rule. Spectral effects vary by dataset, including intervals spanning zero for wrong vs correct on AIST++ and Motorica. The handcrafted articulation metric measures the distribution of power over frequency. Learned-feature FID/FMD remains unavailable.

### Cross-skeleton transfer

Every corrected target excludes the source and all three action donors. Each cell uses paired source windows and fresh target controls (correct, three wrong donors, none, same-body, and CPU retarget). The table shows representative travel results. The full CSV contains all eight cells and five raw dials, each wrong donor separately and their mean Spearman correlation. CIs resample source sequences and recompute ranks for every draw. Pairing uses `dataset,transfer_target,sequence_id,start,seed` with `donor_seed` for wrong and the deterministic retarget row matched to its source with seed -1.

| Source → target | Windows / sequences | Correct Spearman rho [95% CI] | Correct minus wrong rho [95% CI] | Correct minus none rho [95% CI] |
| --- | ---: | ---: | ---: | ---: |
| AIST++ → FineDance | 40 / 20 | 0.767 [0.509, 0.911] | 0.798 [0.457, 1.089] | 0.637 [0.352, 0.910] |
| Motorica → FineDance | 28 / 14 | 0.855 [0.614, 0.958] | 0.903 [0.522, 1.148] | 0.862 [0.389, 1.266] |

Travel is retained under several corrected transfers. The direct retarget control reproduces travel ranks nearly exactly in these examples, and it has access to source motion. The evidence supports descriptor preservation given latent actions, with no motion quality or retargeting superiority conclusion from ranks alone. Historical transfer used different target assignments and a single wrong donor. Interpret historical results separately.

### BPM and beat-count matched music

The primary subset has 40 matched plans with a BPM gap of at most 10 and an interior beat-count gap of at most two. The 50-sequence analysis includes eight nearest-valid assignments and two insufficient-beat assignments. The table uses the paired own-minus-swapped crossover in bounce lock: each generated trajectory is scored against both tracks, then the difference in locks is compared across conditions. Absolute acceleration is paired against ordinary noise. Audio keys are `dataset,sequence_id,start,seed,track,donor_track,n_windows`.

| Dataset at mix 0.2 | Valid pairs / clusters | Crossover vs swapped [95% CI] | Crossover vs ordinary [95% CI] | Acceleration vs ordinary, cm/frame² [95% CI] |
| --- | ---: | ---: | ---: | ---: |
| AIST++ | 48 / 8 | 0.164 [-0.039, 0.386] | 0.087 [-0.028, 0.237] | 0.136 [0.109, 0.158] |
| FineDance | 48 / 16 | 0.578 [0.361, 0.806] | 0.287 [0.143, 0.458] | 0.126 [0.116, 0.135] |
| Motorica | 24 / 8 | 0.607 [0.275, 0.948] | 0.358 [0.134, 0.574] | 0.142 [0.123, 0.162] |

FineDance and Motorica retain positive own-track crossover effects in the matched subset at mix 0.2. The AIST++ own-track bootstrap intervals include zero. AIST++ sequence clustering gives 0.164 [0.006, 0.339] against swapped and 0.087 [-0.013, 0.210] against ordinary, using 48 pairs from 16 sequences. The AIST++ swapped interval is sensitive to cluster choice. Direct own-track bounce lock increases versus ordinary noise in all three matched subsets at mix 0.2, along with absolute acceleration. The mean acceleration effect versus ordinary rises from 0.025–0.031 cm/frame² at mix 0.1 to 0.308–0.337 cm/frame² at mix 0.3 across datasets. The historical mix-0.2 crossover with swapped tracks used different donors and windows. Even at matched tempo and count, beat-lock metrics measure synchronization and leave perceptual musicality unresolved.

### Targeted artifacts and reproducibility

| Path under the targeted run | Contents |
| --- | --- |
| `retrieval/`, `motion/`, `transfer/`, `bpm_matched_beats/` | Raw metric CSVs and checkpoint/run metadata. Music retains the evaluator's example joints NPZs. |
| `retrieval_plan/`, `donor_plan/`, `music_plan/`, `plans_manifest.json` | Frozen inputs, assignments and SHA-256 digests |
| `analysis-verified/{retrieval,motion,transfer,music}.csv` | Complete statistical tables, sample counts, paired keys, bootstrap units and source runs |
| `analysis-verified/retrieval_motion_effects.{pdf,png}` | Caption-only versus Phi text hit rates and wrong-minus-correct spectral effects |
| `analysis-verified/matched_music_effects.{pdf,png}` | Own-minus-swapped direct bounce lock and absolute acceleration at all three mix coefficients |
| `analysis-verified/audit.json`, `preservation.json` | Validation counts, expected nonfinite fields, independent statistical checks and artifact digests |
| `targeted.sbatch`, `slurm-2811.log`, `slurm-accounting.psv`, `stages.tsv` | Exact inference commands, device and software metadata, and actual runtime. Per-stage logs are stored alongside them. |

The GitHub release includes the four audited aggregate tables and two figures in [the evaluation supplement](docs/evaluation/README.md). The release music figure uses the matched crossover versus swapped and acceleration versus ordinary noise. The original plots listed above remain in the local run.

The audit independently verifies means via Python summation, mean bootstrap distributions via cluster-count weighting, transfer point estimates and a fixed subset of rank bootstrap replicates via SciPy, and every finite interval via independent percentile interpolation. A second CPU execution reproduced the audit JSON, four statistical CSVs and two 300-dpi PNGs byte for byte. All nine CPU regression tests and `git diff --check` passed. Recompute from the repository root with a fresh output directory.

```bash
RF="$HOME/rhythmflow-542final"
RUN="$RF/eval/targeted-4826a6f.B2PJd4"
PY="$HOME/.venvs/rhythmflow-542final/bin/python"
export CUDA_VISIBLE_DEVICES= OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLCONFIGDIR="$RUN/mpl"
"$PY" -IB experiments/eval_targeted_audit.py "$RUN" --historical "$RF/eval/67022732" \
  --out "$RF/eval/targeted-2811-audit-replay"
```

## Archived test results and corrected interpretation

These point estimates come from the archived results. They remain useful as checkpoint- and protocol-specific observations. The original run used a single sorted-sequence wrong-action donor rule. For AIST++, 20 of the 40 seed-0 wrong-action windows shared a label and 20 shared a track. The counts are separate; their intersection was not measured. 100STYLE shared labels for 128/146. Each donor sequence was used twice per source dataset. This establishes substantial donor structure. It does not provide results for the corrected donor assignments.

| Dataset | Correct actions MPJPE, cm | Historical wrong MPJPE, cm | No actions MPJPE, cm |
| --- | ---: | ---: | ---: |
| AIST++ | 19.80 | 38.97 | 34.02 |
| FineDance | 18.15 | 34.73 | 28.49 |
| Motorica | 20.30 | 37.47 | 32.58 |
| LaFAN1 | 27.16 | 124.17 | 97.98 |
| 100STYLE | 15.62 | 84.61 | 70.97 |

The archived transfer mean Spearman for AIST++ to FineDance was 0.419 correct, 0.280 wrong and 0.044 none. The wrong donor assignments in that result are historical. The old Motorica-to-Motorica target selection reused the source sequence twice. The corrected plan has no source–donor or target–source/donor sequence collisions.

The archived Phi text-only vs no-text travel hit rate was 69.6% vs 23.6%, and reach was 37.5% vs 36.6%. Oracle reach was 40.8%. These comparisons use the archived source windows and are unaffected by the retrieval relabel. The archived donor retrieval used hidden continuous GT dials and bins, including when choosing among equal-looking captions. Its hit rates cannot be used for a text-only baseline claim. The caption-only API matches exact ordered action words first, then action-word Jaccard overlap. Recognized comma-delimited attributes are ranked by explicit exact matches, fewer missing requested attributes and smaller ordinal distance. Omitted attributes contribute nothing. Unrecognized text contributes lexical action tokens, the first conflicting attribute per dial wins, and final ties use the smallest training sequence ID/start/row. Query ID, hidden bins and GT dials are absent from the API and the donor selection pathway.

### Keyframes

Bridge and SLERP form the primary short-window table. Gaussian condition, pin, guide and DNO from the bridge checkpoint are sampler diagnostics. The archived guide and DNO each cover one window per dataset. The new public entry points require an explicit diagnostic flag for Gaussian methods with a bridge checkpoint. A Stage 1 checkpoint supports matched condition and pin baselines under a common 2+2 mask, noise, NFE and metrics.

| Dataset | Bridge landing, cm | SLERP landing, cm | Bridge seam ratio | SLERP seam ratio | Bridge estimated seam, cm/frame² | SLERP estimated seam, cm/frame² |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| AIST++ | 0 | 0 | 1.76 | 0.83 | 1.185 [0.896, 1.472] | 0.776 [0.577, 0.961] |
| FineDance | 0 | 0 | 1.59 | 1.10 | 0.687 [0.590, 0.797] | 0.474 [0.409, 0.542] |
| Motorica | 0 | 0 | 1.61 | 0.69 | 1.134 [1.000, 1.258] | 0.554 [0.444, 0.665] |
| LaFAN1 | 0 | 0 | 1.84 | 1.31 | 1.302 [1.165, 1.461] | 0.974 [0.818, 1.131] |
| 100STYLE | 0 | 0 | 5.89 | 1.34 | 0.738 [0.662, 0.816] | 0.545 [0.467, 0.622] |

The 278 windows use `sequence_id,start,seed`, sequence bootstrap, 1,000 draws, seed 2026. Absolute whole-clip acceleration is archived. Absolute seam acceleration is estimated by multiplying archived seam ratios by the independently decoded CPU reference seam magnitude with the archived clamp and mask. The analogous whole-clip reconstruction agrees with the saved value to mean absolute error 0.00001469 and maximum 0.001854 cm/frame² across 2,790 rows. These are reconstructed seam values, with no generated-joint export for independent framewise confirmation. Raw acceleration ratios can be inflated by near-static references.

LaFAN1 retains zero velocity, SLERP and the bridge in the main benchmark. The archived Subject 5 L2P values for 5/15/30/45 frames were 1.523/3.694/6.600/9.329 for zero velocity, 0.373/1.249/2.316/3.447 for SLERP and 0.350/0.814/1.522/2.297 for bridge. All 24 archived numerical checks for zero velocity and SLERP fell within Ubisoft's expected ranges. [Ubisoft evaluation checks](https://github.com/ubisoft/ubisoft-laforge-animation-dataset/blob/master/evaluate_test.py)

#### Published LaFAN1 reference results

External L2P values are author-reported and have no paired intervals against RhythmFlow. The rows use LaFAN1 in-betweening, with differences in training and conditioning context. The local LaFAN1 benchmark uses 10 past frames and one future goal. The separate short-window landing and seam test uses two keys at each end. Compare these rows as literature reference points.

| Method | 5 frames | 15 frames | 30 frames | 45 frames | Source |
| --- | ---: | ---: | ---: | ---: | --- |
| Two-Stage Transformers (Qin et al., 2022) | 0.1049 | 0.3943 | 0.8948 | 1.6777 | [Paper](https://doi.org/10.1145/3550454.3555454) and [authors' full-model benchmark](https://github.com/victorqin/motion_inbetweening#generate-transition) |
| Δ-Interpolator (Oreshkin et al.) | 0.13 | 0.47 | 1.00 | n/a | [Table 1](https://arxiv.org/pdf/2201.06701#page=5) |
| TGcomplete (Harvey et al., 2020) | 0.23 | 0.65 | 1.28 | 2.24 | [Table 3](https://arxiv.org/pdf/2102.04942#page=9) |
| RhythmFlow Keyframe Bridge (local run 67022732) | 0.350 | 0.814 | 1.522 | 2.297 | [Archived benchmark](docs/evaluation/figures/04_lafan1_benchmark.pdf) |

The Two-Stage Transformer and Δ-Interpolator have lower reported L2P at every overlapping gap. The Δ-Interpolator source table reports gaps through 30 frames. Seam acceleration requires model trajectories and is unavailable for these literature rows.

### External Motion Tokenizers on AIST++

The AIST++ tokenizer comparison reuses the same 40 windows across 20 test sequences. Brackets are pointwise 95% sequence-clustered bootstrap intervals. Rates are nominal fixed-width motion code rates. The 22-joint entries use HumanML3D's canonicalized skeleton and the 24-joint entries use packed AIST++ joints. Treat the results as rate–distortion evidence within each metric space. Model inputs, training domains, and code rates differ.

| Method | MPJPE space | Bits/s | MPJPE in cm [95% CI] |
| --- | --- | ---: | ---: |
| RhythmFlow correct actions (archived) | AIST++ packed (24) | 12 | 19.80 [17.41, 22.56] |
| Bailando VQ-VAE | AIST++ packed (24) | 135 | 15.70 [11.99, 19.95] |
| MotionGPT tokenizer | HumanML3D canonical (22) | 45 | 20.72 [16.11, 25.66] |
| T2M-GPT VQ-VAE | HumanML3D canonical (22) | 45 | 22.58 [17.03, 28.13] |

The raw dials compare native reference clips with the decoded clips.

| Method | Energy ρ | Travel ρ | Level ρ | Reach ρ | Upper/lower ρ |
| --- | ---: | ---: | ---: | ---: | ---: |
| RhythmFlow correct actions (archived) | 0.46 [0.15, 0.63] | 0.78 [0.49, 0.90] | 0.60 [0.36, 0.75] | 0.48 [0.23, 0.65] | 0.18 [-0.05, 0.35] |
| Bailando VQ-VAE | 0.90 [0.70, 0.97] | 0.92 [0.77, 0.97] | 0.57 [0.27, 0.75] | 0.98 [0.93, 0.99] | 0.84 [0.57, 0.94] |
| MotionGPT tokenizer | 0.73 [0.38, 0.88] | 0.94 [0.80, 0.98] | 0.70 [0.40, 0.88] | 0.74 [0.39, 0.89] | 0.48 [0.11, 0.75] |
| T2M-GPT VQ-VAE | 0.78 [0.47, 0.91] | 0.94 [0.80, 0.97] | 0.53 [0.15, 0.79] | 0.66 [0.25, 0.87] | 0.50 [0.17, 0.73] |

MotionGPT minus T2M-GPT MPJPE on paired HumanML3D windows is −1.86 cm [−3.63, −0.24]. The 22-joint inputs use the same feature normalization. This comparison tests released tokenizers under domain shift to AIST++.

See the [external baseline protocol and job status](docs/evaluation/external_baselines.md) and [audited tokenizer CSV](docs/evaluation/external_tokenizers.csv) for pairing keys, denominators and the effective bitrate of padded inputs.

### External Prompt and Music Comparisons

MDM (118395), T2M-GPT (118563), and MotionGPT (118565) each produced 834 prompt rows. Respectively, 834, 821, and 810 trajectories cover the full evaluation window. Missing scores from short trajectories are excluded per dial and reported in the coverage table. All saved primary metric CSVs reproduce byte-for-byte on CPU. External versus Phi differences pair by dataset, sequence ID, start and seed, with sequence-clustered 95% percentile bootstrap intervals. All external model/form combinations have lower pooled pointwise hit estimates on the five dials. For travel, external minus Phi spans −51.5 to −33.3 percentage points across the six combinations and all six intervals lie below zero. Dataset-specific level calibration, the different body geometry and text-domain transfer limit interpretation.

EDGE job 158153 completed 120 paired metric rows across 20 AIST++ sequences, 68 source windows, two audio conditions, and seeds 0–2. It generated 119 motion archives and reused the verified own-track/seed-0 archive from smoke job 124426; the smoke run remains preserved. The checkpoint SHA-256 is recorded in the provenance and audit files. Twelve rows from two sequences have unavailable beat-lock metrics because the frozen plan labels both tracks `insufficient_interior_beats`; all acceleration metrics and every other numeric metric are finite. The matched primary comparison includes 16 sequences and eight own-track clusters. Track-cluster bootstrap crossover estimates are 0.164 [−0.039, 0.386] for RhythmFlow, 0.233 [−0.127, 0.569] for EDGE, and −0.006 [−0.158, 0.149] for Bailando. Paired crossover differences are EDGE minus RhythmFlow 0.069 [−0.372, 0.389] and EDGE minus Bailando 0.238 [−0.151, 0.630]; neither interval excludes zero. EDGE own-arm absolute acceleration is 1.797 cm/frame² [1.541, 2.128], higher than RhythmFlow by 0.934 [0.740, 1.133] and Bailando by 1.460 [1.159, 1.757] on paired track clusters. Bailando (119228) remains deterministic and used target test music during its actor-critic training stage. EDGE job 117369's original missing-Unidecode failure was resolved in the existing environment before smoke and full inference.

[Complete external results and figures](docs/evaluation/external_baseline_results.md) · [Checkpoints, inference settings, and accounting](docs/evaluation/external_baselines.md)

### Music paired effects

The outcome is **own-track lock minus swapped-track lock**. Each effect compares this outcome under own-track conditioning with the same outcome under the stated reference. This is a crossover contrast for the swapped reference. Match keys are `sequence_id,start,seed,track,donor_track,n_windows`. Missing or nonfinite pairs are excluded. Valid seed effects are averaged by cluster with 1,000 percentile-bootstrap draws and seed 2026. AIST++ clusters by own track, other subsets by sequence. Reuse of swapped tracks can introduce dependence across clusters. Distinct track IDs do not establish distinct recordings when audio assets were copied under different names.

| Subset at mix 0.2 | Cluster / valid units | Sequences / seed pairs | Own vs swapped, 95% CI | Own vs ordinary, 95% CI |
| --- | --- | --- | --- | --- |
| AIST++ | Track / 9 | 18 / 54 | 0.338 [0.183, 0.467] | 0.069 [-0.048, 0.171] |
| FineDance all | Sequence / 19 | 19 / 57 | 0.742 [0.573, 0.909] | 0.395 [0.275, 0.520] |
| FineDance street | Sequence / 9 | 9 / 27 | 0.849 [0.643, 1.030] | 0.408 [0.211, 0.593] |
| Motorica | Sequence / 11 | 11 / 33 | 1.269 [0.904, 1.598] | 0.624 [0.399, 0.829] |

The 378-row table includes all three mixing coefficients, direct own-lock contrasts, bounce/foot/body crossover effects, relative and absolute acceleration, code recovery, and FineDance families. These effects reuse the original non-tempo-matched donor assignments. The archived phase-shift control and acceleration trade-off still limit musicality claims. The new BPM plan includes 50 sequences and 218 windows, of which 40 plans meet both tolerances (10 BPM and two interior beats), eight use the nearest valid match, and two have insufficient interior beats. Those two retain a labeled fallback and are excluded from metrics that require six interior beats on each side. The preview correction does not change the motion-domain beat statistics.

### Distribution metrics

The 105-row handcrafted table covers five descriptor Wasserstein-1 distances per dataset/condition, absolute-acceleration distribution distance and seed diversity. Descriptor coordinates are divided by the training IQR for the evaluated dataset. Motorica uses pooled excluding-Motorica training IQR. Absolute acceleration uses the matched dataset reference median as its scale. Diversity is native joint-space cm for seeds 1/2 versus seed 0. Archived generated and reference descriptor rows share sequence/start/seed; reference roughness was decoded from the packed store on CPU. Intervals resample original sequences (1,000 draws, seed 2026). Distances describe handcrafted features. For example, AIST++ travel Wasserstein distance in training-IQR units is 0.331 [0.223, 0.465] correct, 0.412 [0.241, 0.744] historical wrong, and 0.672 [0.354, 1.026] none.

Archived preview NPZs support one paired root-relative, motion-centered, Hann-windowed articulation power spectrum per music dataset. After excluding DC, each native-skeleton spectrum is normalized to unit power, making the metric invariant to a uniform scale. Frequency Wasserstein distances in Hz for ordinary / own 0.2 / swapped 0.2 are **0.460 / 0.444 / 0.453** on AIST++, **0.441 / 0.460 / 0.382** on FineDance and **0.095 / 0.185 / 0.165** on Motorica. These nine paired descriptions have one sequence per dataset and no confidence intervals. These archived CSVs and examples cover preview spectra. Run 2811 supplies the full test-wide articulation comparison. Learned-feature FID/FMD remains unavailable.

### Audio preview validation

The original GIF-derived previews had a 1.8-second timeline for 2.0 seconds of source pose frames. The corrected versions render directly to CFR H.264 from the 60-frame joints NPZs at 30 fps. Frame PTS are 0 through 59/30. The audio crop starts at exactly the representable WAV sample for `start/fps` and encodes as lossless ALAC. FFprobe and decoded PCM checks passed on all six outputs. The synthetic regression test verifies first/last video markers as well as known audio samples at a nonzero source offset and at the last sample. The original WAV members and per-file sample offsets are in `previews/validation.json`. There were no missing requested WAV or NPZ inputs.

## Ablation Studies

Inference-time ablations hold RhythmFlow weights fixed and vary action input, target skeleton, caption and prior context, classifier-free guidance, keyframe sampling, time shifts, sampling steps, and music beat cues. The [README ablation table](README.md#3-ablation-studies) lists variants, metrics, and limitations. Gaussian samplers run with the bridge checkpoint, planner examples, and phase-shift tests are labeled diagnostics. Published external results and separately trained external checkpoints appear under baseline comparisons.

## Deliverables, verification and reproduction

| Artifact under the new bundle | Purpose |
| --- | --- |
| `provenance.json` | Hashes, input counts, CPU fit comparisons and validation-selector replay |
| `tables/manifest.json` and `tables/retained_summary.csv` | Source inventory, row counts, archived statistical estimates and corrected labels |
| `tables/keyframe_main.csv`, `tables/keyframe_diagnostic.csv`, `keyframe_seam/` | Split keyframe tables and reconstructed absolute seam with closure check |
| `tables/retrieval_gt_dial.csv` and `retrieval_plan/retrieval_plan.csv` | Archived contaminated baseline and 417 caption-only planned rows |
| `plans_manifest.json`, `donor_plan/motion_donor_plan.csv`, `music_plan/beat_plan.csv` | 834 motion assignments and 1,158 transfer assignments; 50 distinct-track audio assignments |
| `tables/historical_donor_audit.csv`, `tables/music_paired_effects.csv` | Legacy donor reuse audit and recomputed paired effects |
| `tables/handcrafted_distribution.csv`, `tables/preview_spectral.csv` | 105 distribution rows and 9 one-clip spectral comparisons |
| `previews/` | Six corrected videos and validation metadata |
| `archived_report_tables/` | English numerical archive and audit, including Ubisoft validation |
| `historical_report_original.md` | Preserved pre-correction report |

The CPU suite is `experiments/test_eval_cpu.py`. Tests cover two levels of caption isolation, missing and unknown text, seeded donor assignment and target exclusion, sampler compatibility, absolute acceleration, finite paired matching, spectral normalization and media timing markers. Run from the repository root using a **fresh** home output name for reproduction. The existing bundle and the original run are both retained.

```bash
RF="$HOME/rhythmflow-542final"
D="$RF/data/processed/unified"
ARCHIVE=/scratch/eecs542f26s001_class_root/eecs542f26s001_class/shared_data/rueyday_542final/data.tar
OLD="$RF/eval/67022732"
W=/gpfs/accounts/eecs542f26s001_class_root/eecs542f26s001_class/hnyu/542final/weights
OUT="$RF/eval/reproduce-cpu-v1"
PY="$HOME/.venvs/rhythmflow-542final/bin/python"
mkdir "$OUT"
source /sw/lmod/lmod/init/bash
module load ffmpeg/7.1.0
export CUDA_VISIBLE_DEVICES= OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLCONFIGDIR="$OUT/mpl"
"$PY" -B -m unittest discover -s experiments -p test_eval_cpu.py -v
"$PY" -IB experiments/eval_provenance.py --data "$D" --logs "$RF/logs" --out "$OUT/provenance.json"
"$PY" -IB experiments/eval_cpu_audit.py "$OLD" --data "$D" --out "$OUT/tables"
"$PY" -IB experiments/eval_cpu_audit.py "$OLD" --data "$D" --out "$OUT/keyframe_seam" --seam-only
"$PY" -IB experiments/eval_prompt.py --data "$D" --prior "$W/prior.pt" --out "$OUT/retrieval_plan" \
  --retrieval-source "$OLD/prompt/prompt.csv" --plan-only --seeds 0 1 2
"$PY" -IB experiments/eval_motion.py --data "$D" --out "$OUT/donor_plan" --plan-only \
  --windows 2 --donor-seeds 101 202 303
"$PY" -IB experiments/eval_beats.py --data "$D" --out "$OUT/music_plan" --plan-only \
  --windows 5 --track-seed 404
"$PY" -IB experiments/eval_plan_audit.py "$OUT" --source "$OLD" --packed-index "$D/packed/index.json"
"$PY" -IB experiments/eval_preview.py "$OLD/beats" --archive "$ARCHIVE" --out "$OUT/previews"
"$PY" -IB experiments/report_audit.py --source "$OLD" --out "$OUT/archived_report_tables"
```

### Targeted inference commands and pending Stage 1

The following documented commands reproduce the targeted protocols in fresh output directories. Job 2811 combined the wrong-action and correct/none spectral commands in one process. The retained batch script records the exact executed arguments. Use the exact generator listed above, test split, fresh home output directories and 5 NFE. For all reported CIs, aggregate repeated seeds and donor draws within original sequence clusters, use 1,000 percentile bootstrap draws with seed 2026, and retain matched keys. For music use track clusters in AIST++ and sequence clusters elsewhere, reporting valid pair counts and matched-only sensitivity. For transfer report each donor seed and source-cluster results, with repeated target and donor sharing acknowledged. A paired comparison involving corrected transfer must use the refreshed correct/no-action rows because target assignment changed.

#### Resource planning

The only verified GPU tier is the archived Tesla V100-PCIE with **16 GB** of VRAM. That run completed the generator stages at motion/transfer batch size 16, prompt batch size 8 and up to five windows per music sequence. Use 16 GB VRAM as the initial allocation target for the commands below. Peak CUDA memory was not recorded, so these are reference configurations without a measured minimum. The archived 40 GB allocation was host RAM. No command below loads Phi for a forward pass.

| Evaluated or pending experiment | Expected rows and model work | Indicative wall time on a comparable V100 after startup |
| --- | --- | --- |
| Caption-only retrieval | 417 generated windows, batch 8 | No isolated timing. The archived follow-up took 2m40s for 93 donor replacements plus a full CPU summary rebuild. |
| Wrong-action motion | 2,502 generated windows, batch 16 | Allow roughly 1–3 min initially. The archived mixed motion and keyframe prefix took about 81 s and also included diagnostic and interpolation work. |
| Corrected transfer | 2,702 rows, with 2,316 generated windows and 386 CPU retarget rows, batch 16 | Roughly 0.5–2 min with an already staged environment. The archived four generated conditions plus retargeting took about 20 s within the running motion process. The corrected plan adds two generated conditions. |
| BPM-matched music | 1,250 sequence-level rows, with 4,578 generated windows across the 21 stochastic conditions | Roughly 2–4 min. The archived beat stage took 118 s with the same aggregate number of windows but different donor assignments and window starts. |
| Full-test correct/none spectra | 1,668 generated fidelity rows, with 1,112 additional diversity rows from those same trajectories, batch 16 | No isolated spectral timing. Initial allowance of 1–3 min uses the 81 s mixed motion/keyframe prefix as a reference. |
| Matched Stage 1 Gaussian samplers | 1,668 generated rows, batch 16, blocked until the EMA checkpoint is verified | No verified timing or memory for that checkpoint. Use the archived 16 GB configuration only if the architecture and normalization contract match. |

The ranges are planning estimates. They exclude scheduler wait, cold weight loading, CPU bootstrap summaries and storage staging. Measure a small subset on the assigned device before requesting a larger workload. Existing keyframe, LaFAN1, prompt and music metrics remain available for comparisons on their original windows. The corrected transfer and BPM-matched comparisons require controls on the new targets or windows, respectively.

Job 2811 used `--spectral` in the wrong-action and correct/none pass. Each generated batch supplies roughness, fidelity, descriptors, diversity and spectral scores. This required fresh correct/none trajectories because the original run retained scalar metrics for those conditions. The archived beat preview NPZs remain usable for CPU rendering and preview-level spectra. The metric-only commands below retain example music joints and scalar outputs.

```bash
# Use the same RF, D, OLD, W and PY definitions as above.
FUTURE="$RF/eval/targeted-reproduction-v1"
G="$W/generator.pt"

# 417 rows: 139 archived windows x three noise seeds, no Phi forward pass.
"$PY" -IB experiments/eval_prompt.py --device cuda --data "$D" --split test \
  --ckpt "$G" --prior "$W/prior.pt" --codes bridge_loo --batch-size 8 --steps 5 \
  --seeds 0 1 2 --retrieval-source "$OLD/prompt/prompt.csv" --out "$FUTURE/retrieval"

# 2,502 wrong-motion rows: 278 windows x three noise seeds x three donor seeds.
"$PY" -IB experiments/eval_motion.py --device cuda --data "$D" --split test \
  --ckpt "$G" --parts wrong_motion --spectral --windows 2 --batch-size 16 --steps 5 \
  --seeds 0 1 2 --donor-seeds 101 202 303 --out "$FUTURE/wrong_motion"

# 2,702 rows: 386 paired windows x (three wrong donors plus four other methods).
# Target assignment uses seed 111 and excludes every selected donor and the source.
"$PY" -IB experiments/eval_motion.py --device cuda --data "$D" --split test \
  --ckpt "$G" --parts transfer --windows 2 --batch-size 16 --steps 5 --seeds 0 \
  --donor-seeds 101 202 303 --out "$FUTURE/transfer"

# 1,250 metric rows: 50 sequences x (seven generated variants x three seeds + four controls).
"$PY" -IB experiments/eval_beats.py --device cuda --data "$D" --split test \
  --ckpt "$G" --windows 5 --steps 5 --seeds 0 1 2 --track-seed 404 \
  --mix 0.1 0.2 0.3 --out "$FUTURE/bpm_matched_beats"

# Test-wide articulation spectra: 1,668 fidelity and 1,112 diversity rows.
# Job 2811 combined these with wrong motion via --parts wrong_motion motion.
"$PY" -IB experiments/eval_motion.py --device cuda --data "$D" --split test \
  --ckpt "$G" --parts motion --spectral --skip-sampling-diagnostics \
  --windows 2 --batch-size 16 --steps 5 \
  --seeds 0 1 2 --out "$FUTURE/motion_spectra"
```

The matched Stage 1 comparison requires a verified Stage 1 EMA checkpoint with the same skeleton vocabulary and packed normalization contract. Record its actual step and SHA-256 before use. Expected output is 1,668 rows (278 windows × 3 seeds × condition/pin). Use the same packed store and mask as archived bridge and SLERP. After checkpoint verification, the options are `--parts keyframes --samplers condition pin --windows 2 --steps 5 --batch-size 16 --seeds 0 1 2 --ckpt "$STAGE1" --out "$FUTURE/stage1_keyframes"` with the same `eval_motion.py` entry point and test split. The diagnostic flag applies only to bridge-checkpoint Gaussian experiments.

## Limitations and Future Work

The matched Stage 1 sampler comparison requires a separately verified EMA checkpoint. Qin local seam acceleration requires a matching future-key protocol. SAN and R2ET transfer require compatible rigs and user-approved training. Prompt baselines retain the 22-joint and missing-output qualifications. Music comparisons retain the Bailando test-music exposure caveat. Tokenization comparisons retain their distinct joint spaces and bitrates. Articulation spectral distances and music roughness remain limitations of the evaluated methods.

Future work includes verified builder and training logs, a matched Stage 1 checkpoint, and a validated external feature encoder if learned-feature distribution scores are needed. Contextual genre accuracy and blind evaluations of music quality remain open. The legacy small Transformer comparison is optional unless the paper claims an advantage over that baseline.


## Validated contribution sensitivity studies (December 2026)

These new results are inference-only studies on the released bridge checkpoint,
with seeds 0/1/2 and pointwise 95% clustered bootstrap intervals (1,000 draws,
seed 2026). They do not replace historical benchmarks or establish matched-training
architectural superiority. The LaTeX scientific claims remain unchanged pending
independent review. Full results: [Contribution evidence](CONTRIBUTION_EVIDENCE.md),
[compact tables](docs/evaluation/contributions/README.md),
[figure index](docs/evaluation/contributions/FIGURE_INDEX.md).

| Study | Population / paired unit | Main validated result | Qualification |
| --- | --- | --- | --- |
| A: noise width | 107,136 metric rows; 13 LaFAN1 sequences; gaps 5/15/30/45 | Hand ramp minus stored curve L2P: -0.00654 [-0.01198, -0.00141] at gap 5; stored curve has lower L2P at longer tested gaps | Fixed-checkpoint initialization sensitivity; stored fit provenance unverified; no universal winner |
| B: prompt seams | 32 authored prompts, 3 seeds, 3 methods; 288 summaries | Rotation crossfade minus bridge seam acceleration: +2.61259 [2.24447, 3.02356] cm/frame² | Bone-preserving SLERP/root LERP, four-frame overlap, equal 284-frame duration; one specified crossfade baseline |
| B: target adherence | Same paired prompts, five stage targets and five dials | Bridge hit rate 27.875% [25.582%, 30.458%] | Limited absolute control; per-dataset calibration differs from historical prompt tables |
| C: temporal sensitivity | 68 AIST++ windows; matched subset 16 sequences / 8 tracks | Coupled 15-frame normalized articulation residual 0.69520 [0.57995, 0.81500]; position-aligned control 0.000661 [0.000639, 0.000683] | Residuals use nonwrapped support; association with synchronization unavailable after boundary exclusions (2 sequences, 1 track); no causal claim |

![Fixed-checkpoint noise sensitivity](docs/evaluation/figures/contribution_noise_width_fidelity.png)
![Bone-preserving multi-window comparison](docs/evaluation/figures/contribution_prompt_seams.png)

The nominal 12 bits/s action payload excludes skeleton, weights and other side
information. Training includes position, velocity and skating losses with weights
5, 10 and 2 in addition to flow matching; the supported architectural distinction
is the absence of a separate autoencoder reconstruction decoder and FSQ commitment
loss. Transfer preserves selected descriptors, not proven skeleton independence.
Code-cache entropy is descriptive because builder-checkpoint provenance remains
unverified. Motorica was excluded from gradient training but included in some
preprocessing statistics. AIST++ music specificity remains inconclusive and
beat-shaped noise increases acceleration. Existing negative spectral/retrieval
findings, external protocol caveats and missing Stage 1 EMA remain unchanged.
