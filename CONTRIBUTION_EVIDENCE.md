# Contribution evidence: independently audited inference evaluations

Status: A, B and C inference and CPU statistical validation are complete. This
report distinguishes new fixed-checkpoint sensitivity evidence from historical
benchmarks and external literature. No training or fine-tuning was performed.
The LaTeX paper and Overleaf remain unchanged pending independent scientific review.

## Evidence matrix and recommended claims

| Scientific claim | Experiment / metric / result | Confidence interval | Supporting artifact | Status / limitation | Recommended final wording |
| --- | --- | --- | --- | --- | --- |
| Training-free track-specific music timing | Existing matched music controls; positive FineDance/Motorica crossover; primary AIST++ RhythmFlow crossover 0.16395 | AIST++ track-cluster CI [-0.03893, 0.38602] | [Music](docs/evaluation/music.csv), [external comparison](docs/evaluation/external_music.csv) | Partially supported; dataset-dependent, AIST++ interval includes zero | Beat-shaped starting noise provides timing control in selected evaluated datasets, with inconclusive primary AIST++ specificity. |
| Music control is free of quality cost | Matched AIST++ own-noise acceleration minus ordinary +0.13603 cm/frame² | [0.10923, 0.15827], eight tracks | [Music](docs/evaluation/music.csv) | Unsupported; increased roughness is a negative result | Synchronization benefits must be assessed alongside increased motion acceleration. |
| Imperfect equivariance causes weak synchronization | C: rotation residuals are nonzero; corrected association unavailable | Only two finite sequences on one track; no correlation CI | [C primary](docs/evaluation/contributions/temporal/primary-matched_temporal_association.csv) | Unsupported causal claim; insufficient events after boundary removal | The model is temporally shift-sensitive; the present experiment cannot establish an association with synchronization or a causal explanation. |
| Compact discrete action payload | Four 64-way symbols per two-second window | Deterministic 12 bits/s specification; no sampling CI | src/model.py, src/language.py | Supported nominal payload; excludes weights, skeleton and other side information | The shared action representation has a nominal payload of 12 bits/s for independent windows. |
| Jointly learned actions without a separate autoencoder decoder | Encoder conditions the flow generator; no FSQ commitment term | Architectural observation, no CI | src/model.py, src/train.py | Supported narrow architectural claim | Actions are jointly learned with the generator without a separate autoencoder reconstruction decoder or FSQ commitment loss. |
| Flow matching is the only objective | Released checkpoint uses position/velocity/skating weights 5/10/2 | Configuration observation, no CI | src/train.py and checkpoint metadata | Unsupported broad claim | Training combines flow matching with position, velocity and skating losses. |
| Descriptor transfer across bodies | Eight positive travel-correlation cells; AIST++ to FineDance rho 0.76717 | [0.50884, 0.91106], 20 source sequences | [Transfer](docs/evaluation/transfer.csv) | Partially supported; seven cross-dataset cells plus within-Motorica, not proof of invariance | A shared latent space preserves selected descriptors across the evaluated bodies. |
| Complete skeleton independence | Cache entropy and transfer do not establish independence | No independence test or causal identification | [Geometry audit](docs/evaluation/contributions/within_motorica_correct_geometry.json) | Unsupported; eight of 27 within-Motorica pairs share offset geometry | Do not claim complete skeleton independence. |
| Strong language guidance in every attribute | Historical Phi travel 69.6%, external models 18.1–35.6%; retrieval can outperform Phi on reach | Protocol-specific intervals below and existing prompt tables | [Prompt](docs/evaluation/external_prompt.csv) | Partially supported; missing outputs and skeleton mismatches; new B absolute hit rate is low | Language guidance improves selected measured attributes; general semantic fidelity is not established. |
| Stored empirical width is universally best | A hand ramp minus checkpoint curve L2P at gap 5 = -0.006537 | [-0.011977, -0.001407], 13 sequences | [A paired](docs/evaluation/contributions/noise_width_paired.csv) | Unsupported universal claim; curve better on L2P at longer tested gaps | Initialization sensitivity depends on gap length on the released fixed bridge checkpoint. |
| Matched-training superiority of empirical fitting | Only one bridge-trained checkpoint is used | No matched-training estimate | A protocol and EVALUATION_PROVENANCE.md | Unsupported; historical fit provenance unverified | These are fixed-checkpoint inference-time sensitivity comparisons, not matched-training ablations. |
| Bridge supports smooth multi-window generation | B bridge seam acceleration 0.52048 versus rotation crossfade 3.13307 cm/frame² | Crossfade minus bridge 2.61259 [2.24447, 3.02356] | [B paired](docs/evaluation/contributions/prompt_seam_paired.csv) | Supported on 32 authored scenarios, five fixed bodies, four-frame overlap | On this frozen stress set, the bridge improves measured seams over overwriting and the specified bone-preserving crossfade. |
| Smoothness guarantees strong prompt control | B bridge requested-target hit rate 0.27875 | [0.25582, 0.30458], prompt-cluster CI | [B aggregate](docs/evaluation/contributions/prompt_seam_aggregate.csv) | Unsupported absolute control claim; five explicit stage targets only | Smoother stitching coexists with limited absolute target adherence. |
| Exact observed keyframes | A landing error zero throughout; B overlap error near floating-point precision | See full tables; zero A landing CIs | A/B aggregates | Supported for explicitly constrained frames, not every unconstrained pose | The bridge enforces its supplied observed-frame constraints. |
| Strict unseen-Motorica generalization | Excluded from gradient training, included in some preprocessing statistics | Provenance observation, no CI | EVALUATION_PROVENANCE.md | Unsupported strict out-of-distribution claim | Motorica was excluded from gradient training but not every preprocessing statistic. |

## Common statistical and checkpoint protocol

All new pointwise 95% bootstrap intervals use 1,000 draws and seed 2026, without
multiple-comparison adjustment. Failure to exclude zero is not equivalence.
A balances source sequences for ordinary metrics and retains spectral-power
weighting for NPSS (ratio of numerator and denominator sums). B averages paired
seeds within prompt. C reports sequence clusters and track-cluster sensitivity;
finite rows are retained metric by metric, with explicit counts. A single finite
track does not receive an inferential interval. Missing beat locks are never
replaced by zero. Pairing is performed before bootstrap resampling.

The generator is EMA step 254000 / bridge step 100000,
SHA-256 `ae8034cc69bb68a8d421f268b9b573c8fcb7b45a24f8b4fab8327afa3be95445`.
The prior is step 10000,
SHA-256 `63e2b25707bc9e580748b0b0d139270838c0483981009a8af26a2781912d28bf`.
Both were verified; no independent Stage 1 EMA checkpoint was substituted.
All studies use five Euler steps and fixed seeds 0, 1, 2. Source checkout was
`c014b848b34537057bc48462864aa93286555a74`; uncommitted B/C inference script hashes
are preserved in run metadata, and the validated source is released here.

## A: Noise-width sensitivity

Population: 2,232 windows per gap, 13 LaFAN1 Subject 5 sequences, four gaps,
four initializations, three seeds: 107,136 metric rows and 35,712 pairwise-seed
diversity rows. Pairing key: sequence_id, start, gap, seed; bootstrap: sequence_id.
Conditioning is **null actions**, matching the established LaFAN1 benchmark;
there is no hidden source-action conditioning or unobserved-pose mean leakage.
All variants share the exact Gaussian draws, skeleton, observed first ten
frames, future keyframe at 10 + gap, active joints and sampling budget.

Let M mark observed frames, epsilon be the paired Gaussian draw, mu be the
existing keyframe-only interpolated mean, and d the nearest observed-frame
distance. A initializes M*x_known + (1-M)*epsilon. B uses mu + (1-M)*epsilon.
C uses mu + sqrt(min(d,59)/59)*epsilon. D uses mu plus the released checkpoint's
stored width times epsilon. Observed-frame widths are zero. Width scales are
not RMS-matched: absolute width is part of this sensitivity intervention;
[width specification](docs/evaluation/contributions/width_specification.csv)
reports the scales explicitly. No claim isolates curve shape from amplitude.
The legacy method identifier linear_distance_ramp denotes the square-root
width ramp above, not a linear standard-deviation ramp.

A is inspired by Albergo et al., Section 4.1, equation on PDF page 6
([primary paper](https://proceedings.mlr.press/v235/albergo24a.html)); it is
not a reproduction of that trained image model. The stored curve agrees with
normalized/clipped packed values but its original fit/builder split cannot
be independently reconstructed. This experiment does not verify train-only fitting.

### Fidelity: estimate [pointwise 95% CI]

| Gap | Initialization | L2P | L2Q | NPSS | MPJPE (cm) |
| --- | --- | --- | --- | --- | --- |
| 5 | A: Binary mask | 11.1645 [10.0851, 12.3644] | 5.6411 [5.5676, 5.7099] | 0.6001 [0.5104, 0.6840] | 71.9455 [64.5328, 80.4266] |
| 5 | B: Binary width + mean | 5.0813 [4.8023, 5.3568] | 3.1062 [2.8923, 3.3095] | 0.2609 [0.2275, 0.3025] | 29.9649 [28.3306, 31.5867] |
| 5 | C: Hand ramp | 0.3454 [0.3157, 0.3793] | 0.1905 [0.1703, 0.2141] | 0.0022 [0.0018, 0.0028] | 2.2608 [2.0670, 2.4773] |
| 5 | D: Checkpoint curve | 0.3519 [0.3199, 0.3883] | 0.2048 [0.1822, 0.2306] | 0.0024 [0.0019, 0.0030] | 2.2437 [2.0330, 2.4699] |
| 15 | A: Binary mask | 12.3207 [11.1335, 13.7626] | 5.7966 [5.6937, 5.8904] | 1.7092 [1.4813, 1.9147] | 81.4899 [74.0164, 89.7797] |
| 15 | B: Binary width + mean | 3.9796 [3.7442, 4.2480] | 2.3312 [2.1194, 2.5315] | 0.4912 [0.4046, 0.5855] | 22.8277 [21.3356, 24.2821] |
| 15 | C: Hand ramp | 0.9946 [0.9105, 1.0863] | 0.4881 [0.4367, 0.5419] | 0.0321 [0.0249, 0.0413] | 6.4955 [5.8630, 7.1327] |
| 15 | D: Checkpoint curve | 0.8158 [0.7287, 0.9017] | 0.4594 [0.4060, 0.5155] | 0.0311 [0.0240, 0.0386] | 5.1941 [4.5870, 5.8310] |
| 30 | A: Binary mask | 13.7678 [12.6441, 15.1256] | 5.8965 [5.8017, 5.9815] | 3.6160 [3.3204, 3.9012] | 93.3771 [86.3152, 101.8850] |
| 30 | B: Binary width + mean | 3.6034 [3.3762, 3.8325] | 2.0703 [1.8796, 2.2630] | 0.8265 [0.6726, 0.9553] | 22.1477 [20.8755, 23.4506] |
| 30 | C: Hand ramp | 1.8045 [1.6713, 1.9508] | 0.7922 [0.7171, 0.8723] | 0.1601 [0.1271, 0.1946] | 12.0667 [11.0514, 13.2924] |
| 30 | D: Checkpoint curve | 1.5296 [1.4018, 1.6548] | 0.7619 [0.6870, 0.8377] | 0.1563 [0.1257, 0.1898] | 10.0405 [9.1537, 10.9490] |
| 45 | A: Binary mask | 16.1882 [14.8614, 17.6897] | 5.9442 [5.8597, 6.0197] | 5.3376 [4.9392, 5.7392] | 114.0561 [104.9406, 124.9281] |
| 45 | B: Binary width + mean | 4.0692 [3.8493, 4.3457] | 2.1053 [1.9370, 2.2667] | 1.2228 [1.0519, 1.3746] | 26.7012 [25.2435, 28.2674] |
| 45 | C: Hand ramp | 2.5964 [2.3542, 2.9320] | 1.0344 [0.9459, 1.1282] | 0.3784 [0.3071, 0.4606] | 17.9035 [16.0662, 20.2605] |
| 45 | D: Checkpoint curve | 2.2940 [2.1120, 2.5035] | 1.0470 [0.9555, 1.1502] | 0.3876 [0.3182, 0.4756] | 15.4533 [14.3123, 16.8176] |

Source: contribution-noise-width-v1; each cell has 6,696 seed-window rows,
13 sequence clusters. L2P is the existing benchmark standardized-position
quantity, L2Q the existing quaternion metric, NPSS spectral-power weighted.
These sequence-balanced summaries must not be pooled with historical
window-weighted seed-0 point estimates. All 8,928 checkpoint-curve seed-0
L2P/L2Q/NPSS component values exactly reproduce the archived reference.

### Spectra, acceleration and diversity

| Gap | Initialization | Articulation distance (Hz) | Seam acceleration (cm/frame²) | Whole acceleration (cm/frame²) | Seed diversity (cm) |
| --- | --- | --- | --- | --- | --- |
| 5 | A: Binary mask | 1.0494 [0.9476, 1.1394] | 31.3451 [28.4822, 34.1041] | 11.8076 [10.8660, 12.7370] | 31.8034 [29.3944, 33.7973] |
| 5 | B: Binary width + mean | 0.5977 [0.5516, 0.6477] | 16.6134 [16.0724, 17.1195] | 7.3913 [7.1891, 7.6007] | 31.8592 [29.9589, 33.4077] |
| 5 | C: Hand ramp | 0.2082 [0.1774, 0.2403] | 1.9620 [1.8646, 2.0802] | 6.7237 [6.6738, 6.7860] | 2.0848 [2.0040, 2.1763] |
| 5 | D: Checkpoint curve | 0.0617 [0.0515, 0.0738] | 1.1386 [1.0278, 1.2790] | 0.9257 [0.8526, 1.0240] | 1.9178 [1.7959, 2.0644] |
| 15 | A: Binary mask | 0.2739 [0.2497, 0.2978] | 30.7283 [28.0226, 33.1119] | 12.4686 [11.5422, 13.3131] | 30.6166 [26.8651, 33.7391] |
| 15 | B: Binary width + mean | 0.1519 [0.1382, 0.1660] | 16.5061 [16.1426, 16.8592] | 7.8195 [7.6094, 8.0055] | 21.9389 [20.4945, 23.2524] |
| 15 | C: Hand ramp | 1.3659 [1.1877, 1.5614] | 2.5285 [2.4460, 2.6495] | 7.4064 [7.3605, 7.4568] | 4.7635 [4.6810, 4.8567] |
| 15 | D: Checkpoint curve | 0.1066 [0.0863, 0.1291] | 1.1127 [0.9962, 1.2589] | 0.9665 [0.8835, 1.0830] | 3.9683 [3.6806, 4.2727] |
| 30 | A: Binary mask | 0.1761 [0.1582, 0.1976] | 32.8590 [30.3902, 35.3142] | 13.3464 [12.3505, 14.3120] | 29.0190 [26.1871, 31.5222] |
| 30 | B: Binary width + mean | 0.2068 [0.1766, 0.2394] | 17.6873 [17.3503, 17.9944] | 8.7153 [8.5384, 8.8884] | 21.6567 [20.3837, 22.8722] |
| 30 | C: Hand ramp | 1.0915 [0.9074, 1.2768] | 2.5044 [2.4110, 2.6282] | 7.7867 [7.7427, 7.8335] | 6.5851 [6.4870, 6.7126] |
| 30 | D: Checkpoint curve | 0.0733 [0.0603, 0.0918] | 1.1060 [0.9895, 1.2680] | 0.9185 [0.8229, 1.0467] | 7.0485 [6.6352, 7.5297] |
| 45 | A: Binary mask | 0.2327 [0.1972, 0.2776] | 36.8177 [34.1118, 39.4975] | 14.5408 [13.4524, 15.5613] | 29.2059 [26.6985, 31.4928] |
| 45 | B: Binary width + mean | 0.1996 [0.1749, 0.2225] | 17.6407 [17.2273, 18.0656] | 8.8584 [8.6808, 9.0196] | 24.9796 [23.5281, 26.3152] |
| 45 | C: Hand ramp | 0.7957 [0.6625, 0.9330] | 2.5104 [2.4071, 2.6460] | 7.2027 [7.1483, 7.2667] | 8.1000 [7.8925, 8.3627] |
| 45 | D: Checkpoint curve | 0.0983 [0.0812, 0.1184] | 1.1415 [1.0059, 1.3210] | 0.9269 [0.8317, 1.0505] | 10.3585 [9.7597, 11.0098] |

Each ordinary metric has 6,696 rows per cell; diversity has 2,232 window rows,
using all three paired seeds on missing frames, with 13 source clusters.
Landing error is exactly zero for all variants/rows. The short-gap spectral
resolution is coarse (6 Hz at five frames), so cross-gap spectral magnitudes
do not establish a resolution-independent trend. These are handcrafted spectra,
not learned-feature FID/FMD. Full [aggregate](docs/evaluation/contributions/noise_width_aggregate.csv)
and [paired table](docs/evaluation/contributions/noise_width_paired.csv) contain
all estimands, counts, pairing keys and intervals.

### Paired hand-ramp minus checkpoint-curve L2P

| Gap | Difference [95% CI] |
| --- | --- |
| 5 | -0.0065 [-0.0120, -0.0014] |
| 15 | 0.1788 [0.1518, 0.2070] |
| 30 | 0.2749 [0.2088, 0.3471] |
| 45 | 0.3024 [0.1941, 0.4526] |

The five-frame result favors the hand ramp; longer-gap L2P favors the stored
curve on this particular bridge checkpoint. Neither result establishes matched-training
superiority, a universal optimal curve or superiority over specialized external models.

![Noise-width fidelity](docs/evaluation/figures/contribution_noise_width_fidelity.png)

## B: Prompt-generated multi-window seams

Population: 32 genuinely distinct authored scenarios, five stages, one fixed
body assignment per prompt drawn from five dataset bodies, three seeds, three
methods. Frozen before results: 288 summary rows, 1,440 stage rows, 160 planner
captions, 480 action-code rows. Pairing key prompt_id, seed; 32 prompt clusters.
All outputs contain 60 + 4*(60-4) = 284 frames at 30 FPS (9.466667 s).
This is a convenience stress set with a shared five-stage format, not a random
sample of language or skeletons. Some narratives conflict with explicit manner
targets; attribute scores test the explicit requested targets, not narrative faithfulness.

Methods share captions, codes, seeds and skeletons. Overwriting and crossfade
reuse identical independent window proposals; the bridge conditions later windows
on the previous four frames. Rotation crossfade uses shortest-path local quaternion
SLERP and root translation LERP with weights 0,1/3,2/3,1, followed by native-skeleton
forward kinematics. Root positions and orientations are composed consistently.
No world-joint interpolation is used in the primary comparison. Summary seam
metrics include overlap entry and exit; stage rows retain exit-only diagnostics.
The velocity metric compares pre/post-overlap velocities, excluding the direct
pose jump; its ranking can therefore differ from acceleration.

### All summary metrics: estimate [pointwise 95% CI]

| Metric | Overwrite | Rotation crossfade | Bridge |
| --- | --- | --- | --- |
| pose_discontinuity_cm | 9.6341 [8.4309, 10.8725] | 1.5637 [1.4320, 1.6928] | 1.2708 [1.1582, 1.3906] |
| velocity_discontinuity_cm_per_second | 45.4729 [41.4390, 49.7670] | 177.9239 [154.8120, 202.0753] | 23.5666 [21.5653, 25.7179] |
| seam_acceleration_cm_per_frame2 | 9.0065 [7.8880, 10.3078] | 3.1331 [2.7496, 3.5531] | 0.5205 [0.4817, 0.5625] |
| seam_jerk_cm_per_frame3 | 9.0950 [7.9964, 10.3668] | 3.5041 [3.0451, 4.0345] | 0.6640 [0.6126, 0.7237] |
| whole_clip_acceleration_cm_per_frame2 | 1.0295 [0.9388, 1.1221] | 0.7404 [0.6776, 0.7998] | 0.4739 [0.4421, 0.5060] |
| exact_overlap_error_cm | 0.0000 [0.0000, 0.0000] | 44.0221 [40.9501, 47.0032] | 0.0000 [0.0000, 0.0000] |
| requested_attribute_hit_rate | 0.2529 [0.2329, 0.2767] | 0.2450 [0.2238, 0.2679] | 0.2787 [0.2558, 0.3046] |
| hit_rate_energy | 0.1917 [0.1500, 0.2313] | 0.1562 [0.1083, 0.2021] | 0.2771 [0.2229, 0.3312] |
| hit_rate_travel | 0.4250 [0.3792, 0.4688] | 0.4188 [0.3729, 0.4667] | 0.4208 [0.3812, 0.4604] |
| hit_rate_level | 0.2792 [0.2062, 0.3542] | 0.2833 [0.2083, 0.3646] | 0.2875 [0.1958, 0.3792] |
| hit_rate_reach | 0.1833 [0.1437, 0.2209] | 0.1896 [0.1521, 0.2292] | 0.2188 [0.1875, 0.2500] |
| hit_rate_updown | 0.1854 [0.1500, 0.2250] | 0.1771 [0.1417, 0.2104] | 0.1896 [0.1646, 0.2188] |

Source: contribution-prompt-seams-v2/rotation-full-v1 (CSV source label retains
contribution-prompt-seams-v1 for continuity). Each aggregate has 96 prompt-seed
rows and 32 clusters. Attribute averages include five stages and five dials.
All five dials use per-dataset training quantiles; this differs from historical
non-level global calibration, so do not compare the 27.9% B score to historical
69.6% travel as if the protocols matched. Full per-body tables are descriptive
conditional on the five fixed bodies; they do not establish a population of bodies.

### Paired method minus bridge

| Method | Metric | Difference [95% CI] |
| --- | --- | --- |
| keyframe_overwrite | pose_discontinuity_cm | 8.3633 [7.2846, 9.6497] |
| rotation_crossfade | pose_discontinuity_cm | 0.2929 [0.2269, 0.3590] |
| keyframe_overwrite | velocity_discontinuity_cm_per_second | 21.9063 [19.4281, 24.6466] |
| rotation_crossfade | velocity_discontinuity_cm_per_second | 154.3573 [133.3550, 179.1367] |
| keyframe_overwrite | seam_acceleration_cm_per_frame2 | 8.4860 [7.3924, 9.6623] |
| rotation_crossfade | seam_acceleration_cm_per_frame2 | 2.6126 [2.2445, 3.0236] |
| keyframe_overwrite | seam_jerk_cm_per_frame3 | 8.4310 [7.3186, 9.5784] |
| rotation_crossfade | seam_jerk_cm_per_frame3 | 2.8401 [2.4455, 3.3093] |
| keyframe_overwrite | whole_clip_acceleration_cm_per_frame2 | 0.5556 [0.4916, 0.6292] |
| rotation_crossfade | whole_clip_acceleration_cm_per_frame2 | 0.2665 [0.2337, 0.2993] |
| keyframe_overwrite | requested_attribute_hit_rate | -0.0258 [-0.0496, -0.0017] |
| rotation_crossfade | requested_attribute_hit_rate | -0.0338 [-0.0588, -0.0083] |

The bridge improves seams and slightly improves target hit rate relative to
these controls, but absolute target adherence remains low. Four-frame crossfade
is one specified baseline, not all possible blend durations or optimization methods.
Synthetic tests and five-body integration checks verify physical bone preservation.
The independent raw-motion audit checks all 258 archived trajectories; 30 earlier
nonzero-seed trajectories were not saved, although their metric rows are complete.
All 96 seed-0 representative method clips are available through the reuse chain.
The original world-joint crossfade shortened some bones by about 52% and is
preserved only as a superseded diagnostic, never pooled with primary results.
A representative three-method CFR preview has 284 frames, 30 FPS and 9.466667 s;
its raw video remains in HOME and is not redistributed in Git.

![Prompt stitching](docs/evaluation/figures/contribution_prompt_seams.png)

## C: Boundary-safe temporal-shift diagnostics

Population: the existing run-2811 AIST++ assignments, 20 sequences / 68 windows,
three seeds, shifts 15/30 frames, alpha 0.2, five Euler steps, no keyframes.
The matched donor subset has 16 sequences on eight tracks. Ordinary coupled
shifts and beat noise-only, phase-only, coupled, and position-aligned controls
are distinct interventions. Only the coupled condition shifts all temporal
conditioning; noise-only and phase-only are not whole-map equivariance tests.

The normalized residual compares shifted generation to shifted baseline generation
in active-joint normalized 6D rotation coordinates, divided by an independent-noise
reference difference on the same support. Primary feature scope excludes root
rotation. Root translations are excluded. A tiny denominator yields missing,
not zero. Residual support removes wrapped samples and six edge frames in
both windows. Position-aligned controls also roll the absolute learned frame
embedding temporarily; this is a diagnostic hook, not a new trained architecture.

The original 2,856-generation run has valid residuals, but whole-window music
and acceleration scores crossed circular wraps. Those old scores and their
correlation are **diagnostic only**. No raw joints were retained for those
music scores, so a necessary corrective replay regenerated only 2,040 shifted
controls, reusing all 8,160 valid residual rows and skipping 816 base/reference
generations. Deterministic whole-acceleration replay agrees exactly with the
old run before correcting support. All 60 corrective joint/audio-reference NPZ
caches now allow CPU-only rescoring; 1,200 corrected rows match cache recomputation
with maximum absolute difference zero, preserving 9,819 missing field values.

Primary music/acceleration scoring uses only the unwrapped suffix, filtering
and differencing within that continuous segment. A sensitivity analysis scores
both continuous segments separately. Original music metric helpers and +/-10-frame
beat contexts are unchanged; fewer than six valid beats remains missing. No
filter, beat-lag window, or acceleration difference crosses the circular seam.
Ground-truth acceleration uses the same shifted support.

### Matched-subset valid residuals and acceleration

| Shift | Family | Condition | Normalized articulation residual | Acceleration (cm/frame²) |
| --- | --- | --- | --- | --- |
| 15 | ordinary | coupled | 0.7219 [0.5916, 0.8593] | 0.9000 [0.8039, 0.9861] |
| 15 | beat_own_0.2 | noise_only | 0.4237 [0.3806, 0.4710] | 0.8935 [0.7510, 1.0566] |
| 15 | beat_own_0.2 | phase_only | 0.9533 [0.9050, 0.9885] | 0.8683 [0.7455, 0.9874] |
| 15 | beat_own_0.2 | coupled | 0.6952 [0.5799, 0.8150] | 1.0779 [0.9688, 1.1759] |
| 15 | beat_own_0.2 | position_aligned | 0.0007 [0.0006, 0.0007] | 0.8582 [0.7251, 1.0076] |
| 30 | ordinary | coupled | 0.7156 [0.5929, 0.8466] | 1.0808 [0.9280, 1.2382] |
| 30 | beat_own_0.2 | noise_only | 0.5482 [0.4909, 0.6043] | 0.8699 [0.7584, 0.9856] |
| 30 | beat_own_0.2 | phase_only | 0.9667 [0.9169, 1.0114] | 0.8698 [0.7548, 0.9836] |
| 30 | beat_own_0.2 | coupled | 0.6887 [0.5815, 0.8086] | 1.1896 [1.0527, 1.3243] |
| 30 | beat_own_0.2 | position_aligned | 0.0007 [0.0006, 0.0007] | 0.8451 [0.7083, 0.9997] |

Source: contribution-temporal-boundary-v2, primary unwrapped suffix.
Each displayed metric has 48 sequence-seed rows, 16 sequence clusters; CIs
are sequence-clustered. Track sensitivity is separately available in the same
aggregate. Pairing keys: sequence_id, seed, family, shift, support, feature_scope;
residual windows are averaged within sequence/seed first. The very small
position-aligned residual supports a role for absolute temporal embeddings
in this intervention, not a causal account of music synchronization.

### Missing synchronization association is a result

After wrap exclusion and the pre-existing beat count rule, the association has
only **two sequences on one track**, under both support definitions and both
matched/all subsets. Spearman rho and its CI are unavailable (NaN); no valid
bootstrap correlation is reported. Some two-sequence beat-lock means can be
computed descriptively, but a one-track CI is unavailable and they do not
represent the full AIST++ population. We do not relax beat thresholds after
seeing the result. The original wrapped correlation is not used as evidence.
This fixed two-second-window design is underpowered for the proposed association;
a future longer-continuous-motion design is needed and is not executed here.
Existing unshifted matched-track music experiments remain valid and unchanged.

![Temporal sensitivity](docs/evaluation/figures/contribution_temporal_boundary.png)

## Contribution 2: architecture, transfer and descriptive code-cache audit

The action encoder pools over joints, uses four 15-frame chunks in a 60-frame
window, and quantizes three scalar dimensions with FSQ levels 4/4/4 (64 codes).
It is trained jointly with the generator. There is no separate autoencoder
reconstruction decoder or FSQ commitment loss. However, released checkpoint
position, velocity and skating loss weights are **5, 10, 2**: saying flow matching
is the only training loss is incorrect. The paper is held unchanged for review;
this correction is documented here rather than silently rewriting LaTeX claims.

Nominal payload is 4*log2(64)/2 = 12 bits/s. Five overlapping windows consume
20 symbols over 284/30 seconds: 12.6761 nominal bits/s for B's output duration.
Neither excludes the need to communicate skeleton, model or other side information,
and neither is an actual file compression rate. Transfer correlations show useful
descriptors, not complete skeleton independence. Eight transfer cells contain
seven cross-dataset pairs and a within-Motorica pair. In the latter, 28 metric
rows correspond to 27 distinct sequence pairs; eight pairs have identical packed
offsets (atol 1e-7 m), even though source and target sequences differ.

The existing codes_bridge_loo cache contains 315,893 windows across splits;
its builder checkpoint hash is unverified. The following test-cache counts
are descriptive, with overlapping windows, no population CI and no inference
claim. Marginal symbol entropy is not joint sequence entropy or an entropy rate.
The table's two-symbols/s entropy product is descriptive, not achieved bitrate.

| Dataset | Test windows | Sequences | Used /64 codes | Marginal bits/code |
| --- | --- | --- | --- | --- |
| 100style | 15598 | 73 | 62 | 5.458677 |
| aistpp | 250 | 20 | 52 | 5.143434 |
| finedance | 3718 | 19 | 64 | 5.412017 |
| lafan1 | 5945 | 13 | 64 | 5.575367 |
| motorica | 4988 | 14 | 64 | 5.543967 |

Input hashes and limitations are retained in the descriptive cache provenance.
No additional learned classifier or new training was introduced. Correct/wrong/no-action
reconstruction, rate–distortion caveats, and eight-cell transfer results are reused,
not rerun. HumanML3D tokenizer conversions, bitrate differences, and Bailando
training-data exposure preclude a like-for-like SOTA claim.

## Exact reused historical and corrected evidence



Rows below are extracted directly from the checked-in audited aggregate CSVs.
Counts and bootstrap units remain those of each source protocol. Pointwise
95% intervals use 1,000 bootstrap draws, seed 2026, without multiplicity
adjustment. Different tables must not be pooled into a single matched protocol.

### external_prompt.csv

Source: [audited table](docs/evaluation/external_prompt.csv).

| Dataset / target | Model / condition / form | Metric / reference | Estimate | CI low | CI high | Rows | Valid | Clusters | Bootstrap unit | Source run |
|---|---|---|---:|---:|---:|---:|---:|---:|---|---|
| all/ | mdm/verbatim | hit_travel/ | 0.18122977346278316 | 0.11003236245954691 | 0.255663430420712 | 417 | 309 | 103 | sequence_id | 118395 |
| all/ | mdm/rephrased | hit_travel/ | 0.18122977346278316 | 0.11003236245954691 | 0.25250809061488666 | 417 | 309 | 103 | sequence_id | 118395 |
| all/ | t2m_gpt/verbatim | hit_travel/ | 0.3171521035598705 | 0.24271844660194175 | 0.3948220064724918 | 417 | 308 | 103 | sequence_id | 118563 |
| all/ | t2m_gpt/rephrased | hit_travel/ | 0.2750809061488673 | 0.20703883495145628 | 0.34627831715210344 | 417 | 300 | 103 | sequence_id | 118563 |
| all/ | motiongpt/verbatim | hit_travel/ | 0.32524271844660185 | 0.25728155339805825 | 0.39324433656957924 | 417 | 303 | 103 | sequence_id | 118565 |
| all/ | motiongpt/rephrased | hit_travel/ | 0.3559870550161813 | 0.29126213592233013 | 0.4271844660194174 | 417 | 293 | 103 | sequence_id | 118565 |
| all/ | retrieval_text_only/retrieval_text_only/control | hit_travel/ | 0.6213592233009708 | 0.5372168284789645 | 0.7055016181229774 | 417 | 309 | 103 | sequence_id | 2811 |
| all/ | phi_text/phi_text/control | hit_travel/ | 0.6957928802588996 | 0.6375404530744335 | 0.7572815533980584 | 417 | 309 | 103 | sequence_id | 67022732 |
| all/ | phi_no_text/phi_no_text/control | hit_travel/ | 0.23624595469255658 | 0.18770226537216828 | 0.2880258899676375 | 417 | 309 | 103 | sequence_id | 67022732 |
| all/ | oracle/oracle/control | hit_travel/ | 0.7216828478964401 | 0.6439320388349513 | 0.7961165048543689 | 417 | 309 | 103 | sequence_id | 67022732 |

### external_tokenizers.csv

Source: [audited table](docs/evaluation/external_tokenizers.csv).

| Dataset / target | Model / condition / form | Metric / reference | Estimate | CI low | CI high | Rows | Valid | Clusters | Bootstrap unit | Source run |
|---|---|---|---:|---:|---:|---:|---:|---:|---|---|
| aistpp/ | rhythmflow | joint_cm/ | 19.799851274490358 | 17.41342757403851 | 22.56391289194425 | 120 |  | 20 | sequence_id | 67022732 |
| aistpp/ | t2m_gpt | joint_cm/ | 22.576510739326476 | 17.034225132465362 | 28.131049869060515 | 40 |  | 20 | sequence_id | external_tokenizers |
| aistpp/ | motiongpt | joint_cm/ | 20.715036427974702 | 16.113897760510444 | 25.66339177697897 | 40 |  | 20 | sequence_id | external_tokenizers |
| aistpp/ | bailando_vq | joint_cm/ | 15.698192715644836 | 11.98944512039423 | 19.9469290715456 | 40 |  | 20 | sequence_id | external_tokenizers |

### transfer.csv

Source: [audited table](docs/evaluation/transfer.csv).

| Dataset / target | Model / condition / form | Metric / reference | Estimate | CI low | CI high | Rows | Valid | Clusters | Bootstrap unit | Source run |
|---|---|---|---:|---:|---:|---:|---:|---:|---|---|
| 100style/lafan1 | correct | spearman_travel/ | 0.9118583285936008 | 0.8663181824209659 | 0.9362585660060061 | 146 | 146 | 73 | sequence_id | 2811 |
| aistpp/finedance | correct | spearman_travel/ | 0.7671669793621013 | 0.5088370339358855 | 0.9110607644125777 | 40 | 40 | 20 | sequence_id | 2811 |
| aistpp/motorica | correct | spearman_travel/ | 0.7729831144465291 | 0.48662938167244185 | 0.9137114973379344 | 40 | 40 | 20 | sequence_id | 2811 |
| finedance/aistpp | correct | spearman_travel/ | 0.6969033811139075 | 0.5126054850905655 | 0.8335508562389805 | 38 | 38 | 19 | sequence_id | 2811 |
| finedance/motorica | correct | spearman_travel/ | 0.6923076923076923 | 0.5221800535716736 | 0.8196815776971219 | 38 | 38 | 19 | sequence_id | 2811 |
| motorica/aistpp | correct | spearman_travel/ | 0.7553366174055829 | 0.46910161208428536 | 0.879588072443608 | 28 | 28 | 14 | sequence_id | 2811 |
| motorica/finedance | correct | spearman_travel/ | 0.8549534756431308 | 0.6137954785636593 | 0.9577054700384827 | 28 | 28 | 14 | sequence_id | 2811 |
| motorica/motorica | correct | spearman_travel/ | 0.7454844006568144 | 0.48892643056274865 | 0.8823893819642393 | 28 | 28 | 14 | sequence_id | 2811 |

### music.csv

These rows use the historical all-eligible subset (nine finite track clusters).
They are not the primary 16-sequence/eight-track matched EDGE comparison.
For that primary protocol, the authoritative external_music.csv reports
RhythmFlow bounce crossover 0.164 [-0.039, 0.386], EDGE 0.233 [-0.127, 0.569],
and Bailando -0.006 [-0.158, 0.149]. Those track-cluster intervals include zero.

Source: [audited table](docs/evaluation/music.csv).

| Dataset / target | Model / condition / form | Metric / reference | Estimate | CI low | CI high | Rows | Valid | Clusters | Bootstrap unit | Source run |
|---|---|---|---:|---:|---:|---:|---:|---:|---|---|
| aistpp/ | beat_own_0.2 | bounce_own_minus_wrong/beat_wrong_0.2 | 0.1569707353111791 | -0.016089128500146887 | 0.3622681582886532 | 60 | 54 | 9 | track | 2811 |
| aistpp/ | beat_own_0.2 | accel_cm_per_frame2/beat_wrong_0.2 | -0.02097351948420207 | -0.04100435147682826 | -0.007247249111533168 | 60 | 60 | 10 | track | 2811 |
| aistpp/ | beat_own_0.2 | bounce_own_minus_wrong/ordinary | 0.04046395402298901 | -0.10157050771350706 | 0.186578986228805 | 60 | 54 | 9 | track | 2811 |
| aistpp/ | beat_own_0.2 | accel_cm_per_frame2/ordinary | 0.1378382513920466 | 0.11468454102675121 | 0.15717483503123125 | 60 | 60 | 10 | track | 2811 |
| aistpp/ | beat_own_0.2 | bounce_own_minus_wrong/beat_wrong_0.2 | 0.16394854989019286 | -0.038927558647663764 | 0.38602459957510654 | 48 | 48 | 8 | track | 2811 |
| aistpp/ | beat_own_0.2 | accel_cm_per_frame2/beat_wrong_0.2 | -0.02545604109764099 | -0.048019984892259046 | -0.009624953210974736 | 48 | 48 | 8 | track | 2811 |
| aistpp/ | beat_own_0.2 | bounce_own_minus_wrong/ordinary | 0.08714928525015556 | -0.028004311521544097 | 0.23683768487325443 | 48 | 48 | 8 | track | 2811 |
| aistpp/ | beat_own_0.2 | accel_cm_per_frame2/ordinary | 0.13603046350181103 | 0.10922902269909779 | 0.15827333275228736 | 48 | 48 | 8 | track | 2811 |



## Further qualifications and unfinished work

- Caption-only retrieval exceeds Phi reach by about 7.4 percentage points
  (pointwise paired CI [2.3, 12.6]); preserve this negative finding.
- Historical 4.47 versus 3.74 teacher-forced bits/action lacks independently
  identified exact raw-run provenance. The newer archived test evaluation is
  distinct: no text 4.692 [4.507, 4.873], text 3.891 [3.672, 4.101], 139 windows,
  six contexts, 834 rows. It teacher-forces previous ground-truth action symbols;
  it is not generated-motion likelihood or the nominal action payload.
- SLERP has lower seam acceleration in the established reference-keyframe
  task; this does not contradict B's different prompt/seam population.
- Specialized published in-betweening methods have lower reported L2P under
  unmatched protocols. Historical overwriting and Gaussian samplers on bridge
  checkpoints remain diagnostics. Stage 1 EMA and Qin local seam evaluations
  remain pending; SAN/R2ET retraining is not authorized or performed.
- External prompt originals and rephrases, tokenizers, EDGE and Bailando were
  reused without reruns. Missing prompt outputs, skeleton mismatch, training
  exposure and conversion/alignment caveats remain in their original documentation.
- Articulation spectral negatives and inconclusive AIST++ music specificity
  remain in the existing evaluation tables. No learned feature extractor was trained.
- Stored bridge fit and code-cache builder provenance remain unresolved.
  Motorica is excluded from gradient training but not all preprocessing fits.

## Audits, resources, artifacts and publication state

A independent points, exact archived checks and bootstrap replay passed. B
independent points, four bootstrap-table replays, 258 raw trajectory checks
and 1,440 stage-dial recomputations passed. C independently reproduces 2,304
aggregate/paired point estimates (max difference 1.78e-15), four statistical
replays are byte-identical, and all 1,200 corrected rows are CPU-reproducible
from saved arrays. Regression tests: nine original plus 21 contribution tests,
30 passed. All intervals remain pointwise with no multiplicity adjustment.

Thirteen recorded Slurm allocations (including smoke, superseded diagnostics,
one pre-allocation cancellation and corrective replay) total **3,436 allocated
GPU-seconds = 0.954444 GPU-hours** on a single 16 GB V100. This is allocated
wall time, not active accelerator time, and excludes earlier project/external
baseline jobs. All are terminal; no new inference is pending for A/B/C.
See [accounting](docs/evaluation/contributions/temporal/gpu_accounting.csv).

HOME artifact root: `/home/hnyu/rhythmflow-542final/eval/`:

- `contribution-noise-width-v1/`: plan, gap shards, merged-v1, statistics-v1,
  statistics-replay-v1, audit-all-gaps-v1.json, independent-statistical-audit-v1.json.
- `contribution-prompt-seams-v2/`: plan, rotation-smoke-v1, rotation-full-v1,
  statistics-v1, independent-trajectory-audit-v1.json,
  independent-statistics-audit-v1.json, previews-primary-v1/prompt00_comparison.mp4.
- `contribution-temporal-shift-v1/`: original plan, full-v1 residuals and
  wrapped diagnostics, original-source archive; keep separate from corrected scores.
- `contribution-temporal-boundary-v2/`: plan.json, smoke-v1, full-v1,
  four statistics-*-v1 and replay directories, cached score audit and independent
  statistical audit. Cached joints/audio arrays remain here, not in Git.
- `contribution-code-statistics-v2/`: code statistics, frequencies, provenance
  and within-Motorica geometry audit; v1 superseded field names remain archived.
- `contribution-gpu-accounting-final-v1/`: complete accounting capture.

Compact release data: [table index](docs/evaluation/contributions/README.md).
[Figure index](docs/evaluation/contributions/FIGURE_INDEX.md).
[Reproduction](experiments/CONTRIBUTION_REPRODUCTION.md).
[Implementation audit](CONTRIBUTION_IMPLEMENTATION_AUDIT.md).
No raw weights, data, audio, motion archives, videos, environments or Slurm logs
are part of this release. Existing checkpoints and historical figures are preserved.
No LaTeX or Overleaf files are changed; revised paper claims require independent review.

A run metadata lacks a contemporaneous inference-script digest; present source
bytes are hashed by the release manifest, not retroactively attributed to Slurm.
B and corrected C inference-script hashes match the released source exactly.

## Release serialization

The HOME inference/statistical artifacts retain their original bytes. Git CSV
release copies use LF line endings to pass whitespace checks; all parsed rows
match the source artifacts exactly. Source and release hashes are distinct in
export provenance and the release manifest. Original CRLF publication copies
are additionally archived at HOME eval/contribution-release-original-crlf-v1.tar.gz.
Bootstrap byte-identity claims compare original HOME tables to original HOME
replays, not normalized Git copies. Frozen assignment hashes identify the HOME
source CSV; the Git copy has LF line endings and its own manifest hash.
