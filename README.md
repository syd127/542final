# RhythmFlow

Human motion generation and in-betweening with conditional flow matching.

One generator for many bodies. It takes a skeleton as an input, is trained on five
motion datasets without retargeting, and is driven by discrete **latent actions**
that it learns by itself, so motion can be read from one body and played on another.
Keyframes are built into the starting noise, so they land exactly. A language model
writes the latent actions from a prompt phrased in kinematic terms.

![Method overview. Generating: a prompt is planned into one caption per two seconds, a language model writes four latent actions per caption (or an encoder reads them from a real clip), and a flow-matching generator turns them into motion on the given skeleton, with optional keyframes and sound. Training: three stages.](docs/method.png)

This file records what was built, what the numbers say, and what did **not** work.

## Paper

[View Latest Paper (PDF)](https://github.com/syd127/542final/blob/paper-preview/RhythmFlow.pdf) |
[LaTeX Source](paper/main.tex) |
[Overleaf Project](https://www.overleaf.com/project/6ac85a44ee8ab51d49cf353b) |
[Editing and Sync Guide](docs/paper-workflow.md)

[![Paper build status](https://github.com/syd127/542final/actions/workflows/build-paper.yml/badge.svg?branch=main)](https://github.com/syd127/542final/actions/workflows/build-paper.yml)

## Demos

**In-betweening.** The first and last frames (grey ghosts) are given and the generator
fills the two seconds between. The keyframes land exactly, by construction, and each
seed gives a different motion.

![Three different in-betweens for the same two keyframes, next to the real clip](docs/inbetween.gif)

**One set of latent actions, different bodies.** The actions are read from a real AIST++
clip and played on two other skeletons. The model never trained on the Motorica one.

![A real clip and the same latent actions on the 100STYLE and Motorica skeletons](docs/transfer.gif)

**Prompts.** Travel and height follow the prompt reliably. Speed and reach do not yet.

![Two hip-hop prompts, one travelling and one staying in place](docs/prompt_travel.gif)

![A low zombie walk on the LaFAN1 skeleton](docs/prompt_zombie.gif)

## How it works

```
prompt ──(planner, optional)──► one caption per 2 s ──(language model)──► 4 latent actions per 2 s
                                                                                 │
        skeleton (rest pose, joint names, graph) ───────────────────────────────►│
        keyframes (optional, exact) ────────────────────────────────────────────►│
                                                                                 ▼
                                                                        generator ──► motion
```

| Part | What it is |
|---|---|
| Generator | A flow-matching transformer over one token per joint per frame (2-second clips, up to 24 joints, 25 M parameters). Each block attends across the joints of a frame, then along time. The skeleton enters as rest-pose offsets, joint names from a shared vocabulary, and an attention bias from the skeleton graph, as in AnyTop |
| Latent actions | An encoder reads a clean clip, pools over joints, and emits one of 64 codes per half second (finite scalar quantisation). It trains end to end with the generator; the flow loss is its only signal. Pooling over joints is what makes a code independent of the body |
| Keyframe bridge | Sampling starts from the interpolation between the known poses plus noise that is zero on a keyframe and grows with distance from it. A keyframe never moves during sampling. The growth curve is measured on real motion, not chosen |
| Captions | No dataset has text, so each 2-second window gets a sentence from what is known: its label (dance genre, walking style, action) and five measured kinematic "dials" as graded words, e.g. `popping dance, fast, low to the ground, limbs stretched wide` |
| Prior | Phi-4-mini, frozen, with low-rank adapters and a small action head, fine-tuned to write a window's four latent actions from its caption |
| Planner | A frozen copy of the same language model rewrites a free-form instruction into one caption per window, using only phrases the prior was trained on |

Longer clips are chained: the last 4 frames of one window are the exact first frames of
the next, so windows join without blending.

## 1. Experimental Setup

The final evaluation uses pretrained checkpoints for inference, deterministic baselines, and CPU analysis. Evaluation added no training or fine-tuning. **Corrected** results come from targeted test run 2811. **Archived** results come from test run 67022732, including the LaFAN1 benchmark and the Phi controls reused on identical caption windows. Sampler, guidance, and timing **diagnostics** are identified separately. **Locally evaluated external baselines** use released weights on our frozen inputs. **Published LaFAN1 comparisons** quote author-reported L2P under the cited protocols. The [final evaluation summary](FINAL_EVALUATION_SUMMARY.md), [provenance audit](EVALUATION_PROVENANCE.md), and [audited tables and figure index](docs/evaluation/figures/README.md) describe the protocols and results.

| Dataset | Test sequences | Motion and short keyframe windows | Caption windows |
| --- | ---: | ---: | ---: |
| AIST++ | 20 | 40 | 20 |
| FineDance | 19 | 38 | 19 |
| Motorica | 14 | 28 | 14 |
| LaFAN1 | 13 | 26 | 13 |
| 100STYLE | 73 | 146 | 73 |
| **Total** | **139** | **278** | **139** |

The motion and caption suites use 60-frame clips at 30 fps. The transfer suite has 386 source-window/target assignments across eight dataset pairs. The separate LaFAN1 Subject 5 benchmark has 2,232 window starts per gap across 13 sequences. The music evaluation uses 218 source windows across 50 sequences on AIST++, FineDance, and Motorica. Forty sequences have BPM- and beat-count-matched donors.

- **Checkpoints.** The EMA generator is `weights/generator.pt` at step 254,000 with bridge step 100,000. The Phi-4-mini LoRA prior is `weights/prior.pt` at step 10,000 with the `bridge_loo` cache tag. Caption-only retrieval uses cached training-donor codes and the same generator. The checkpoint configuration excludes Motorica from gradient training. Motorica contributed to packed normalization, and the provenance audit limits claims of complete data isolation.
- **Pairing and seeds.** Most stochastic comparisons use five Euler network evaluations and reuse noise from the same source sequence, window start, and seed. Reconstruction, caption retrieval, and music use noise seeds 0, 1, and 2. Corrected transfer uses seed 0, target-assignment seed 111, and the same donor seeds as corrected wrong-action reconstruction (101, 202, and 303). The matched music donor seed is 404. Deterministic baselines and diagnostic subsets are labeled in their tables.
- **Metrics.** We report mean per-joint position error (MPJPE), source ID recovery, seed diversity, contact-masked foot skating, and normalized articulation power-spectrum distance. Keyframe metrics include landing error, seam acceleration, and the LaFAN1 position, quaternion, and power-spectrum metrics (L2P, L2Q, NPSS). Transfer uses Spearman rank correlation. Prompt evaluation uses requested-attribute hit rates and teacher-forced bits per action. Music evaluation measures beat-lock specificity and motion roughness.
- **Uncertainty.** Brackets give pointwise 95% percentile bootstrap confidence intervals from 1,000 draws with seed 2026. Repeated noise seeds and donor assignments stay within source-sequence clusters. AIST++ music uses own-track clusters for the primary analysis and reports sequence clustering as a sensitivity check. Reused donors or targets may introduce dependence across clusters. Intervals use no multiple-comparison adjustment.

## 2. Baseline Comparisons

| Research task | RhythmFlow method | Comparisons and controls | Main metric | Main result | Status |
| --- | --- | --- | --- | --- | --- |
| Motion reconstruction | Generate with correct latent actions | Wrong and no actions; AIST++ external tokenizers | MPJPE and bits/s | Correct actions reduce joint error on all five datasets. External tokenizer errors depend on bitrate and joint space. | Corrected test and CPU tokenizer evaluation complete |
| Motion in-betweening | Keyframe bridge | SLERP, zero velocity, and published LaFAN1 references | L2P, L2Q, NPSS, landing and seam acceleration | The bridge improves long-gap LaFAN1 errors relative to SLERP and zero velocity. Published learned methods report lower L2P at overlapping gaps. | Archived benchmark, CPU seam audit, and literature comparison |
| Cross-skeleton transfer | Generate on the target from source latent actions | Direct retargeting, same-body generation, wrong actions and no actions | Spearman correlation across five dials | Travel retains source order in several transfers. Direct retargeting has full source-motion access. | Corrected test complete |
| Text-to-motion | Phi with caption text | Caption-only retrieval, no text, oracle reference actions; MDM, MotionGPT and T2M-GPT on the same captions | Requested-attribute hit rate | Phi has a higher travel point estimate. Caption-only retrieval leads on reach in the paired pointwise interval. | Corrected retrieval and external prompt comparisons complete |
| Music-conditioned motion | Own-track beat-shaped noise | Ordinary noise, swapped-track noise and post-hoc retiming; EDGE and Bailando on paired AIST++ tracks | Bounce specificity and acceleration | EDGE, RhythmFlow and Bailando crossover intervals include zero; EDGE has higher own-arm acceleration and roughness. | Corrected test and external EDGE/Bailando comparisons complete |

### Motion In-betweening

The archived **LaFAN1 Subject 5** benchmark compares the RhythmFlow Keyframe Bridge with SLERP and zero velocity at four gap lengths. L2P and L2Q are window-weighted. NPSS uses reference spectral-power weighting. All three metrics favor lower values.

| Gap (frames) | Method | L2P [95% CI] | L2Q [95% CI] | NPSS [95% CI] |
| --- | ---: | ---: | ---: | ---: |
| 5 | Zero velocity | 1.523 [1.329, 1.761] | 0.563 [0.511, 0.624] | 0.0053 [0.0043, 0.0064] |
| 5 | SLERP | 0.373 [0.320, 0.431] | 0.219 [0.193, 0.250] | 0.0023 [0.0018, 0.0029] |
| 5 | Bridge | 0.350 [0.316, 0.390] | 0.205 [0.180, 0.232] | 0.0024 [0.0019, 0.0030] |
| 15 | Zero velocity | 3.694 [3.221, 4.319] | 1.097 [0.999, 1.199] | 0.0522 [0.0423, 0.0638] |
| 15 | SLERP | 1.249 [1.112, 1.423] | 0.617 [0.549, 0.700] | 0.0391 [0.0303, 0.0487] |
| 15 | Bridge | 0.814 [0.713, 0.918] | 0.458 [0.399, 0.514] | 0.0314 [0.0236, 0.0398] |
| 30 | Zero velocity | 6.600 [5.646, 7.836] | 1.506 [1.388, 1.648] | 0.2318 [0.1906, 0.2795] |
| 30 | SLERP | 2.316 [2.088, 2.589] | 0.976 [0.877, 1.095] | 0.2013 [0.1586, 0.2498] |
| 30 | Bridge | 1.522 [1.381, 1.647] | 0.756 [0.681, 0.835] | 0.1586 [0.1221, 0.1911] |
| 45 | Zero velocity | 9.329 [7.919, 11.218] | 1.813 [1.669, 1.984] | 0.4918 [0.4117, 0.5883] |
| 45 | SLERP | 3.447 [3.045, 4.047] | 1.246 [1.119, 1.401] | 0.4493 [0.3722, 0.5475] |
| 45 | Bridge | 2.297 [2.107, 2.501] | 1.046 [0.947, 1.141] | 0.3838 [0.3056, 0.4716] |

The bridge improves L2P and L2Q over SLERP at the evaluated gaps. At 5 frames the bridge has a slightly higher NPSS point estimate than SLERP, and their intervals overlap. See the [LaFAN1 benchmark curves](docs/evaluation/figures/04_lafan1_benchmark.pdf).

On the separate 278-window test (two keyframes at each end), **bridge and SLERP both have 0 cm landing error** in all five datasets. Below, seam acceleration is a CPU estimate obtained from archived ratios and decoded reference acceleration.

| Dataset | Bridge seam (cm/frame²) [95% CI] | SLERP seam (cm/frame²) [95% CI] |
| --- | ---: | ---: |
| AIST++ | 1.185 [0.896, 1.472] | 0.776 [0.577, 0.961] |
| FineDance | 0.687 [0.590, 0.797] | 0.474 [0.409, 0.542] |
| Motorica | 1.134 [1.000, 1.258] | 0.554 [0.444, 0.665] |
| LaFAN1 | 1.302 [1.165, 1.461] | 0.974 [0.818, 1.131] |
| 100STYLE | 0.738 [0.662, 0.816] | 0.545 [0.467, 0.622] |

The [keyframe figure](docs/evaluation/figures/05_keyframe_landing_seams.pdf) separates bridge and SLERP from Gaussian sampler diagnostics. The matched Stage 1 Gaussian comparison is pending a verified EMA checkpoint.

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

See the [external baseline protocol and job status](docs/evaluation/external_baselines.md) and [audited tokenizer CSV](docs/evaluation/external_tokenizers.csv) for pairing keys, denominators and the effective bitrate of padded inputs.

### Cross-skeleton Transfer

Corrected run 2811 excludes the source and all three action donors from the transfer target and evaluates fresh controls on paired targets. **Direct joint-name retargeting reads the source motion.** It copies local rotations by joint name and scales root displacement, so its inputs contain more detail than latent-action codes. The same-body condition reconstructs on the source skeleton. Wrong-action estimates average the three donor-specific correlations.

The table shows an example corrected transfer, AIST++ → FineDance (40 windows from 20 source sequences). Each cell is the correlation between source and output on the named dial.

| Dial (Spearman ρ [95% CI]) | Correct | Wrong | No actions | Same body | Direct retarget |
| --- | ---: | ---: | ---: | ---: | ---: |
| Energy | 0.17 [-0.10, 0.39] | 0.03 [-0.19, 0.24] | -0.16 [-0.42, 0.11] | 0.48 [0.19, 0.65] | 0.99 [0.96, 1.00] |
| Travel | 0.77 [0.51, 0.91] | -0.03 [-0.28, 0.26] | 0.13 [-0.20, 0.45] | 0.75 [0.45, 0.91] | 1.00 [1.00, 1.00] |
| Level | 0.45 [0.12, 0.72] | 0.17 [-0.15, 0.41] | 0.04 [-0.28, 0.33] | 0.61 [0.30, 0.77] | 1.00 [1.00, 1.00] |
| Reach | 0.46 [0.11, 0.71] | 0.02 [-0.31, 0.32] | 0.18 [-0.20, 0.52] | 0.51 [0.20, 0.73] | 1.00 [0.98, 1.00] |
| Upper/lower | 0.24 [-0.26, 0.67] | 0.07 [-0.23, 0.35] | 0.03 [-0.36, 0.45] | 0.18 [-0.07, 0.41] | 0.99 [0.96, 1.00] |

The [five-dial transfer heatmaps](docs/evaluation/figures/03_transfer_dials.pdf) cover all eight dataset pairs and display pointwise intervals. The [transfer CSV](docs/evaluation/transfer.csv) includes individual donors and paired differences. These correlations measure descriptor preservation. They provide limited evidence about naturalness or fidelity to a reference target motion.

### Text-to-Motion

The corrected caption-only lookup ranks eligible training captions using only the requested action and attributes. Its outputs are matched to archived Phi text, Phi with text dropped, and oracle reference actions on the same 139 windows and noise seeds (417 rows per condition). Only windows requesting a given dial contribute to its hit rate. Brackets give pointwise 95% intervals for all arms and paired differences.

| Dial | Valid pairs / sequences | No text, % | Phi text, % | Caption retrieval, % | Oracle, % | Retrieval minus Phi, pp [95% CI] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Energy | 300 / 100 | 31.7 [24.3, 38.0] | 49.7 [41.3, 57.7] | 51.3 [42.3, 60.3] | 45.3 [37.0, 54.0] | 1.7 [-4.7, 8.3] |
| Travel | 309 / 103 | 23.6 [18.8, 28.8] | 69.6 [63.8, 75.7] | 62.1 [53.7, 70.6] | 72.2 [64.4, 79.6] | -7.4 [-16.2, 1.9] |
| Level | 297 / 99 | 13.8 [10.1, 17.5] | 33.7 [27.3, 39.4] | 29.3 [22.9, 36.0] | 35.7 [28.6, 43.4] | -4.4 [-10.8, 2.0] |
| Reach | 309 / 103 | 36.6 [29.4, 44.3] | 37.5 [30.4, 45.0] | 45.0 [37.2, 52.8] | 40.8 [33.7, 48.2] | 7.4 [2.3, 12.6] |
| Upper/lower | 333 / 111 | 30.6 [25.2, 36.6] | 40.8 [34.8, 47.2] | 39.9 [33.3, 46.5] | 39.6 [33.3, 45.9] | -0.9 [-7.5, 5.4] |

Caption-only retrieval outperforms Phi on **reach by 7.4 percentage points [2.3, 12.6]** in the paired pointwise interval. The other four intervals include zero. The archived `retrieval_gt_dial` arm used ground-truth dials to pick donors and remains a separate diagnostic in the [retrieval CSV](docs/evaluation/retrieval.csv). The [prompt figure](docs/evaluation/figures/06_prompt_hit_rates.pdf) shows the clean comparison.

**External prompt models.** MDM, T2M-GPT and MotionGPT were scored on the same 139 held-out caption windows with three seeds and two caption forms. Their pooled travel hit rates range from 18.1% to 35.6%, compared with 69.6% for Phi; all six paired travel intervals favor Phi. The fixed rephrase improves T2M-GPT reach but reduces T2M-GPT energy and MotionGPT reach. HumanML3D checkpoints output a 22-joint body, and level uses dataset-specific quantiles. See the [external prompt results](docs/evaluation/external_baseline_results.md#prompt-conditioning) and [paired comparison figure](docs/evaluation/figures/external_prompt_paired.pdf).

### Music-conditioned Motion

Beat-shaped noise injects beat-phase information while holding source actions fixed. The ordinary-noise arm omits that cue. Swapped-track conditioning uses a distinct track from the same dataset and split, matched where possible within 10 BPM and two interior beats. Post-hoc retiming warps finished motion toward beats from the own or swapped track. Run 2811 includes 1,250 sequence-level rows. The primary table uses the 40 matched sequences and mix 0.2.

| Dataset | Pairs / clusters | Crossover vs swapped [95% CI] | Crossover vs ordinary [95% CI] | Acceleration vs ordinary (cm/frame²) [95% CI] |
| --- | ---: | ---: | ---: | ---: |
| AIST++ | 48 / 8 | 0.164 [-0.039, 0.386] | 0.087 [-0.028, 0.237] | 0.136 [0.109, 0.158] |
| FineDance | 48 / 16 | 0.578 [0.361, 0.806] | 0.287 [0.143, 0.458] | 0.126 [0.116, 0.135] |
| Motorica | 24 / 8 | 0.607 [0.275, 0.948] | 0.358 [0.134, 0.574] | 0.142 [0.123, 0.162] |

The bounce crossover compares own-minus-swapped beat lock across conditioning arms. The acceleration comparison uses ordinary noise as its reference. FineDance and Motorica retain positive crossover effects. AIST++ own-track-cluster intervals include zero, and its swapped contrast is sensitive to the cluster unit. Across datasets, the absolute acceleration increase versus ordinary noise rises from 0.025–0.031 cm/frame² at mix 0.1 to 0.308–0.337 cm/frame² at mix 0.3. Own-track post-hoc retiming has bounce-specificity intervals that include zero in all three matched subsets. See the [music trade-off figure](docs/evaluation/figures/13_music_tradeoff.pdf) and [music CSV](docs/evaluation/music.csv) for both retiming arms, dose settings, and sensitivity analyses. Phase-shifting real motion can also move the lock metric. Perceptual musicality remains untested.

**External AIST++ music baselines.** The matched analysis covers 16 sequences and eight own-track clusters. RhythmFlow (run 2811) has a bounce-lock crossover of 0.164 [−0.039, 0.386], EDGE (job 158153) 0.233 [−0.127, 0.569], and deterministic Bailando (job 119228) −0.006 [−0.158, 0.149]. All three track-cluster intervals include zero, as do the paired EDGE-minus-RhythmFlow and EDGE-minus-Bailando crossover intervals. The sequence-clustered RhythmFlow bounce interval excludes zero, so its inference depends on the cluster unit. EDGE has higher own-arm acceleration than RhythmFlow by 0.934 cm/frame² [0.740, 1.133] and than Bailando by 1.460 [1.159, 1.757]. Bailando's released actor-critic used target test music, and its audio-only generation has a different conditioning contract; EDGE also uses a native Jukebox frontend rather than RhythmFlow's beat-shaped noise and fixed source actions. See the [external music table, coverage, and sensitivity analysis](docs/evaluation/external_baseline_results.md#aist-music-conditioning).

## 3. Ablation Studies

These are **inference-time ablations or diagnostics**. Sampling, conditioning, and scoring vary while the pretrained model weights stay fixed. The bridge-versus-Gaussian comparisons on the bridge checkpoint characterize sampler compatibility. An architecture-level comparison would require independently verified matched checkpoints.

| Component or variable | Variants | Research question | Metrics | Main finding | Limitation |
| --- | --- | --- | --- | --- | --- |
| Latent-action input | Correct, wrong, no actions; three wrong-donor seeds | Do source-matched actions improve motion? | MPJPE, recovery, seed diversity, skating, articulation spectral distance | Correct actions reduce MPJPE throughout the corrected test. Spectral effects vary by dataset. | Seed diversity is distance from seed 0. Contact skating requires reference contacts. |
| Source actions and target body | Correct, wrong, none, same body, direct retarget | Which source descriptors survive the change of skeleton? | Five Spearman dial correlations | Travel is retained in several corrected cells. | Direct retargeting reads source motion. Shared targets and donors can couple clusters. |
| Keyframe sampling | Bridge, SLERP, Gaussian condition, pin, guide and direct noise optimization (DNO) | Does the sampler preserve endpoints and avoid abrupt seams? | Landing, MPJPE, whole-clip and seam acceleration | Bridge and SLERP reach exact endpoints. Gaussian sampler mismatch can produce large seams. | Guide/DNO cover one window per dataset. The matched Stage 1 test is pending. |
| Sampling budget and time shifts | 2/5/10 Euler evaluations; 15/30-frame shifts | Do extra evaluations improve reconstruction? Does shifting the input commute with generation? | MPJPE, relative equivariance error | More steps did not reliably lower error on the first-batch subset. Time shifts produce nonzero error. | Historical diagnostic with 80 windows at seed 0. |
| Caption and action information | Phi text, no text, caption-only retrieval, oracle actions | How much does the prompt improve control? | Requested-dial hit rates | Text helps travel, energy, and level in the archived controls. The corrected retrieval reach result favors lookup. | Oracle replay also has weak reach. A single bottleneck is unresolved. |
| Prior context | No text, music only, previous only, text only, text plus previous, all context | Which inputs reduce uncertainty in action prediction? | Teacher-forced bits/action | Pooled text-only loss is 3.891 [3.672, 4.101] versus 4.692 [4.507, 4.873] without context. | Previous actions are reference tokens. The loss measures token prediction. |
| Classifier-free guidance | Baseline Phi text, text guidance 3, action guidance 2.5, both | Does stronger guidance improve dial adherence? | Hit rate and paired change | Combined guidance improves level by 16.2 [5.1, 28.3] percentage points. Travel and reach intervals include zero. | Historical seed-0 comparison. |
| Counterfactual prompt wording | Four ordinal levels for each of five dials | Do requested levels order generated motion? | Spearman correlation and exact hit rate | Travel response is consistent in the archived sweep. Other dials vary by dataset. | Two action labels per dataset. Intervals are unstable with few clusters. |
| Prompt planner | Direct free-form text versus generated captions | Does rewriting prompts improve control? | Requested-dial hits and planner fallback | Planned prompts got 4/6 AIST++ travel and 2/6 LaFAN1 level hits, versus 0/6 in each direct case. | Two handwritten examples. Open-vocabulary performance and genre accuracy remain unverified. |
| Beat cue and track identity | Own track, swapped track, ordinary noise; mixes 0.1/0.2/0.3 | Are responses track-specific, and what is the roughness cost? | Bounce, foot and body lock; acceleration, beat alignment and code recovery | Matched bounce specificity is supported for FineDance and Motorica at mix 0.2. Acceleration increases with stronger mixing. | AIST++ depends on the cluster unit. Lock scores have limited perceptual interpretation. |
| Beat timing controls | Real motion phase-shifted toward the swapped track; own/swapped post-hoc retiming | Can editing motion timing change the synchronization score? | Bounce specificity and motion roughness | Phase shifts can change measured lock. Post-hoc retiming does not consistently yield positive own-track specificity. | Computational controls use the recorded clips and tracks. |

## 4. Quantitative Results

### Motion reconstruction and quantitative diagnostics

Corrected run 2811 MPJPE, with pointwise 95% intervals.

| Dataset | Correct MPJPE, cm | Wrong MPJPE, cm | No-action MPJPE, cm | Wrong minus correct, cm [95% CI] |
| --- | ---: | ---: | ---: | ---: |
| AIST++ | 19.80 [17.47, 22.45] | 43.04 [32.91, 54.22] | 34.02 [26.32, 44.18] | 23.24 [14.91, 32.46] |
| FineDance | 18.15 [15.92, 20.57] | 33.31 [28.98, 37.87] | 28.49 [24.38, 33.34] | 15.16 [11.96, 18.64] |
| Motorica | 20.30 [18.63, 21.98] | 37.59 [34.17, 41.21] | 32.58 [27.82, 37.62] | 17.29 [14.93, 19.77] |
| LaFAN1 | 27.16 [23.97, 30.22] | 117.72 [106.14, 129.95] | 97.98 [85.45, 111.19] | 90.56 [77.71, 103.34] |
| 100STYLE | 15.62 [14.30, 16.96] | 92.14 [85.35, 98.57] | 70.97 [64.16, 78.02] | 76.53 [70.41, 82.12] |

The 2,502 corrected wrong-action rows reuse 834 correct and 834 no-action fidelity rows across matched source windows and seed assignments. The 1,112 diversity rows compare seeds 1 and 2 against seed 0 for correct and no-action arms. The [wrong-action figure](docs/evaluation/figures/02_wrong_action_effects.pdf) separates pooled and donor-specific intervals. The [articulation spectra figure](docs/evaluation/figures/11_articulation_spectra.pdf) shows that wrong-minus-correct spectral intervals include zero on AIST++ and Motorica.

Codebook coverage, distribution distances, and foot skating are complementary descriptors. The [code usage](docs/evaluation/figures/09_code_usage.pdf) and [diversity and skating](docs/evaluation/figures/10_diversity_skate.pdf) figures label their cohorts and denominators. The CPU [handcrafted distribution analysis](docs/evaluation/figures/14_handcrafted_distributions.pdf) uses train-IQR scaling for five dial distances and reference-median scaling for acceleration. Learned-feature FID/FMD remains unavailable.

### Evaluation artifacts and reproduction

| Figure group | Publication figures |
| --- | --- |
| Reconstruction and transfer | [MPJPE](docs/evaluation/figures/01_motion_mpjpe.pdf), [wrong-action effects](docs/evaluation/figures/02_wrong_action_effects.pdf), [transfer dials](docs/evaluation/figures/03_transfer_dials.pdf) |
| In-betweening | [LaFAN1 benchmark](docs/evaluation/figures/04_lafan1_benchmark.pdf), [landing and seams](docs/evaluation/figures/05_keyframe_landing_seams.pdf) |
| Language and guidance | [Prompt hits](docs/evaluation/figures/06_prompt_hit_rates.pdf), [prior bits](docs/evaluation/figures/07_prior_bits.pdf), [guidance](docs/evaluation/figures/08_guidance.pdf) |
| Motion diagnostics and distributions | [Code recovery and coverage](docs/evaluation/figures/09_code_usage.pdf), [diversity and skating](docs/evaluation/figures/10_diversity_skate.pdf), [articulation spectra](docs/evaluation/figures/11_articulation_spectra.pdf), [sampling and equivariance](docs/evaluation/figures/12_sampling_equivariance.pdf), [handcrafted distances](docs/evaluation/figures/14_handcrafted_distributions.pdf) |
| Music | [Synchronization and roughness](docs/evaluation/figures/13_music_tradeoff.pdf) |

[![Corrected MPJPE across datasets](docs/evaluation/figures/01_motion_mpjpe.png)](docs/evaluation/figures/01_motion_mpjpe.pdf)
[![Matched prompt hit rates and caption retrieval effects](docs/evaluation/figures/06_prompt_hit_rates.png)](docs/evaluation/figures/06_prompt_hit_rates.pdf)
[![Matched beat specificity and acceleration trade-off](docs/evaluation/figures/13_music_tradeoff.png)](docs/evaluation/figures/13_music_tradeoff.pdf)

The locally evaluated external baselines are summarized in the [external results and figure index](docs/evaluation/external_baseline_results.md). The plots below show paired prompt comparisons and the AIST++ trade-off.

[![External prompt hit-rate differences versus Phi](docs/evaluation/figures/external_prompt_paired.png)](docs/evaluation/figures/external_prompt_paired.pdf)
[![AIST++ bounce-lock crossover and motion roughness for RhythmFlow, EDGE, and Bailando](docs/evaluation/figures/external_music_sync_roughness.png)](docs/evaluation/figures/external_music_sync_roughness.pdf)

The [evaluation supplement](docs/evaluation/README.md) has the original publication figures and complete aggregate CSVs. The [figure index](docs/evaluation/figures/README.md) has captions, source labels, and commands to regenerate all 14 figures. The CPU audit replayed normalization and prior audio statistics and validated six 30 fps frame-aligned audio previews. The [final evaluation summary](FINAL_EVALUATION_SUMMARY.md) preserves the legacy wrong-donor and non-tempo-matched music tables, along with reproduction commands. See [Remaining Limitations and Future Work](#remaining-limitations-and-future-work) for pending comparisons and optional extensions.

- Inference entry points include [motion and keyframes](experiments/eval_motion.py), [prompt conditioning](experiments/eval_prompt.py), and [music conditioning](experiments/eval_beats.py).
- Analysis and execution entry points include [archived statistics](experiments/eval_summary.py), [targeted audit](experiments/eval_targeted_audit.py), and the [Great Lakes job script](experiments/eval_job.sh).

## Historical Results

The following baselines, checkpoints, and protocols are historical. The archived test run and subsequent CPU audit are described above.

### The generator, and the unseen skeleton

Mean joint error of sampled 2-second clips, with and without latent actions read from
the real clip (400,000 steps).

| Dataset | With actions | Without | Codes in use (of 64) |
|---|---|---|---|
| AIST++ | 20.9 cm | 33.2 cm | 45 |
| FineDance | 18.5 cm | 29.7 cm | 46 |
| **Motorica (never seen)** | 21.1 cm | 33.1 cm | 51 |
| LaFAN1 | 35.0 cm | 150.4 cm | 42 |
| 100STYLE | 19.4 cm | 81.5 cm | 46 |

The historically held-out Motorica skeleton landed within a centimetre of the seen dance sets in this comparison. A model that did
train on Motorica reached 18.5 cm on it at the point we stopped it, against 22.1 cm for
the held-out model at the same step.

### Latent actions transfer between bodies

Actions are read from a clip on one skeleton and played on another. The score is the
rank correlation between the source clip's kinematic dials and the output's, averaged
over the five dials (192 clip pairs per row).

| Actions from → body | Actions | Wrong actions | Same body (ceiling) |
|---|---|---|---|
| AIST++ → FineDance | 0.29 | 0.03 | 0.36 |
| 100STYLE → LaFAN1 | 0.39 | −0.01 | 0.46 |
| AIST++ → **Motorica** | 0.33 | 0.02 | 0.38 |
| FineDance → **Motorica** | 0.36 | 0.03 | 0.39 |
| **Motorica** → AIST++ | 0.41 | −0.02 | 0.34 |
| **Motorica** → **Motorica** | 0.32 | −0.05 | 0.28 |

- Actions transfer almost as well to another body as to their own, including to and from
  the unseen skeleton. Wrong or missing actions score about zero.
- **The codes carry limited information.** Travel comes through at 0.74–0.88 and height
  at 0.2–0.55; energy, reach and upper-versus-lower emphasis at 0.0–0.5. Four codes per
  clip mostly say where the body goes and how high it is.
- On the LaFAN1 body, dance actions come out crouched. LaFAN1 has a lot of crawling
  data and a rest pose that is not a T-pose.

### Keyframes

In-betweening with 2-frame strips at both ends. "Seam" is acceleration around the
keyframes relative to the real clip; 1.0 would be indistinguishable.

| Dataset | Bridge | Overwrite keyframes ("pinning") | Keyframes as input only |
|---|---|---|---|
| AIST++ | **0 cm**, 5.3x | 0 cm, 13.2x | 2.2 cm off, 10.0x |
| FineDance | **0 cm**, 1.6x | 0 cm, 4.2x | 2.0 cm off, 2.5x |
| Motorica (never seen) | **0 cm**, 2.0x | 0 cm, 6.2x | 4.4 cm off, 2.7x |
| LaFAN1 | **0 cm**, 3.1x | 0 cm, 6.4x | 6.3 cm off, 3.9x |
| 100STYLE | **0 cm**, 3.3x | 0 cm, 8.4x | 3.1 cm off, 5.2x |

- Overwriting keyframes lands them but leaves a pop: the neighbouring frames followed
  the model's own, slightly different, idea of where the keyframe was.
- The bridge lands them exactly with a seam 2.5–3x smoother than overwriting, at no
  extra sampling cost, and free generation is unchanged. It is not yet at 1.0.
- Optimising the starting noise (DNO) also removes the pop (seam 0.5–1.0x on an earlier
  checkpoint) but costs about 200 network passes per clip instead of 5. A hand-written
  guidance step made the seam worse.
- The bridge window is measured: a real pose has drifted 0.13 standard deviations one
  frame after a known one, 0.48 after five, 0.88 after 59.

### Prompts

Bits needed to predict one latent action, lower is better.

| Inputs given | Small transformer baseline | Fine-tuned Phi-4-mini |
|---|---|---|
| Nothing | 4.43 | 4.47 |
| Music only | 4.37 | 4.43 |
| Preceding actions only | 3.93 | 4.02 |
| Text only | 3.98 | **3.74** |
| All three | 3.72 | **3.59** |

A caption removes about 0.7 of 4.5 bits: it narrows the choice of action without
fixing it. End to end, with the words asked for compared against the words measured on
the generated motion:

| Asked for | Measured | |
|---|---|---|
| "covering a lot of ground" | travelling in 10 of 10 windows | works |
| "staying in one spot" | in place in 10 of 10 | works |
| "very slowly" | slow in 10 of 10 | works |
| "very low to the ground" | low in 5 of 5 | works |
| "very fast" | fast in 0 of 10 | fails |
| "limbs stretched wide" | compact in 5 of 5 | fails |

- This is the pattern the transfer test predicts: prompts control what the latent
  actions carry (travel, height) and not what they do not (energy, reach).
- Generated motion is biased towards slow.
- Two training-free strength knobs (`--text-guidance`, `--action-guidance`) help only
  slightly: "very fast" in 1 window of 5.
- The planner handles clear instructions with a progression ("a tired robot warming up,
  then dancing hard" becomes robot-style walking, then hip-hop) and misses nuance.

### Music

Music was the original goal and is the main negative result.

- **Real dance barely passes the standard test.** The beat alignment score separates a
  clip's own track from another by only 0.01–0.02. The vertical bounce, averaged around
  each beat, separates them 2.4–4.5x, so that is what we measure. Classical Chinese
  dance in FineDance shows no beat-locking at all.
- **The latent actions barely depend on the music.** Given the caption, the track is
  worth 0.02 bits or less, even on songs heard in training.
- **A trained audio input has no effect on timing**, with the generator frozen or not.
- **Optimising the noise against a beat score is an artefact.** The score rises, but so
  does a control (real motion delayed to fit the *wrong* track), the feet do not follow,
  and the motion moves by under a centimetre.
- **Sound-shaped noise works, at a cost.** Mixing a fixed random projection of the
  beat phase into the starting noise locks the whole body to whichever track shaped it,
  with no training:

| Share of noise from the beat | Bounce lock (given / other track) | Foot lock | Acceleration vs real |
|---|---|---|---|
| Real dance | 1.17 / 0.65 | 0.94 / 0.64 | 1.0x |
| 0 | 0.78 / 0.77 | 0.71 / 0.71 | 1.6x |
| 20% | 1.07 / 0.79 | 1.10 / 0.76 | 2.1x |
| 30% | 1.49 / 0.82 | 1.43 / 0.83 | 2.8x |
| 50% | 2.43 / 0.78 | 2.23 / 0.74 | 5.0x |

  About 20% matches real dance; beyond 30% the motion is too rough. With all audio
  features at 30%, the motion's self-similarity follows the music's (0.20 against 0.05
  for another track; real dance 0.12 against 0.03).
- **Why it only half works.** If a generator commutes with time shifts, noise that
  repeats on the beat gives motion that repeats on the beat, exactly. Ours has absolute
  frame positions and is about halfway there (shift error 0.54–0.66 on dance, 1.0 on
  walking).

### Findings from the first version

The first version was a single-skeleton, music-conditioned in-betweening model on
AIST++. Its code is in git history at `2c1afd2`. What still applies:

- **Generated motion is jittery, and unfiltered metrics measure the jitter.** It carried
  20–300x more power above 4 Hz than real motion, whose power is 99.9% below 4 Hz. An
  energy metric on raw finite differences reported that style control had failed when it
  had not. Low-passing positions at 6 Hz before any differencing fixed the metric, and an
  8 Hz output filter cut jitter from 180x the real floor to 2.5x without moving the
  endpoints. All dials here are band-limited for this reason.
- **Few sampling steps were best.** Endpoint error was lowest at 2–5 Euler steps and
  rose with more; guidance 1.0 beat every higher setting.
- **Direct dial conditioning worked.** Five kinematic dials fed straight to the
  generator were monotonic (Spearman 0.90–1.00), with less leakage between dials than
  the correlation in real motion. This is the stronger route to prompt control.
- **Music did not drive beat alignment.** Dropping the audio left the score unchanged
  (0.815 without, 0.810 with).

## Setup

**1. Environment.** Python 3.11, then `pip install -r requirements.txt`. On the class
cluster, create the environment in `$HOME` and symlink it as `.venv`: the class storage
has a shared limit on the *number* of files and an environment is 40,000 of them.

**2. Download.** `bash make_dataset/download.sh` fetches all five datasets and
Phi-4-mini-instruct. The one thing it cannot fetch is the SMPL body model, which needs a
free registration at <https://smpl.is.tue.mpg.de/>; unzip "SMPL for Python" v1.1.0 to
`data/raw/smpl_model/SMPL_python_v.1.1.0/`.

**3. Build the training store.** On a compute node: `python make_dataset/make_dataset.py`.
It runs six steps in order (`--steps` picks some): `aistpp`, `audio`, `unify`, `pack`,
`dials`, `check`. Never pass `--force` while a job is training: jobs memory-map the
packed arrays.

**4. Train**, in three stages. Each `.sbatch` file is a chain of one-hour jobs that hands
off to itself until its step target is reached.

| Stage | Command | GPU-hours |
|---|---|---|
| 1. Generator with latent actions | `sbatch src/train.sbatch sf_loo 400000 --exclude motorica` | about 31 |
| 2. Keyframe bridge, fine-tuned from it | `sbatch src/train.sbatch bridge_loo 100000 --bridge-from runs/sf_loo/last.pt` | about 8 |
| 3. Language-model prior | `sbatch src/language.sbatch bridge_loo 10000 runs/bridge_loo/last.pt --exclude motorica` | about 2 |

Stage 3 first reads the generator's latent actions for every training window, then
fine-tunes Phi-4-mini to write them. The shipped `weights/generator.pt` and
`weights/prior.pt` are the outputs of stages 2 and 3 with the optimiser state stripped.
(The shipped bridge was started from stage 1 at step 254,000, before stage 1 finished.)

**5. Generate and render.**

```bash
python src/generate.py "hip-hop dance, covering a lot of ground" --seconds 8
python src/generate.py "a tired robot warming up, then dancing hard" --plan --skeleton motorica
python src/generate.py --reference aistpp:1 --skeleton motorica      # a real clip's actions on another body
python src/generate.py --no-actions --between aistpp:1:120 --seed 3   # in-between two real poses
python src/generate.py "house dance, fast" --music aistpp:mHO0 --beat-mix 0.2
python src/render.py results/generated.npz --out docs/clip.gif
```

Prompts need a GPU (the language model is 7.7 GB); the other modes run on a CPU.
`generate.py` writes world-space joints to an `.npz` and prints, per 2-second window, the
manner words asked for next to the ones measured on the result.

A prompt is one "what" followed by manner words. The "what" is a dance genre
(`popping dance`, `house dance`, ...), an action (`jumping`, `fighting`, ...) or
locomotion with a style (`walking backwards, zombie style`). The manner words are:

| Dial | Words |
|---|---|
| Energy | very slowly, slowly, fast, very fast |
| Travel | staying in one spot, barely travelling, travelling, covering a lot of ground |
| Level | very low to the ground, low, upright, tall and upright |
| Reach | limbs tucked in, compact, open, limbs stretched wide |
| Upper vs lower | almost all footwork, legs leading, arms leading, almost all upper body |

`--plan` rewrites a free-form sentence into this form first.

## Data

45 hours of motion from five datasets, each kept on its own skeleton.

| Dataset | Hours | Joints | Music | Train | Held out |
|---|---|---|---|---|---|
| 100STYLE | 22.1 | 23 | no | 18.7 h | 10% of styles, whole |
| FineDance | 7.7 | 22 | yes | 6.9 h | official cross-genre test list |
| Motorica | 6.2 | 21 | 74 of 121 clips | **none** | all of it |
| LaFAN1 | 4.6 | 22 | no | 3.6 h | subject 5, the benchmark split |
| AIST++ | 4.5 | 24 | yes | 3.3 h | official cross-modal val and test |

A split never cuts inside a sequence, and for the music sets never inside a track.
Training draws clips with fixed weights that favour dance, not in proportion to size.
Everything is for non-commercial research; FineDance and Motorica forbid redistribution,
so nothing under `data/` may be committed.

Things that cost time to find out:

- **The official AIST++ motion archive holds 411 of 1,408 sequences.** A HuggingFace
  mirror has all of them in 150-frame windows; `make_dataset.py` stitches them and
  verifies the 411 bit for bit. Stitching loses a tail of up to 149 frames per sequence.
- **AIST++ hands and feet are frozen.** It is fit from keypoints with no toe or hand
  landmarks, so those joints sit at identity and its foot-contact labels are unreliable.
- **The AIST++ floor is not at y = 0** and moves between sequences; it is estimated per
  sequence from a low percentile of foot height.
- **FineDance's download is a RAR archive named `.zip`**, and its 6D rotations use the
  row convention (checked by planted-foot speed: 0.03 m/s against 0.47 for the other).
- **Motorica animates bone lengths by up to 3.4 mm** in some takes; rest offsets are used.
- **LaFAN1's rest pose is not a T-pose.** Rotations stay relative to each dataset's own
  rest pose and the model is given the rest offsets to resolve it.
- **Fingers are dropped.** Only two datasets have them and they double the token count.
- **`level` is not comparable across datasets.** Skeletons place the pelvis joint
  differently, so captions rank it within each dataset.

## Repository layout

| Folder | What is in it |
|---|---|
| `make_dataset/` | `download.sh` fetches the datasets and the pretrained language model; `make_dataset.py` builds the training store |
| `src/` | `model.py` (the generator), `dataset.py` (clips with their skeletons), `train.py` (both training stages), `kinematics.py` (filter, dials, captions), `language.py` (latent-action extraction, the prior, the planner), `generate.py` (prompt to motion), `render.py` (motion to GIF), and the two job chains |
| `experiments/` | `keyframes.py` (ways of enforcing keyframes), `transfer.py` (latent actions across skeletons), `music.py` (the three music approaches), `equivariance.py`, `baseline_prior.py`, `prompt_test.sh` |
| `weights/` | `generator.pt`, `prior.pt`, and the pretrained `Phi-4-mini-instruct/`. Not in git |
| `data/` | `raw/` as downloaded, `processed/` as built. Not in git |
| `docs/` | The demo animations, and the method diagram with the script that draws it (`method_diagram.py`, which draws from the poses in `method_assets.npz`) |

Training outputs go to `runs/`, job logs to `logs/`, generated clips to `results/`.

## Cluster notes (Great Lakes)

- **One GPU per account, and one-hour jobs backfill far sooner than long ones.** Training
  is a chain: each job queues its successor with `afterany` *before* it starts training,
  so the chain survives crashes, timeouts and node failures. Two guards stop runaways.
- **A chain submitted with `--account` must pass it on**, or the successor falls back to
  the account in the script. The job scripts do this.
- **The class storage has a shared limit of about a million files.** When it was 98% full,
  a checkpoint save failed and the queued successor could not create its log, which ended
  a chain. Keep environments in `$HOME` and prefer one packed array to thousands of files.
- **A 16 GB card fits batch 32 for the generator** and batch 8 with 4-step accumulation
  for the language model.
- There is no PyTorch module; use the environment.

## Remaining Limitations and Future Work

- **External test comparisons.** Three released tokenizers were evaluated on the archived AIST++ windows. LaFAN1 L2P literature results use the authors' protocols. External HumanML3D prompt results and paired AIST++ EDGE/Bailando music results are verified. A matched Qin seam comparison remains pending; SAN and R2ET cross-skeleton transfer remain future work requiring compatible rigs and additional training. [External baseline protocol and status](docs/evaluation/external_baselines.md)

- **Matched sampler comparison.** The evaluation protocol is prepared, but the matched Stage 1 Gaussian sampler comparison remains pending until a verified Stage 1 EMA checkpoint is available.

- **Speed and reach from prompts.** Prompt adherence, caption-only retrieval, oracle actions, guidance, and counterfactual dial sweeps have been evaluated. Direct kinematic dial conditioning in the generator remains a potential improvement requiring fine-tuning.

- **Music conditioning.** Sound-shaped noise has been evaluated using matched-track controls, multiple noise-mixing strengths, and paired confidence intervals. The results support beat synchronization on selected datasets, with increased motion roughness. A shift-equivariant generator remains a future architectural direction.

- **Physics constraints.** Foot skating, acceleration, and motion roughness have been evaluated. The proposed ballistic center-of-mass constraint has not been implemented.

- **Distribution metrics.** Handcrafted feature Wasserstein distances, articulation spectral distances, acceleration distributions, and seed diversity have been evaluated. Learned-feature distribution metrics such as FID/FMD remain future work.

- **Matched diffusion baseline.** A controlled comparison against a diffusion-based generator under matched training and evaluation conditions has not yet been conducted.

## Related work

Each piece has precedent; the combination is what is ours, and none of the claims below
has had a proper literature review.

| Piece | Closest prior work |
|---|---|
| Per-joint tokens with the skeleton as an input | AnyTop; UniMoGen trains on two of our five datasets |
| Latent actions learned without labels | Genie, LAPA (video and robots). We found no skeleton-independent version for motion |
| Keyframes as a training input | CondMDI |
| Exact keyframes in a flow model | ProjFlow projects at every sampling step, training-free. Ours builds it into the starting noise. The Δ-interpolator predicts a residual over interpolation, deterministically |
| A language model writing motion tokens | MotionGPT |
| Noise optimisation | DNO |
| Music to dance | FACT, EDGE, Bailando, Beat-It, FlowerDance, all trained on paired music. PhaseDance argues, as our bounce measurement suggests, that musicality is periodicity alignment and not beat coincidence |

## Original Evaluation Plan (Historical)

The following section records the original experimental plan.
For current completion status and quantitative results, see
[FINAL_EVALUATION_SUMMARY.md](FINAL_EVALUATION_SUMMARY.md).

### 1. Latent actions to motion

*Do the latent actions carry the motion, on any body, and do keyframes land cleanly?*

| Baseline | What it answers | Status |
|---|---|---|
| No actions (the same model with actions dropped) | How much the actions add | Have |
| Wrong actions (another clip's) | Whether the *right* actions matter | Have (`transfer.py`) |
| Same body (read and play on one skeleton) | The ceiling for transfer | Have (`transfer.py`) |
| Naive retargeting: copy joint rotations by name to the other skeleton | The obvious way to move motion between bodies. It keeps far more detail than 24 bits of actions, so it is the honest upper reference | To write, no training |
| Model trained with Motorica | What "never seen" costs | Have up to step 252,000 (`runs/sf_all`) |
| Hand-made codes: cluster the five dials into 64 groups and condition on the cluster | Whether *learned* actions beat designed ones | Needs a stage-1 training, about 31 GPU-hours |
| Keyframes: interpolation, input-only, overwriting, noise optimisation, bridge | Whether the bridge is worth its fine-tune | Have except interpolation (`keyframes.py`, `train.py` validation) |
| LaFAN1 benchmark, subject 5 (L2P, L2Q, NPSS at 5/15/30/45-frame gaps) | Comparison with published in-betweeners (Harvey et al., Δ-interpolator) | To write, no training |

Metrics: joint error with and without actions; share of actions recovered on re-encoding;
rank correlation of the five dials between source and output; spread across seeds for
fixed actions (diversity); acceleration relative to real and foot skate (plausibility);
for keyframes, landing error and seam and whole-clip roughness.

### 2. Prompt to motion

*Does the motion do what the prompt says?*

| Baseline | What it answers | Status |
|---|---|---|
| No prompt (prior with the text dropped) | Chance level for every word | Have the bits; hit rates to run |
| Small transformer prior | What the pretrained language model adds | Have (`baseline_prior.py`) |
| Oracle actions: read them from a real clip that has the caption | The most the prompt *could* achieve through these latent actions | To run, no training |
| Retrieval: the nearest training clip with the same caption, its actions played back | Whether a learned prior beats a lookup | To write, no training |
| Guidance on and off (`--text-guidance`, `--action-guidance`) | Whether control can be bought at sampling time | Have a first look (`prompt_test.sh`) |
| With and without the planner, on free-form sentences | What the planner contributes | Have a first look |
| Dials fed directly to the generator | The alternative to routing manner through latent actions | Needs a fine-tune |

Metrics: for each dial, sweep its four words over several genres and seeds and report the
hit rate (measured word equals asked word) and the rank correlation between the level
asked for and the percentile measured; accuracy of the "what" (genre or action) under a
classifier trained on real windows; bits per action; spread across seeds. Prompts are the
captions of held-out windows, so each has a real clip to compare against. External
text-to-motion models are trained on a different vocabulary and are out of scope.

### 3. Does the music affect the motion?

*Does the motion follow the track it was given, and not another one?*

| Condition | What it answers | Status |
|---|---|---|
| Real dance on its own track and on another | The ceiling, and how much the measure can show at all | Have |
| Ordinary noise (no music) | The floor | Have |
| Sound-shaped noise at 10/20/30%, beat phase only and all features | Dose and response | Have (`music.py noise`) |
| Wrong track shaping the noise | Whether it is *this* track that the motion follows | Have |
| Real motion delayed to fit a wrong track | Whether the measure can be gamed. It exposed the optimisation result as an artefact | Have (`music.py steer`) |
| Trained audio input; noise optimisation | The approaches that did not work | Have (`music.py adapter`, `steer`) |
| Post-hoc retiming: warp the finished motion so its beats meet the music's | The classical alternative to conditioning | To write, no training |
| A published music-to-dance model (EDGE) on AIST++ test | Where a trained model sits on the same measures | Optional; needs their code and weights |

Metrics: bounce, foot and whole-body locking to the given track against another, per
sequence; share of bounce power at the track's tempo; correlation between the music's and
the motion's self-similarity; the standard beat alignment score with beat density beside it,
for comparison with the literature only; and the cost in acceleration, bounce size and
actions kept. Use AIST++ test, FineDance street styles (classical shows no beat-locking in
the real data) and Motorica. Because every number here can be moved by small phase shifts,
the final check is to watch clips with their audio; `render.py` makes silent GIFs, so that
needs an audio mux.
