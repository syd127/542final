# RhythmFlow

[![Paper](https://img.shields.io/badge/Paper-PDF-b31b1b?logo=adobeacrobatreader&logoColor=white)](docs/RhythmFlow.pdf)

Human motion generation and in-betweening with conditional flow matching.

One generator for many bodies. It takes a skeleton as an input, is trained on five
motion datasets without retargeting, and is driven by discrete **latent actions**
that it learns by itself, so motion can be read from one body and played on another.
Keyframes are built into the starting noise, so they land exactly. A language model
writes the latent actions from a prompt phrased in kinematic terms.

![Method overview. Generating: a prompt is planned into one caption per two seconds, a language model writes four latent actions per caption (or an encoder reads them from a real clip), and a flow-matching generator turns them into motion on the given skeleton, with optional keyframes and sound. Training: three stages.](docs/method.png)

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
| Latent actions | An encoder reads a clean clip, pools over joints, and emits one of 64 codes per half second (finite scalar quantisation). It trains end to end with the generator using flow matching plus position, velocity and skating losses. Shared joint pooling supports use across bodies; it does not establish skeleton independence |
| Keyframe bridge | Sampling starts from the interpolation between the known poses plus noise that is zero on a keyframe and grows with distance from it. A keyframe never moves during sampling. Sampling uses the released checkpoint's stored pose-drift width curve; its original fit provenance remains unverified |
| Captions | No dataset has text, so each 2-second window gets a sentence from what is known: its label (dance genre, walking style, action) and five measured kinematic "dials" as graded words, e.g. `popping dance, fast, low to the ground, limbs stretched wide` |
| Prior | Phi-4-mini, frozen, with low-rank adapters and a small action head, fine-tuned to write a window's four latent actions from its caption |
| Planner | A frozen copy of the same language model rewrites a free-form instruction into one caption per window, using only phrases the prior was trained on |

Longer clips are chained: the last 4 frames of one window are the exact first frames of
the next, so windows join without blending.

## Results

Everything below uses the shipped checkpoints, with no extra training. There are two
evaluation runs, and both are kept:

- **Archived run 67022732**, with CPU corrections: 139 test sequences across the five
  datasets. Its tables follow, under their original protocols.
- **Targeted run 2811**: corrected and extended measurements. See the
  [final evaluation summary](FINAL_EVALUATION_SUMMARY.md) and the
  [release tables and figures](docs/evaluation/README.md).

The [provenance audit](EVALUATION_PROVENANCE.md) records which calibration steps can be
reproduced. Results from earlier checkpoints, and the original evaluation plan, are in
[docs/history.md](docs/history.md).

### Latent action reconstruction

Mean joint error (cm), lower is better.

| Dataset | Correct actions | Wrong actions | No actions |
|---|---:|---:|---:|
| AIST++ | **19.80** | 38.97 | 34.02 |
| FineDance | **18.15** | 34.73 | 28.49 |
| Motorica | **20.30** | 37.47 | 32.58 |
| LaFAN1 | **27.16** | 124.17 | 97.98 |
| 100STYLE | **15.62** | 84.61 | 70.97 |

Reference latent actions consistently improve motion reconstruction across all five datasets. Cross-skeleton experiments also demonstrate the transfer of kinematic attributes, particularly travel and body height.

### Keyframe in-betweening

LaFAN1 Subject 5 benchmark, L2P (lower is better).

| Gap (frames) | Zero velocity | SLERP | RhythmFlow |
|---|---:|---:|---:|
| 5 | 1.523 | 0.373 | **0.350** |
| 15 | 3.694 | 1.249 | **0.814** |
| 30 | 6.600 | 2.316 | **1.522** |
| 45 | 9.329 | 3.447 | **2.297** |

The keyframe bridge achieves zero landing error and improves reconstruction compared with SLERP, particularly for longer gaps. The evaluation report documents the benchmark protocol and context differences.

### Prompt conditioning

Attribute hit rate (%), higher is better.

| Attribute | No text | Phi + text | Oracle actions |
|---|---:|---:|---:|
| Energy | 31.7 | 49.7 | 45.3 |
| Travel | 23.6 | 69.6 | 72.2 |
| Level | 13.8 | 33.7 | 35.7 |
| Reach | 36.6 | 37.5 | 40.8 |
| Upper/lower | 30.6 | 40.8 | 39.6 |

Text conditioning substantially improves travel, energy, and level control. The oracle-action comparison suggests that limitations in the latent representation and generator may contribute to the remaining control errors.

### Music conditioning

Beat-shaped noise produces track-specific changes in bounce synchronization without additional training.

| Dataset | Mixing coefficient | Bounce specificity | Acceleration vs. real |
|---|---:|---:|---:|
| AIST++ | 0.3 | 0.30 | 2.85x |
| FineDance (street) | 0.2 | 0.41 | 1.08x |
| Motorica | 0.2 | 0.61 | 1.25x |

Stronger beat conditioning generally improves bounce synchronization while increasing motion roughness. These results do not establish full-body synchronization or improved naturalness.

### Targeted run 2811

- **Verified and recomputed.** Replayed packed normalization and prior audio statistics, audited donor reuse, recomputed paired music effects and handcrafted distribution metrics, and rendered six frame-exact 30 fps previews.
- **Implemented and CPU-verified.** Caption-only retrieval, seeded cross-sequence action donors and target exclusions, tempo-matched audio planning, and checkpoint–sampler compatibility checks.
- **Verified GPU inference.** Job 2811 completed 417 caption-only retrieval windows, 2,502 wrong-action windows, 2,702 transfer rows, 1,250 music rows, and 1,668 correct/none spectral fidelity rows with 1,112 associated diversity rows. The new paired tables include sequence-clustered intervals and an AIST++ own-track analysis. The archived retrieval baseline retains the name `retrieval_gt_dial` because it accessed continuous ground-truth dials.
- **Targeted findings.** Correct actions reduced joint error versus every wrong-donor and no-action control at the dataset level. Wrong-versus-correct spectral intervals included zero on AIST++ and Motorica. Caption-only retrieval scored 45.0% on reach versus 37.5% for archived Phi text, with a paired difference of 7.4 percentage points [2.3, 12.6]. The other four dial intervals included zero. At mix 0.2, matched-track crossover effects favored own-track conditioning on FineDance and Motorica. The AIST++ result was sensitive to cluster choice. Absolute acceleration increased versus ordinary noise in all three music datasets.
- **Blocked or future work.** Matched Stage 1 Gaussian samplers require a verified Stage 1 EMA checkpoint. Learned-feature FID/FMD requires an appropriate pretrained evaluation encoder and matching trajectories. Perceptual musicality has no blind evaluation.
- **Motorica scope.** Both checkpoint argument sets exclude Motorica. Exact CPU replay establishes Motorica participation in packed normalization, and replay supports its participation in packed dial quantiles. The original bridge-curve fit scope is unresolved. Use the recorded training exclusion rather than claiming full preprocessing isolation.

### Pure Gaussian noise ablation

To evaluate the effect of beat-shaped noise, we compare pure Gaussian noise (`ordinary`), own-track beat noise, and swapped-track beat noise using the same pretrained generator, test windows, skeletons, latent actions, random noise draws, and five Euler sampling steps, without additional training.

The evaluation covers 50 sequences and 218 windows. Results below use the tempo-matched subset with a beat mixing coefficient of 0.2. Brackets indicate paired 95% cluster-bootstrap confidence intervals.

| Dataset | Bounce specificity gain vs. Gaussian | Gain vs. swapped beat | Gaussian acceleration (cm/frame²) | Acceleration increase |
|---|---:|---:|---:|---:|
| AIST++ | 0.087 [−0.028, 0.238] | 0.165 [−0.038, 0.387] | 0.728 | +18.7% |
| FineDance | 0.285 [0.142, 0.455] | 0.581 [0.366, 0.806] | 0.443 | +28.4% |
| Motorica | 0.356 [0.133, 0.571] | 0.608 [0.276, 0.948] | 0.488 | +29.1% |

**Findings.** Beat-shaped noise improves bounce specificity on FineDance and Motorica, while the AIST++ confidence interval includes zero. However, it increases mean joint acceleration by approximately 19–29%, revealing a trade-off between music synchronization and motion smoothness.

The results closely reproduce the poster findings, although the reconstructed test plan could not be directly verified against the original frozen plan.

[Evaluation script](experiments/eval_beats.py) · [Poster results](docs/evaluation/README.md)

### Latent actions vs a reconstruction tokenizer

Two generators trained with the same recipe for 25,000 steps differ only in the action
encoder: end to end with no decoder (the current method), or a reconstruction tokenizer
trained first and then frozen. At this matched budget the tokenizer's codes transfer
better between bodies in 6 of 8 pairs and reconstruct better on every dataset; the
end-to-end codes mostly carry travel and height. These are early-training models from a
single seed. Setup, tables and caveats: [tokenizer comparison](docs/evaluation/tokenizer_comparison.md).

### Contribution sensitivity studies (December 2026)

These new results are inference-only studies on the released bridge checkpoint,
with seeds 0/1/2 and pointwise 95% clustered bootstrap intervals (1,000 draws,
seed 2026). They do not replace historical benchmarks or establish matched-training
architectural superiority. The LaTeX scientific claims remain unchanged pending
independent review. Full results: [contribution evidence](https://github.com/syd127/542final/blob/042eeaaa427cc3fba601130651cf6cd36d78a5c8/CONTRIBUTION_EVIDENCE.md) (removed from the tree in `2844f6b`; linked at its last commit),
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

### Selected figures

[Figure index, vector PDFs, and reproducibility](docs/evaluation/figures/README.md)

| Motion reconstruction | Prompt conditioning | Music synchronization and roughness |
| --- | --- | --- |
| [![Corrected MPJPE across datasets](docs/evaluation/figures/01_motion_mpjpe.png)](docs/evaluation/figures/01_motion_mpjpe.pdf) | [![Matched prompt hit rates and caption retrieval effects](docs/evaluation/figures/06_prompt_hit_rates.png)](docs/evaluation/figures/06_prompt_hit_rates.pdf) | [![Matched beat specificity and acceleration trade-off](docs/evaluation/figures/13_music_tradeoff.png)](docs/evaluation/figures/13_music_tradeoff.pdf) |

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
python src/render.py results/generated.npz --out docs/clip.gif
```

For a paired noise ablation, use the same seed and generation options for both runs.
Gaussian noise is the default. Beat mode requires `--music` and uses `--beat-mix`
to set the strength of the original mix.

```bash
python src/generate.py "house dance, fast" --seed 3 --music aistpp:mHO0 --beat-mix 0.2 --noise gaussian --out results/gaussian.npz
python src/generate.py "house dance, fast" --seed 3 --music aistpp:mHO0 --beat-mix 0.2 --noise beat --out results/beat.npz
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
| `src/` | `model.py` (the generator), `dataset.py` (clips with their skeletons), `train.py` (both training stages), `kinematics.py` (filter, dials, captions), `language.py` (latent-action extraction, the prior, the planner), `generate.py` (prompt to motion), `render.py` (motion to GIF), `tokenizer.py` (the reconstruction-tokenizer baseline), and the job chains |
| `experiments/` | Studies and evaluation scripts; see [experiments/README.md](experiments/README.md). External baselines (EDGE, Bailando, MDM, T2M-GPT, MotionGPT, tokenizers) are in `experiments/external/` |
| `paper/` | LaTeX source for the report; see [docs/paper-workflow.md](docs/paper-workflow.md) |
| `docs/` | Demo animations, the method diagram and the script that draws it, [evaluation tables and figures](docs/evaluation/README.md), and [historical results](docs/history.md) |
| `weights/` | `generator.pt`, `prior.pt`, and the pretrained `Phi-4-mini-instruct/`. Not in git |
| `data/` | `raw/` as downloaded, `processed/` as built. Not in git |

Training outputs go to `runs/`, job logs to `logs/`, generated clips to `results/`.

Evaluation records at the top level. These files are listed with their SHA-256 in
[the release manifest](docs/evaluation/contributions/RELEASE_MANIFEST.csv), so they stay where they are:

| File | What it is |
|---|---|
| [FINAL_EVALUATION_SUMMARY.md](FINAL_EVALUATION_SUMMARY.md) | Status and corrected results of the final evaluation |
| [EVALUATION_PROVENANCE.md](EVALUATION_PROVENANCE.md) | Hashes, replay evidence and unverified links for each evaluation |
| [CONTRIBUTION_IMPLEMENTATION_AUDIT.md](CONTRIBUTION_IMPLEMENTATION_AUDIT.md) | Implementation audit of the December contribution studies |
| [CONTRIBUTION_PROGRESS.md](CONTRIBUTION_PROGRESS.md) | Progress and resumption record for those studies |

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

## Remaining limitations and future work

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
