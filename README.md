# RhythmFlow

Human motion generation and in-betweening with conditional flow matching.

One generator for many bodies. It takes a skeleton as an input, is trained on five
motion datasets without retargeting, and is driven by discrete **latent actions**
that it learns by itself, so motion can be read from one body and played on another.
Keyframes are built into the starting noise, so they land exactly. A language model
writes the latent actions from a prompt phrased in kinematic terms.

![Method overview. Generating: a prompt is planned into one caption per two seconds, a language model writes four latent actions per caption (or an encoder reads them from a real clip), and a flow-matching generator turns them into motion on the given skeleton, with optional keyframes and sound. Training: three stages.](docs/method.png)

This file records what was built, what the numbers say, and what did **not** work.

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
## Archived Test Evaluation with CPU Corrections

The baseline evaluations and inference-time ablation studies were conducted using the shipped pretrained checkpoints, without additional model training. The evaluation covers 139 test sequences across five datasets.

The tables in this section describe archived inference run 67022732. The [final evaluation summary](FINAL_EVALUATION_SUMMARY.md) reports the corrected results from targeted run 2811 separately. The [provenance audit](EVALUATION_PROVENANCE.md) records which calibration steps can be reproduced.

### Latent Action Reconstruction

Mean joint error (cm), lower is better.

| Dataset | Correct actions | Wrong actions | No actions |
|---|---:|---:|---:|
| AIST++ | **19.80** | 38.97 | 34.02 |
| FineDance | **18.15** | 34.73 | 28.49 |
| Motorica | **20.30** | 37.47 | 32.58 |
| LaFAN1 | **27.16** | 124.17 | 97.98 |
| 100STYLE | **15.62** | 84.61 | 70.97 |

Reference latent actions consistently improve motion reconstruction across all five datasets. Cross-skeleton experiments also demonstrate the transfer of kinematic attributes, particularly travel and body height.

### Keyframe In-betweening

LaFAN1 Subject 5 benchmark, L2P (lower is better).

| Gap (frames) | Zero velocity | SLERP | RhythmFlow |
|---|---:|---:|---:|
| 5 | 1.523 | 0.373 | **0.350** |
| 15 | 3.694 | 1.249 | **0.814** |
| 30 | 6.600 | 2.316 | **1.522** |
| 45 | 9.329 | 3.447 | **2.297** |

The keyframe bridge achieves zero landing error and improves reconstruction compared with SLERP, particularly for longer gaps. The evaluation report documents the benchmark protocol and context differences.

### Prompt Conditioning

Attribute hit rate (%), higher is better.

| Attribute | No text | Phi + text | Oracle actions |
|---|---:|---:|---:|
| Energy | 31.7 | 49.7 | 45.3 |
| Travel | 23.6 | 69.6 | 72.2 |
| Level | 13.8 | 33.7 | 35.7 |
| Reach | 36.6 | 37.5 | 40.8 |
| Upper/lower | 30.6 | 40.8 | 39.6 |

Text conditioning substantially improves travel, energy, and level control. The oracle-action comparison suggests that limitations in the latent representation and generator may contribute to the remaining control errors.

### Music Conditioning

Beat-shaped noise produces track-specific changes in bounce synchronization without additional training.

| Dataset | Mixing coefficient | Bounce specificity | Acceleration vs. real |
|---|---:|---:|---:|
| AIST++ | 0.3 | 0.30 | 2.85x |
| FineDance (street) | 0.2 | 0.41 | 1.08x |
| Motorica | 0.2 | 0.61 | 1.25x |

Stronger beat conditioning generally improves bounce synchronization while increasing motion roughness. These results do not establish full-body synchronization or improved naturalness.

### Evaluation Scripts

- [Motion generation and keyframes](experiments/eval_motion.py)
- [Prompt conditioning](experiments/eval_prompt.py)
- [Music conditioning](experiments/eval_beats.py)
- [Statistical analysis](experiments/eval_summary.py)
- [Great Lakes evaluation job](experiments/eval_job.sh)

## Final Targeted Test Evaluation

The [release tables and figures](docs/evaluation/README.md) summarize the corrected test evaluation from job 2811. The archived tables above retain their original protocols.

- **Verified and recomputed.** Replayed packed normalization and prior audio statistics, audited donor reuse, recomputed paired music effects and handcrafted distribution metrics, and rendered six frame-exact 30 fps previews.
- **Implemented and CPU-verified.** Caption-only retrieval, seeded cross-sequence action donors and target exclusions, tempo-matched audio planning, and checkpoint–sampler compatibility checks.
- **Verified GPU inference.** Job 2811 completed 417 caption-only retrieval windows, 2,502 wrong-action windows, 2,702 transfer rows, 1,250 music rows, and 1,668 correct/none spectral fidelity rows with 1,112 associated diversity rows. The new paired tables include sequence-clustered intervals and an AIST++ own-track analysis. The archived retrieval baseline retains the name `retrieval_gt_dial` because it accessed continuous ground-truth dials.
- **Targeted findings.** Correct actions reduced joint error versus every wrong-donor and no-action control at the dataset level. Wrong-versus-correct spectral intervals included zero on AIST++ and Motorica. Caption-only retrieval scored 45.0% on reach versus 37.5% for archived Phi text, with a paired difference of 7.4 percentage points [2.3, 12.6]. The other four dial intervals included zero. At mix 0.2, matched-track crossover effects favored own-track conditioning on FineDance and Motorica. The AIST++ result was sensitive to cluster choice. Absolute acceleration increased versus ordinary noise in all three music datasets.
- **Blocked or future work.** Matched Stage 1 Gaussian samplers require a verified Stage 1 EMA checkpoint. Learned-feature FID/FMD requires an appropriate pretrained evaluation encoder and matching trajectories. Perceptual musicality has no blind evaluation.
- **Motorica scope.** Both checkpoint argument sets exclude Motorica. Exact CPU replay establishes Motorica participation in packed normalization, and replay supports its participation in packed dial quantiles. The original bridge-curve fit scope is unresolved. Use the recorded training exclusion rather than claiming full preprocessing isolation.

### Pure Gaussian Noise Ablation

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

### Selected evaluation figures

[Figure index, vector PDFs, and reproducibility](docs/evaluation/figures/README.md)

| Motion reconstruction | Prompt conditioning | Music synchronization and roughness |
| --- | --- | --- |
| [![Corrected MPJPE across datasets](docs/evaluation/figures/01_motion_mpjpe.png)](docs/evaluation/figures/01_motion_mpjpe.pdf) | [![Matched prompt hit rates and caption retrieval effects](docs/evaluation/figures/06_prompt_hit_rates.png)](docs/evaluation/figures/06_prompt_hit_rates.pdf) | [![Matched beat specificity and acceleration trade-off](docs/evaluation/figures/13_music_tradeoff.png)](docs/evaluation/figures/13_music_tradeoff.pdf) |

## Latent Actions vs a Reconstruction Tokenizer

**Question.** The latent actions are learned end to end through the generator's training
loss (flow matching plus the position, velocity and skating terms), with no reconstruction
decoder of their own. This is the architectural distinction named in the contribution
studies below. Is it better than the usual two-stage recipe, in which a tokenizer learns codes
by reconstructing motion and the generator is trained on them afterwards?

**Setup.** Two generators trained from scratch with the same recipe, data, seed handling
and step count (25,000 steps, Motorica held out). They differ only in the action encoder:

- **End to end, no decoder:** the current method. The encoder trains end to end with the generator.
- **Reconstruction tokenizer:** the same `ActionEncoder` (same size, joint pooling, FSQ 4×4×4,
  so 64 codes, 4 per 2 s, 12 bits/s), first trained as an autoencoder with a
  skeleton-conditioned decoder ([src/tokenizer.py](src/tokenizer.py), 17,627 steps, held-out
  reconstruction 16–19 cm on the dance sets and 34 cm on LaFAN1), then frozen while the generator
  trains on its codes (`src/train.py --frozen-encoder`).

Both are scored with [experiments/eval_motion.py](experiments/eval_motion.py) on the test
split (`--parts motion wrong_motion transfer`, identical windows, donors and transfer targets),
and compared by [experiments/claim2_compare.py](experiments/claim2_compare.py). Brackets are
95% bootstrap intervals over source sequences; differences are paired.

**Cross-body transfer.** Spearman correlation between the source clip's five dials and the
output's, averaged over the dials. Higher is better.

| Actions from → body | End to end | Tokenizer | Tokenizer − end to end |
|---|---:|---:|---:|
| AIST++ → FineDance | 0.22 | 0.55 | +0.33 [0.17, 0.46] |
| AIST++ → Motorica | 0.17 | 0.53 | +0.36 [0.23, 0.45] |
| FineDance → AIST++ | 0.27 | 0.47 | +0.21 [0.07, 0.34] |
| FineDance → Motorica | 0.25 | 0.44 | +0.19 [0.06, 0.32] |
| Motorica → AIST++ | 0.22 | 0.35 | +0.12 [0.02, 0.22] |
| Motorica → FineDance | 0.34 | 0.44 | +0.10 [0.02, 0.19] |
| Motorica → Motorica | 0.20 | 0.33 | +0.13 [−0.02, 0.27] |
| 100STYLE → LaFAN1 | 0.46 | 0.27 | −0.18 [−0.25, −0.11] |

Wrong actions (another clip's) score −0.07 to 0.10 for both, so both sets of codes are
specific to their clip.

**Joint error with correct actions** (cm, lower is better): the tokenizer is lower on every
dataset, by 1.0–3.2 cm (AIST++ 23.5 → 21.6, FineDance 21.1 → 19.7, Motorica 22.9 → 21.8,
LaFAN1 37.4 → 34.1, 100STYLE 20.0 → 18.8). Intervals exclude zero except on LaFAN1.

**What the codes carry** (per-dial correlation with correct actions, end to end / tokenizer):

| Dial | Dance pairs (AIST++, FineDance, Motorica) | 100STYLE → LaFAN1 |
|---|---|---|
| Travel | 0.59–0.79 / 0.55–0.76 | 0.93 / 0.90 |
| Level (height) | 0.06–0.50 / 0.37–0.63 | 0.54 / −0.30 |
| Reach | −0.22–0.21 / 0.20–0.82 | 0.05 / −0.06 |
| Energy | −0.13–0.22 / 0.09–0.56 | 0.53 / 0.45 |

**Findings.**

- **Having no reconstruction decoder is not an advantage.** At a matched budget, a standard
  reconstruction tokenizer gives codes that transfer better between bodies (6 of 8 cells, by
  0.10–0.36) and reconstruct better on every dataset. The one exception is 100STYLE → LaFAN1, where
  the tokenizer's actions get the height wrong on the LaFAN1 body.
- **End-to-end codes mostly carry travel and height.** The tokenizer's codes carry travel equally
  well (slightly lower, by 0.03–0.07) and also carry reach and energy, which the end-to-end codes
  barely encode.
- **What holds for both:** discrete actions at a nominal 12 bits/s, pooled over joints, whose
  selected kinematic descriptors transfer between skeletons, including to and from the Motorica
  body excluded from training. They are specific to their clip. As noted in the contribution
  studies, this does not prove skeleton independence.
- **Scope.** One seed and 25,000 of the usual 400,000 steps, so these are early-training models. The
  tokenizer's encoder also received 17,627 extra steps of its own training. Motorica was excluded
  from gradient training, but it was not fully held out of preprocessing (see Motorica scope above).
  A full-length generator on tokenizer codes (about 31 GPU-hours) is the natural next step.

[Full tables, including no-action and wrong-action joint error](docs/evaluation/claim2_tokenizer.md) ·
[CSV](docs/evaluation/claim2_tokenizer.csv)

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
| `experiments/` | `keyframes.py` (ways of enforcing keyframes), `transfer.py` (latent actions across skeletons), `music.py` (the three music approaches), `equivariance.py`, `baseline_prior.py`, `prompt_test.sh`, `claim2_compare.py` and `claim2_eval.sbatch` (end-to-end vs tokenizer actions), `listening_study.py` (blind own-vs-swapped-track study kit) |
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
