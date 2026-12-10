# RhythmFlow: historical results and the original plan

These results come from earlier checkpoints and protocols, before archived evaluation run 67022732 and targeted run 2811. They are kept because they explain design decisions; the [README](../README.md) and the [final evaluation summary](../FINAL_EVALUATION_SUMMARY.md) hold the current numbers.

## The generator, and the unseen skeleton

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

## Latent actions transfer between bodies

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

## Keyframes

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

## Prompts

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

## Music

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

## Findings from the first version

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

## Original evaluation plan

The following section records the original experimental plan.
For current completion status and quantitative results, see
[FINAL_EVALUATION_SUMMARY.md](../FINAL_EVALUATION_SUMMARY.md).

### 1. Latent actions to motion

*Do the latent actions carry the motion, on any body, and do keyframes land cleanly?*

| Baseline | What it answers | Status |
|---|---|---|
| No actions (the same model with actions dropped) | How much the actions add | Have |
| Wrong actions (another clip's) | Whether the *right* actions matter | Have (`experiments/transfer.py`) |
| Same body (read and play on one skeleton) | The ceiling for transfer | Have (`experiments/transfer.py`) |
| Naive retargeting: copy joint rotations by name to the other skeleton | The obvious way to move motion between bodies. It keeps far more detail than 24 bits of actions, so it is the honest upper reference | To write, no training |
| Model trained with Motorica | What "never seen" costs | Have up to step 252,000 (`runs/sf_all`) |
| Hand-made codes: cluster the five dials into 64 groups and condition on the cluster | Whether *learned* actions beat designed ones | Needs a stage-1 training, about 31 GPU-hours |
| Keyframes: interpolation, input-only, overwriting, noise optimisation, bridge | Whether the bridge is worth its fine-tune | Have except interpolation (`experiments/keyframes.py`, `train.py` validation) |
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
| Small transformer prior | What the pretrained language model adds | Have (`experiments/baseline_prior.py`) |
| Oracle actions: read them from a real clip that has the caption | The most the prompt *could* achieve through these latent actions | To run, no training |
| Retrieval: the nearest training clip with the same caption, its actions played back | Whether a learned prior beats a lookup | To write, no training |
| Guidance on and off (`--text-guidance`, `--action-guidance`) | Whether control can be bought at sampling time | Have a first look (`experiments/prompt_test.sh`) |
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
| Sound-shaped noise at 10/20/30%, beat phase only and all features | Dose and response | Have (`experiments/music.py noise`) |
| Wrong track shaping the noise | Whether it is *this* track that the motion follows | Have |
| Real motion delayed to fit a wrong track | Whether the measure can be gamed. It exposed the optimisation result as an artefact | Have (`experiments/music.py steer`) |
| Trained audio input; noise optimisation | The approaches that did not work | Have (`experiments/music.py adapter`, `steer`) |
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
