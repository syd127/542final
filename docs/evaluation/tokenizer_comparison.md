# Latent actions vs a reconstruction tokenizer

**Question.** The latent actions are learned end to end through the generator's training
loss (flow matching plus the position, velocity and skating terms), with no reconstruction
decoder of their own. This is the architectural distinction named in the contribution
studies in the README. Is it better than the usual two-stage recipe, in which a tokenizer learns codes
by reconstructing motion and the generator is trained on them afterwards?

**Setup.** Two generators trained from scratch with the same recipe, data, seed handling
and step count (25,000 steps, Motorica held out). They differ only in the action encoder:

- **End to end, no decoder:** the current method. The encoder trains end to end with the generator.
- **Reconstruction tokenizer:** the same `ActionEncoder` (same size, joint pooling, FSQ 4×4×4,
  so 64 codes, 4 per 2 s, 12 bits/s), first trained as an autoencoder with a
  skeleton-conditioned decoder ([src/tokenizer.py](../../src/tokenizer.py), 17,627 steps, held-out
  reconstruction 16–19 cm on the dance sets and 34 cm on LaFAN1), then frozen while the generator
  trains on its codes (`src/train.py --frozen-encoder`).

Both are scored with [experiments/eval_motion.py](../../experiments/eval_motion.py) on the test
split (`--parts motion wrong_motion transfer`, identical windows, donors and transfer targets),
and compared by [experiments/claim2_compare.py](../../experiments/claim2_compare.py). Brackets are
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
  from gradient training, but it was not fully held out of preprocessing (see the Motorica scope note in the [final evaluation summary](../../FINAL_EVALUATION_SUMMARY.md)).
  A full-length generator on tokenizer codes (about 31 GPU-hours) is the natural next step.

[Full tables, including no-action and wrong-action joint error](claim2_tokenizer.md) ·
[CSV](claim2_tokenizer.csv)
