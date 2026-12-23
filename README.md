# RhythmFlow

[![Paper](https://img.shields.io/badge/Paper-PDF-b31b1b?logo=adobeacrobatreader&logoColor=white)](docs/RhythmFlow.pdf)

Human motion generation and in-betweening with conditional flow matching.

One generator for many bodies. It takes a skeleton as an input, is trained on five
motion datasets without retargeting, and is driven by discrete **latent actions**
that it learns by itself, so motion can be read from one body and played on another.
Keyframes are built into the starting noise, so they land exactly. A language model
writes the latent actions from a prompt phrased in kinematic terms.

![Method overview. Generating: a prompt is planned into one caption per two seconds, a language model writes four latent actions per caption (or an encoder reads them from a real clip), and a flow-matching generator turns them into motion on the given skeleton, with optional keyframes and sound. Training: three stages.](docs/images/method.png)

## Demos

**In-betweening.** The first and last frames (grey ghosts) are given and the generator
fills the two seconds between. The keyframes land exactly, by construction, and each
seed gives a different motion.

![Three different in-betweens for the same two keyframes, next to the real clip](docs/images/inbetween.gif)

**One set of latent actions, different bodies.** The actions are read from a real AIST++
clip and played on two other skeletons. The model never trained on the Motorica one.

![A real clip and the same latent actions on the 100STYLE and Motorica skeletons](docs/images/transfer.gif)

**Prompts.** Travel follows the prompt best. Speed, height and reach are less reliable.

<p><img src="docs/images/prompt_travel.gif" width="66%" alt="Two hip-hop prompts, one travelling and one staying in place"><img src="docs/images/prompt_zombie.gif" width="33%" alt="A low zombie walk on the LaFAN1 skeleton"></p>

## Results

Five datasets, released checkpoints, no extra training. Full tables and protocols are in the
[paper](docs/RhythmFlow.pdf); the data behind them is in [docs/evaluation](docs/evaluation).

- **Keyframes** are hit exactly. On LaFAN1, position error is 6% (5-frame gap) to 33% (45-frame gap)
  below SLERP. Specialised in-betweening models are still more accurate.
- **Long clips** join with 83% less seam acceleration than rotation crossfading.
- **Prompts** control travel best (69.6% hit rate, 23.6% without text). Height and reach stay under 40%.
- **Transfer** between bodies keeps travel well and finer attributes less so. A reconstruction
  tokenizer of the same size transfers better in most dataset pairs.
- **Music** timing improves on FineDance and Motorica, is inconclusive on AIST++, and costs 19–29%
  more joint acceleration.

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
python src/render.py results/generated.npz --out results/clip.gif
```

Add `--music aistpp:mHO0 --beat-mix 0.2` to follow a track's beat.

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

## Repository layout

| Folder | Contents |
|---|---|
| `make_dataset/` | Download the datasets and build the training store |
| `src/` | Model, training, language prior, generation and rendering |
| `experiments/` | Evaluation code, see below |
| `docs/` | Paper, images and evaluation data, see below |
| `weights/`, `data/` | Checkpoints and motion data. Not in git |

**Evaluation code**, in `experiments/`. Run it from the repository root, e.g.
`python experiments/evaluation/eval_motion.py --help`.

| Folder | Contents |
|---|---|
| `evaluation/` | Main test evaluation: motion, keyframes, transfer, prompts, music, and their statistics |
| `sensitivity/` | Noise width, prompt seams and temporal shift: run, summarise, plot |
| `external/` | EDGE, Bailando, MDM, T2M-GPT and MotionGPT scored with our metrics |
| `jobs/` | Slurm scripts, with paths from our cluster |
| `tests/` | `python -m unittest discover -s experiments/tests` |

**Evaluation data**, in `docs/evaluation/`.

| Files | Contents |
|---|---|
| `motion.csv`, `transfer.csv`, `retrieval.csv`, `music.csv` | Main test results |
| `plot_data.csv` | Also covers keyframes, prior bits, guidance and sampling steps; `plot_evaluation.py` draws it |
| [`claim2_tokenizer.md`](docs/evaluation/claim2_tokenizer.md), `claim2_tokenizer.csv` | End-to-end actions vs a reconstruction tokenizer |
| `external/` | Published models scored with our metrics |
| `sensitivity/` | Noise width, prompt seams, temporal shift and code usage |
| `figures/` | The paper's three sensitivity figures |

Intervals are pointwise 95% bootstrap intervals (1,000 draws, seed 2026), not corrected for
multiple comparisons. Full protocols, checkpoint hashes, audits and every plot are kept at
[`a1d72e9`](https://github.com/syd127/542final/tree/a1d72e99a31c10e8230b5567c052f29ce978c24c),
the version the paper cites.
