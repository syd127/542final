# RhythmFlow

[![Paper](https://img.shields.io/badge/Paper-PDF-b31b1b?logo=adobeacrobatreader&logoColor=white)](docs/RhythmFlow.pdf)

Human motion generation and in-betweening with conditional flow matching.

One generator for many bodies: trained on five motion datasets without retargeting, it takes the skeleton as an input. It is driven by discrete **latent actions** it learns itself, so motion read from one body plays on another. Keyframes are built into the starting noise, so they land exactly. A language model writes the actions from a prompt.

![Method overview. Generating: a prompt is planned into one caption per two seconds, a language model writes four latent actions per caption (or an encoder reads them from a real clip), and a flow-matching generator turns them into motion on the given skeleton, with optional keyframes and sound. Training: three stages.](docs/images/method.png)

## Demos

**In-betweening.** Only the first and last frames are given (faint ghosts). They land exactly, and each seed fills the gap differently.

![Three different in-betweens for the same two keyframes, next to the real clip](docs/images/inbetween.gif)

**Transfer.** Latent actions read from a real AIST++ clip, played on two other bodies.

![A real clip and the same latent actions on the 100STYLE and Motorica skeletons](docs/images/transfer.gif)

**Prompts.** Travel follows the prompt best; speed, height and reach are less reliable.

![A travelling hip-hop dance, one staying in place, and a low zombie walk, each from a prompt](docs/images/prompts.gif)

## Results

Five datasets, released checkpoints, no extra training. Details are in the [paper](docs/RhythmFlow.pdf), data in [docs/evaluation](docs/evaluation).

| | Works | Limits |
|---|---|---|
| **Keyframes** | Hit exactly; LaFAN1 position error 6–33% below SLERP (5- to 45-frame gaps) | Specialised in-betweening models are more accurate |
| **Long clips** | 83% less seam acceleration than rotation crossfading | |
| **Prompts** | Travel: 69.6% hit rate, 23.6% without text | Height and reach stay under 40% |
| **Transfer** | Keeps travel well | A same-size reconstruction tokenizer is better in most dataset pairs |
| **Music** | Better timing on FineDance and Motorica | Inconclusive on AIST++; 19–29% more joint acceleration |

## Setup

1. **Environment.** Python 3.11, `pip install -r requirements.txt`. On the class cluster, keep it in `$HOME` and symlink it as `.venv`: class storage has a shared file-count limit.
2. **Download.** `bash make_dataset/download.sh` gets the datasets and Phi-4-mini-instruct. The SMPL body model needs a free [registration](https://smpl.is.tue.mpg.de/); unzip "SMPL for Python" v1.1.0 to `data/raw/smpl_model/SMPL_python_v.1.1.0/`.
3. **Build the data.** `python make_dataset/make_dataset.py` on a compute node (`--steps` picks steps). Never use `--force` while a job is training.
4. **Train.** Three stages, each a chain of one-hour Slurm jobs:

| Stage | Command | GPU-hours |
|---|---|---|
| 1. Generator | `sbatch src/train.sbatch sf_loo 400000 --exclude motorica` | 31 |
| 2. Keyframe bridge | `sbatch src/train.sbatch bridge_loo 100000 --bridge-from runs/sf_loo/last.pt` | 8 |
| 3. Prior | `sbatch src/language.sbatch bridge_loo 10000 runs/bridge_loo/last.pt --exclude motorica` | 2 |

`weights/generator.pt` and `weights/prior.pt` are stages 2 and 3 without optimiser state. The shipped bridge started from stage 1 at step 254,000, before that stage finished.

## Generate

```bash
python src/generate.py "hip-hop dance, covering a lot of ground" --seconds 8
python src/generate.py "a tired robot warming up, then dancing hard" --plan --skeleton motorica
python src/generate.py --reference aistpp:1 --skeleton motorica      # a real clip's actions on another body
python src/generate.py --no-actions --between aistpp:1:120 --seed 3   # in-between two real poses
python src/render.py results/generated.npz --out results/clip.gif
```

Add `--music aistpp:mHO0 --beat-mix 0.2` to follow a beat. Prompts need a GPU; the other modes run on a CPU.

A prompt is a dance genre, action or styled walk (`popping dance`, `jumping`, `walking backwards, zombie style`), then any of the words below. `--plan` rewrites free-form text into this form.

| Dial | Words |
|---|---|
| Energy | very slowly, slowly, fast, very fast |
| Travel | staying in one spot, barely travelling, travelling, covering a lot of ground |
| Level | very low to the ground, low, upright, tall and upright |
| Reach | limbs tucked in, compact, open, limbs stretched wide |
| Upper vs lower | almost all footwork, legs leading, arms leading, almost all upper body |

## Data

45 hours, each dataset on its own skeleton. Splits never cut inside a sequence or a music track.

| Dataset | Hours | Train | Joints | Music | Held out |
|---|---|---|---|---|---|
| 100STYLE | 22.1 | 18.7 | 23 | no | 10% of styles |
| FineDance | 7.7 | 6.9 | 22 | yes | cross-genre test list |
| Motorica | 6.2 | **0** | 21 | 74 of 121 clips | all |
| LaFAN1 | 4.6 | 3.6 | 22 | no | subject 5 |
| AIST++ | 4.5 | 3.3 | 24 | yes | cross-modal val and test |

Non-commercial research only. FineDance and Motorica forbid redistribution, so never commit `data/`.

## Repository

| Path | Contents |
|---|---|
| `make_dataset/` | Download and build the training data |
| `src/` | Model, training, prior, generation, rendering |
| `experiments/evaluation/` | Main evaluation: motion, keyframes, transfer, prompts, music, statistics |
| `experiments/sensitivity/` | Noise width, prompt seams, temporal shift |
| `experiments/external/` | EDGE, Bailando, MDM, T2M-GPT and MotionGPT under our metrics |
| `experiments/jobs/`, `experiments/tests/` | Our Slurm scripts; `python -m unittest discover -s experiments/tests` |
| `docs/evaluation/` | Result tables, [tokenizer comparison](docs/evaluation/claim2_tokenizer.md), sensitivity figures; `plot_evaluation.py` draws the plots |
| `weights/`, `data/` | Checkpoints and motion data, not in git |

Run evaluation code from the repository root. Intervals are pointwise 95% bootstrap intervals (1,000 draws, seed 2026), not corrected for multiple comparisons. Full protocols, hashes and plots are at [`a1d72e9`](https://github.com/syd127/542final/tree/a1d72e99a31c10e8230b5567c052f29ce978c24c), the version the paper cites.
