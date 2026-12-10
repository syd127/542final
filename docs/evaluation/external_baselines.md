# External baseline evaluation

The evaluation checkout starts at RhythmFlow commit `21673b40157ec01f6883f23d216fe1225d2f59d6`. Original runs 67022732 and 2811 were read as immutable inputs. External model code, checkpoints, environments, and generated joints are stored under HOME. No additional model training or fine-tuning was performed.

| External comparison | Evidence and status | Protocol |
| --- | --- | --- |
| EDGE | [Author code and weights](https://github.com/Stanford-TML/EDGE) and [MIT license](https://github.com/Stanford-TML/EDGE/blob/main/LICENSE). Full inference completed in job 158153 after retained smoke job 124426. Original job 117369 failed before feature extraction because `Unidecode` was missing; the existing environment was repaired and reused. | AIST++ only, 20 test sequences, 68 windows and 10 own tracks. Own and swapped audio, seeds 0–2, 120 metric rows. Uses 5-second, 30 fps Jukebox-conditioned windows with overlap. One verified smoke trajectory was reused; 119 were generated in job 158153. |
| Qin Two-Stage Transformers, Δ-Interpolator, Harvey TGcomplete | [Published LaFAN1 values](external_lafan1.csv). The Qin context and detail checkpoint archive was downloaded and CRC-verified from the [official release](https://github.com/victorqin/motion_inbetweening/releases/tag/v1.0.0). | Literature L2P by gap. No newly measured scores or paired confidence intervals for these models. The released detail-model benchmark uses an additional future frame. The archived RhythmFlow benchmark exposes one future goal, and the short-window seam test uses a 2+2 mask. A fair local seam comparison requires a separately matched conditioning protocol. |
| MDM | [Author code and weights](https://github.com/GuyTevet/motion-diffusion-model) and [MIT license](https://github.com/GuyTevet/motion-diffusion-model/blob/main/LICENSE). The official 50-step HumanML3D checkpoint generated a CPU smoke sample. Slurm 118395 completed with 834 rows, all scoreable. | Fixed caption and rephrase suite, 50 denoising steps, guidance 2.5. |
| T2M-GPT | [Author code and weights](https://github.com/Mael-zys/T2M-GPT) and [Apache 2.0 license](https://github.com/Mael-zys/T2M-GPT/blob/main/LICENSE). CPU smoke sample checked the generation path. Slurm 118563 completed with 834 rows, of which 821 are scoreable. Corrected tokenizer evaluation complete. | HumanML3D CLIP text encoder and categorical token sampling. The generation job reads checkpoint-specific Feature Mean and Std. |
| MotionGPT | [Author code](https://github.com/OpenMotionLab/MotionGPT) and [checkpoint release](https://huggingface.co/OpenMotionLab/MotionGPT-base). The stage-three checkpoint generated a CPU smoke sample. Slurm 118565 completed with 834 rows, of which 810 are scoreable. Tokenizer evaluation complete. | HumanML3D weights, FLAN-T5 Base, and the authors' sampled generation and fixed feature normalization. |
| Bailando | [Author code and weights](https://github.com/lisiyao21/Bailando) under the [noncommercial S-Lab License](https://github.com/lisiyao21/Bailando/blob/main/LICENSE). Both audio arms generated CPU smoke trajectories. Slurm 119228 completed with 40 rows. Tokenizer evaluation complete. | AIST++ only. Music uses the released actor-critic checkpoint, fixed demo codes 423/12 for the initial pose, greedy sampling, and 60 fps motion decimated to 30 fps. The sampler is deterministic, so there are 40 output rows without repeated draws. |
| SAN and R2ET | [SAN](https://github.com/DeepMotionEditing/deep-motion-editing) and [R2ET](https://github.com/Kebii/R2ET) are retargeting references. Adaptation and training remain deferred. | These Mixamo-trained methods need compatible training data and rig conversion for the requested comparison. R2ET also needs target skinned geometry. |

## Source cohorts and statistics

- **Music.** Assignments come from run 2811, donor seed 404. Pairing uses `sequence_id,start,seed,track,donor_track,n_windows`. The primary unit is own track, with source sequence as a sensitivity analysis. Both arms are scored against both tracks. The crossover is the own-minus-swapped lock in the own-conditioned arm minus the same difference in the swapped-conditioned arm. Relative and absolute acceleration use packed reference motion. The 20 motion sequence names occur in the published AIST++ cross-modal test list and none occur in the cross-modal train list. The ten own tracks likewise occur in the test track set and none occur in the train track set. Bailando's released actor-critic configuration explicitly uses the target test music for its own training stage. This arm is a test-music-exposed reference. EDGE and Bailando both depend on a native audio frontend, whereas RhythmFlow receives beat phase and fixed source actions. EDGE converts its native Z-up joints back to Y-up. Bailando reuses the same WAVs but extracts its MFCC, delta, chroma, onset, beat and tempogram features at 7.5 Hz using the current librosa API. This is a frontend compatibility difference from the authors' Essentia and legacy librosa path. FineDance and Motorica have no matched external music inference in this evaluation.
- **Prompts.** The archived evaluation defines 139 unique caption windows. Every external model receives the same captions verbatim and a fixed HumanML3D-style rephrase, with seed labels 0, 1 and 2 in both arms. Each model has 834 requested rows. The rephrase converts only literal caption segments using the table in `ext_prompt.py`. Readers should compare on the paired `sequence_id,start,seed` keys and report the valid requested-attribute denominator. Output joints use the native HumanML3D 22-joint body. Dials use the original band-limited functions, the first two seconds and the calibration of the dataset from which the caption was taken. Body and floor differences can affect `level` in particular. A trajectory that is too short to cover the evaluation window has a labeled missing score. Numeric seed labels identify repetitions across models. They do not imply shared latent noise across different model families. The archived no-text, Phi and oracle controls and the corrected caption-only retrieval control remain available in the existing tables.
- **Tokenizers.** The same 40 AIST++ packed windows from 20 sequences are used by all models. External outputs are deterministic and use one row per window. Archived RhythmFlow retains three sampled rows per window. All rows passed the finite-metric and window-key audit. MPJPE averages windows within each sequence. The five dial correlations are window or trajectory-level Spearman correlations, with sequences resampled for each interval. All intervals are pointwise 95% percentile bootstrap intervals with 1,000 sequence draws and seed 2026. The aggregate CSV records the row counts and pairing keys. T2M-GPT and MotionGPT use the released VQ-VAE feature normalization and HumanML3D's 263-dimensional representation, 20 fps and canonical body/heading. Preprocessing uses the [published 000021 reference frame](https://github.com/Mathux/TMR/blob/master/src/guofeats/motion_representation.py#L310-L344). Extra feature samples hold the final input frame, and the feature sequence is padded to the tokenizer stride. Their nominal rate is 45 bits/s (512 entries, 5 codes/s), and their padded two-second inference input carries 11 codes or 49.5 bits/s effective. Bailando uses two 512-entry codebooks at 7.5 codes/s per bank (135 bits/s), reconstructs root velocity and uses the original initial root position as an integration anchor. RhythmFlow uses four 6-bit codes in 2 seconds (12 bits/s) and includes a skeleton condition. Root conventions, bitrate, training domain and normalization must be considered when interpreting errors. The 22-joint canonical and 24-joint packed errors are separate metric spaces.
- **LaFAN1.** The published CSV identifies the source table or author benchmark for each value. A missing gap means the cited table does not report it. No confidence intervals or seam metrics can be recovered from the published L2P values alone.

## Checkpoints

| Asset | SHA-256 |
| --- | --- |
| Qin LaFAN1 context/detail release archive | `8445c588880bcbff091a614ef391fd9845dcb700f7a96e4d17160e656956058b` |
| EDGE Jukebox-conditioned generator | `28ca4ce167bb17c36869b4d021af8762a34c6df034002f61b3bc1c1d0b1b02c7` |
| MDM 50-step HumanML3D model000750000 | `0fbdc8547c8f262b8838645586790b55f983d90db3bb7ed58e4b5d49429587ca` |
| T2M-GPT motion transformer | `297716615cedec3bbbcd7697938fdcede99b1ca72fdf689d415d1e77af4cf9b7` |
| T2M-GPT VQ-VAE | `656c69d6741377e476d77cc213a9570578fab1b064b3c77ec3f4df15a1bad62a` |
| MotionGPT stage-three checkpoint | `0d8a9e1a0c3bd15ed2d2160a22abe3edef299920eb9565a7e9decf1da4c8e79c` |
| Bailando root-velocity VQ-VAE | `35670f42a3b3092438f73f0af3ace7b52e318a8b5c00b2b05c92078176b21716` |
| Bailando actor-critic checkpoint | `903863a4e1cac01fcec30f7939c591eac8ea89f74e9837b93babe3383eecb403` |

The previously cached generic T2M-GPT normalization was archived when the job's checkpoint-specific evaluator Mean and Std were resolved from the authors' release. Those correct arrays are byte-identical to the released MotionGPT VQ-VAE evaluator statistics. The exploratory T2M-GPT result using generic stats is excluded. T2M-GPT tokenizer comparisons use only the corrected run.

## Reproduction and remaining work

The experiment entry points are `experiments/external/ext_edge_job.sh`, `ext_mdm_job.sh`, `ext_t2m_gpt_job.sh`, `ext_motiongpt_job.sh`, and `ext_bailando_job.sh`. Each job reads the existing packed data and writes into a distinct HOME result directory. Reuse the existing per-sample NPZ and feature caches when recovering a failed or timed-out job. `ext_prompt.py` contains the rephrase and scoring protocol. `ext_tokenizer_job.sh` covers the two HumanML3D tokenizers and `ext_bailando_job.sh tokenizer` covers Bailando's AIST++ tokenizer on CPU. `ext_tokenizer_summary.py` regenerates the [aggregate tokenizer table](external_tokenizers.csv) from the three external motion CSVs and run 67022732.

After a prompt job completes, run the paired audit with its existing CSVs:

```bash
base="$HOME/rhythmflow-542final/eval"
"$HOME/.venvs/rhythmflow-542final/bin/python" -B experiments/external/ext_prompt_summary.py \
  --model "$MODEL" --plan "$RUN/plan.csv" --external "$RUN/results/prompt.csv" \
  --historical "$base/67022732/prompt/prompt.csv" \
  --retrieval "$base/targeted-4826a6f.B2PJd4/retrieval/retrieval_text_only.csv" \
  --out "$RUN/paired-audit"
```

`MODEL` is `mdm`, `t2m_gpt`, or `motiongpt`. The audit reports per-dial finite denominators and a coverage table. It evaluates external minus reference on exactly paired caption keys with pointwise sequence-bootstrap CIs.

Replay the music audit and export the publication tables from verified artifacts:

```bash
base="$HOME/rhythmflow-542final/eval"
targeted="$base/targeted-4826a6f.B2PJd4"
py="$HOME/.venvs/rhythmflow-542final/bin/python"
"$py" -B experiments/external/ext_music_summary.py \
  --plan "$targeted/music_plan/beat_plan.csv" --rhythmflow "$targeted/bpm_matched_beats/beats.csv" \
  --bailando "$base/external-bailando.bFRlJFmP/results/beats.csv" --out "$REPORT/music.csv"
"$py" -B experiments/external/ext_publish_tables.py --prompt-root "$PROMPT_AUDITS" \
  --controls docs/evaluation/retrieval.csv --music "$REPORT/music.csv" --out "$REPORT"
"$py" -B experiments/external/ext_baseline_figures.py --prompt "$REPORT/external_prompt.csv" \
  --music "$REPORT/external_music.csv" --out "$REPORT/figures"
```

Set `REPORT` to a new writable directory under HOME and `PROMPT_AUDITS` to the directory containing the three model audit subdirectories. The completed EDGE metrics are in `docs/evaluation/external_edge_metrics.csv`; the full inference archives and source WAVs remain under HOME and are not distributed. The release aggregate includes all 120 EDGE rows and track- and sequence-clustered statistics.

The release audit preserves exact zero contrasts as valid observations. Its RhythmFlow crossover reproduces the prior audited run 2811 table, including all 48 paired seed rows across 16 matched sequences and eight own-track clusters. The displayed Bailando and between-model crossover intervals use the same finite-observation rule.

The [external result tables and figures](external_baseline_results.md) use completed GPU jobs 118395, 118563, 118565, 119228 and 158153. CPU replay of all three primary prompt CSVs and both Bailando CSVs matched byte-for-byte. The EDGE audit verifies all 120 unique condition/sequence/start/track/donor/seed keys, all 120 24-joint 30 fps archives, the 59 required finite Jukebox feature crops, and metric identities. Beat-lock metrics are undefined for two sequences with fewer than six interior beats (12 rows per lock field); no other numeric metrics are missing or invalid. The optional Qin seam test and matched RhythmFlow Stage 1 comparison remain pending.

R2ET's authors report 30 skeleton-aware epochs at batch size 32 and 50 shape-aware epochs at batch size 16 on one 16 GB V100. For budgeting only, assuming 10,000 windows and 0.1–0.25 seconds per batch in stage one and 0.25–0.75 seconds in stage two gives roughly 2.4–7.2 V100 GPU-hours before data conversion and validation. No measured target-domain runtime supports those assumptions. A measured training pilot and any retraining require user approval. [R2ET supplement, Section C](https://semanticdh.github.io/R2ET/static/pdfs/CVPR_2023_R2ET_supply.pdf#page=2)

## Recovery, accounting, and normalization audit

| Slurm job | Model | State | Elapsed seconds | Allocated GPUs |
| --- | --- | --- | ---: | ---: |
| 117369 | EDGE original | Failed | 37 | 1 |
| 118395 | MDM | Completed | 103 | 1 |
| 118563 | T2M-GPT | Completed | 372 | 1 |
| 118565 | MotionGPT | Completed | 538 | 1 |
| 119228 | Bailando | Completed | 35 | 1 |
| 124426 | EDGE smoke | Completed | 92 | 1 |
| 158153 | EDGE full evaluation | Completed | 409 | 1 |

Across all seven external baseline jobs, Slurm `sacct -X` reports 1,586 allocated GPU-seconds (0.4406 GPU-hours), including 37 seconds for failed job 117369. Successful jobs used 1,549 allocated seconds (0.4303 GPU-hours). These are allocated GPU times and do not measure accelerator utilization.

EDGE 117369 failed inside `jukebox.data.text_processor` with `ModuleNotFoundError: No module named 'unidecode'` while importing the 5B prior; generation had not started. `Unidecode==1.3.8` had already been installed in the existing HOME environment before job 124426, and the prior import then passed on CPU. Job 124426 exercised one 5-second own-track crop and seed 0. Full job 158153 ran with `EDGE_SMOKE=0`, reused that matching smoke archive, generated the remaining 119 trajectories, and scored all 120 rows. The original smoke directory was preserved.

The local Jukebox 5B top prior SHA-256 is `89a1dd14f5b2f9b16b3e73b53fa2138cc89fd96bb13249b4267fea471de92672`. The Jukebox VQ-VAE SHA-256 is `69745413a48e887f8a3fe91b972a6f7f434021a1ce911a99187b331eb48c059a`. Both original RhythmFlow checkpoints matched the run 2811 manifest at review. The MDM, T2M-GPT and MotionGPT normalization files were verified to have identical SHA-256 within each array: mean `0bdb5ba69a3a9e34d71990db15bc535ebc024c8d95ddb5574196f96058faa7d3` and standard deviation `6a5f7d60301c9465972fc225f8ad0ee8f957e7720431189123eb6d15873a9557`.

| Upstream repository | Source commit |
| --- | --- |
| EDGE | `17c3428669ed6733edd9d8c66f7dc62060b8e46d` |
| MDM | `ef8edce6a53c6ab19e53b4d4dcf15bc0bc60a778` |
| T2M-GPT | `b1446f1239f0fce579f922b5b10dd1b1103669cc` |
| MotionGPT | `001aaca8d0ee218fc17f8265d11ac124044fe42f` |
| Bailando | `cc90b98bff81c9709570db413c9610c2562e27ca` |
| Qin LaFAN1 | `fa9b6dc5f0791fd28bfccb6783e6bfd26d578515` |


## EDGE completed-run reproduction

The full inference has already completed; these commands perform CPU-only auditing, statistical aggregation and plotting. Set `REPORT` to a fresh directory under HOME. The checkpoint, fixed plan, packed test data and audio remain at their existing HOME paths. No inference command is included here.

```bash
base="$HOME/rhythmflow-542final/eval"
targeted="$base/targeted-4826a6f.B2PJd4"
edge="$base/external-edge-full-124426"
py="$HOME/.venvs/rhythmflow-542final/bin/python"
REPORT="$base/edge-release-replay"

"$py" -B experiments/external/ext_edge_audit.py \
  --plan "$targeted/music_plan/beat_plan.csv" --motion "$edge/motion" \
  --beats "$edge/results/beats.csv" --features "$HOME/baselines/edge/features" \
  --audio "$HOME/baselines/edge/audio/data/raw/aist_music/wav/wav" \
  --checkpoint "$HOME/baselines/edge/checkpoint.pt" --adapter experiments/external/ext_edge.py \
  --job-id 158153 --elapsed-seconds 409 \
  --source-commit 09cd0ba17cabf2ecf8ddd5d73ab8f351f674b500 \
  --upstream-commit 17c3428669ed6733edd9d8c66f7dc62060b8e46d \
  --out "$REPORT/edge-audit"

"$py" -B experiments/external/ext_music_summary.py \
  --plan "$targeted/music_plan/beat_plan.csv" \
  --rhythmflow "$targeted/bpm_matched_beats/beats.csv" \
  --bailando "$base/external-bailando.bFRlJFmP/results/beats.csv" \
  --edge "$edge/results/beats.csv" --edge-job-id 158153 \
  --out "$REPORT/external_music.csv"

"$py" -B experiments/external/ext_baseline_figures.py \
  --prompt docs/evaluation/external_prompt.csv \
  --music "$REPORT/external_music.csv" --out "$REPORT/figures"
```

The statistics table pairs by `dataset,sequence_id,start,track,donor_track,n_windows,seed`. Primary intervals resample own-track clusters for AIST++; sequence-cluster intervals are retained as a sensitivity analysis. Bailando's deterministic rows are repeated only to align the comparison keys and are never counted as additional independent draws.
