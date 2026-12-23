# Evaluation provenance audit

The archived CPU-only audit covers evaluation run **67022732**. The machine-readable evidence is `provenance.json` under `$HOME/rhythmflow-542final/eval/evaluation-67022732-cpu-corrections-v1`. It contains full SHA-256 digests for the packed index, skeletons, motion arrays, contacts, both bridge curves, dial cache, all three packed code files, both checkpoints, the four available logs, and each audio feature file used in the two replayed audio fits. Ordered accepted audio frames and replayed output values also have independent digests. Array hashes are over contiguous array bytes. The packed normalization value hash is over the sorted JSON object. The targeted GPU inference and its separate audit appear below.

## Targeted inference provenance

- Great Lakes job **2811** ran from a clean checkout of `4826a6f59fcce7bdde69716bf2dd0dc4a487a6d0` and completed on November 30, 2026, at 20:32:37 America/Detroit. The exact command script and four stage logs are retained under `$HOME/rhythmflow-542final/eval/targeted-4826a6f.B2PJd4`. The one 16 GB V100 allocation lasted 316 seconds.
- The generator is step 254000 with bridge step 100000 and SHA-256 `ae8034cc69bb68a8d421f268b9b573c8fcb7b45a24f8b4fab8327afa3be95445`. Caption retrieval used the verified prior metadata at step 10000, with SHA-256 `63e2b25707bc9e580748b0b0d139270838c0483981009a8af26a2781912d28bf`, and the tagged `bridge_loo` cache. The retrieval code reads prior metadata and train donor codes. It performs no Phi forward pass.
- Before inference, both weights passed SHA-256 verification and the regenerated assignment manifest matched the CPU-reviewed manifest byte-for-byte. At analysis, the frozen plan hashes, archived caption source hash, inference checkpoint metadata, and every evaluated configuration matched. `preservation.json` records agreement with the archived 44-file inventory and verifies the packed index, skeletons, bridge curve, dial cache and code cache against the CPU provenance.
- `analysis-verified/audit.json` records 9,651 metric rows and 3,404 audited estimates across the four result tables. The statistical audit checks paired keys, assignments, effective counts, missing metrics, output hashes and bootstrap calculations. Raw metadata and analysis tables retain the explicit source run. Prompt controls come from 67022732 on the exact archived caption windows. Motion, transfer and music controls use the respective new evaluation protocol.
- The supplied `weights.tar` contains the bridge generator, the prior and base Phi files. A separately identified Stage 1 EMA remains unavailable, so the matched Stage 1 sampler comparison is pending. Targeted inference leaves the historical training scope, bridge fit and code-cache ancestry questions open.

The [evaluation supplement](README.md) gives the published table and figure provenance. The release CSVs contain aggregate estimates, intervals and counts. Dataset assets and sample-level artifacts are retained locally.

## Source history and trust boundaries

- The checked-out commit is `d7166985db1eeffa9417817bd181715f71ac326c`. Its `make_dataset/make_dataset.py` and the checked-out prior fit and selector code were the **replay implementations**. The upstream ref was verified over SSH as `7d162367ebc3d3e1daa114b6e9aab3b84bc633b7` before editing. Its three additional commits concern evaluation code and documentation. The README update uses the upstream English README as its base.
- The **historical builder commit is unverified for each artifact**. The archive has no signed builder manifest or command record linking the bytes to a commit. A numeric replay establishes agreement with a concrete procedure and scope under the retained inputs. It does not identify the exact historical process or prove which tensors were consumed by a historical training job.
- The available logs are `rf-cpu-smoke-67022703.out`, `rf-evaluation-67022732.out`, `rf-preview-67022769.out`, and `rf-retrieval-67022969.out` under `$HOME/rhythmflow-542final/logs`. These are evaluation logs. The checkpoint arguments name `runs/sf_loo` and `runs/lm_bridge_loo`, but these historical run directories, their training logs, and an independently identifiable Stage 1 checkpoint were unavailable in the checkout and the named home staging directory. Scope statements below distinguish verified files, source-level behavior, and missing historical records.

## Observed inputs and replay fit scope

Dataset order in this table is **AIST++, FineDance, Motorica, LaFAN1, 100STYLE**.

| Artifact | Tested inputs and per-dataset counts | Result | Use |
| --- | --- | --- | --- |
| Packed normalization | Packed train sequences 952 / 179 / 102 / 61 / 697. Seed 0 sampled from these sequences for 20,000 draws, with counts 9,455 / 1,810 / 1,009 / 584 / 7,142. The anti-Motorica replay had 10,022 / 1,821 / 0 / 650 / 7,507 draws. | The replay with Motorica reproduces all four stored mean/std vectors exactly. The replay excluding Motorica differs by up to 0.012285 across vectors. | The current data loader uses these vectors for motion inputs, inference and FK evaluation. The historical training command and consumption of these exact bytes are unverified. |
| Packed bridge curve | Current implementation uses the eligible packed training sequences, window length weighting, dataset weights, seed 0 and 1,500 draws. Inclusive replay counts 330 / 370 / 298 / 205 / 297. Exclusive replay counts 410 / 464 / 0 / 266 / 360. Both used the same archived normalization. | Neither replay reproduces the stored packed curve. Maximum errors are 0.053864 and 0.018086. The original curve fit scope remains unverified. | The checked-out bridge trainer reads the packed curve, then normalizes and clips it. |
| Checkpoint bridge curve | The on-disk packed curve is normalized by its final value and clipped at 1. The embedded checkpoint array has 60 samples. | The transformed packed curve equals the embedded array exactly. The provenance of the curve fit remains unverified. | The archived evaluation uses the checkpoint curve for keyframe inference. |
| Dial quantiles | Original raw dial rows in packed train number 21,219 / 49,339 / 37,661 / 25,637 / 132,543. Replay uses equal total weight per included dataset. The archived raw array is float32. | Maximum error with Motorica is 5.47e-7, within the recorded replay tolerance. Exclusion yields 0.12034. The checked-out builder calculates quantiles before casting raw dials to float32 for storage. | Shapes captions and scoring bins. The corrected retrieval bank uses explicit text from eligible training rows. Current distribution analysis fits separate IQR scales and excludes Motorica from pooled fallback calibration. |
| Prior audio mean and standard deviation | Expected train selector yields 21,219 / 49,339 / 0 / 25,637 / 132,543 eligible windows. Seed 0 draws 286 / 662 / 0 / 360 / 1,692 windows. Accepted audio windows are 286 / 662 / 0 / 0 / 0, contributing 9,480 frames at stride six. | The excluded-Motorica replay reproduces both checkpoint vectors exactly. The counterfactual inclusive fit accepts 251 Motorica windows and differs by up to 13.8404. | Audio input normalization for prior training and audio-enabled scoring. Motion beat-noise generation uses its own phase features. |
| `codes_bridge_loo.npy` | 315,893 aligned rows by saved shape and expected index schema, each with four IDs in 0–63. Train rows before exclusions are counted above. Validation and test counts are listed below. | The saved tag is consistent with `prior.pt`. The checked-out extraction code transforms every measured window. Actual encoding checkpoint, builder commit and rowwise ID equality remain unverified without a historical encoding record or fresh inference. | Prior targets, previous-window context, oracle, and retrieval. Transforming a holdout window is distinct from fitting on it. |

Output SHA-256 values for the aggregate artifacts are listed below. Full file and replay input digests are in `provenance.json`.

| Value | SHA-256 |
| --- | --- |
| Packed normalization JSON object | `9c01f9c09e9e312c62fc9ad01ae9ab08dd95eb230bf540d8e6905fb546cd7498` |
| Packed bridge array | `be2761d623311207f872059170d3ea3c22d5a0d5a2e4504ae1041ee569e9d391` |
| Embedded bridge array | `c2edc3cdb9a987dcdf2c624cfd10d2cafdf016517598bbf246596de09b84bd29` |
| Packed dial quantile array | `b2ba06eba4ce20c72be2180c399cc6ab4f72441c1af8af65cf368ba8ed769554` |
| Prior audio statistics array | `df704df6b823194628a794473e91d0d90b4fdc243e27f691496f2620f2903622` |
| Ordered accepted prior audio frames | `dc17ac92ebc1d8c290c339a302f0e492fe8f310ad16f31234452d27f881825d1` |

## Validation and transform coverage

| Packed split | AIST++ rows | FineDance rows | Motorica rows | LaFAN1 rows | 100STYLE rows |
| --- | ---: | ---: | ---: | ---: | ---: |
| Train | 21,219 | 49,339 | 37,661 | 25,637 | 132,543 |
| Validation | 250 | 1,239 | 1,503 | 1,263 | 8,394 |
| Test | 250 | 3,718 | 4,988 | 5,945 | 15,598 |
| Unused | 6,207 | 139 | 0 | 0 | 0 |

`Windows(..., train=False)` selects the requested split but does not apply the `exclude` filter in the normal split path. The checked-out historical language trainer uses this mode for validation, so the eligible validation selector includes **1,503 Motorica windows from five sequences**. Replaying the initial seed-0 shuffle and 20 batches of 64 for the first metric yields dataset counts **19 / 124 / 155 / 133 / 849**. This is a reproduced selector, with no historical log to establish which validation batches ran or how they influenced checkpoint selection. The training-mode selector with `exclude=["motorica"]` omits Motorica.

## Paper wording

The shipped generator and prior were configured to exclude Motorica from gradient training. CPU replay establishes that the packed normalization uses Motorica and strongly supports the same conclusion for packed dial quantiles. The fitted audio statistics replay exactly without Motorica. Bridge fit isolation, original cache encoder provenance and the historical validation record remain unverified. Report Motorica as an excluded dataset in the checkpoint configuration and avoid claiming complete zero-shot data isolation.


## EDGE external music inference provenance

Full EDGE inference completed on Great Lakes in Slurm job `158153` (`COMPLETED`, exit `0:0`, one V100, 409 seconds). Smoke job `124426` (`COMPLETED`, one V100, 92 seconds) is retained. The full job used the existing EDGE virtual environment, upstream repository commit `17c3428669ed6733edd9d8c66f7dc62060b8e46d`, RhythmFlow source commit `09cd0ba17cabf2ecf8ddd5d73ab8f351f674b500`, and checkpoint SHA-256 `28ca4ce167bb17c36869b4d021af8762a34c6df034002f61b3bc1c1d0b1b02c7`. The local Jukebox prior and VQ-VAE hashes are recorded in `docs/evaluation/external_baselines.md`.

The frozen run-2811 AIST++ plan SHA-256 is `acb1a1e2e8aa4d515d02cd812fb8d744ea6e1f7ce64d23c0e2206aeb860ab3f4`; it selects 20 held-out sequences, 68 source windows, own tracks, donor tracks, and seed 404. Full sampling used own/wrong audio and seeds 0, 1, and 2. The adapter extracted 59 150-frame Jukebox feature crops from 30 fps WAV offsets, with 75-frame overlap. The scoring pass aligns the same packed source windows and both beat-feature tracks at the recorded `start`; EDGE's native Z-up output is converted to the packed AIST++ Y-up 24-joint SMPL order, clipped to `n_windows × 60` frames, and floor-adjusted using the 1st percentile of ankle/toe heights.

The final scoring CSV contains 120 unique `dataset,sequence_id,start,track,donor_track,n_windows,seed,condition` keys: 60 own-track and 60 wrong-track rows. The 120 motion archives are finite, 24-joint, 30 fps arrays. One archive (`1014_edge_own_0`) was reused from the matching smoke job; 119 were generated in job 158153. The sorted archive digest is `d7c5b5fadb15e7623a797121c213d4ec6aef1df0514e0de92bed77a1a00f5c3e`, and the 59-crop feature digest is `ac6e3ac1b26282bf5360d602ade0bb139fc7d04133d493967e250cdd5dbd4d38`. The source metrics CSV digest is `2c38cf130d231f6f997e6472fe33e9ad98861e13b554815cf000a269ac4da42b`. The audit found no duplicate keys, no invalid acceleration values, and no invalid metric identities.

The unchanged `lock_depth` metric returns NaN where fewer than six interior beats are available. Two manifest assignments (`1014`, `1054`) are labeled `insufficient_interior_beats`, yielding 12 unavailable rows in each of nine lock-derived fields (six per condition); these rows remain visible in `docs/evaluation/external_edge_metrics.csv` and the coverage CSV, and are excluded by finite-pair aggregation. The BPM/beat-count-matched primary subset has 16 sequences and eight own-track clusters. Bootstrap draws use seed 2026 and 1,000 draws, with track clusters primary and sequence clusters as sensitivity analysis.

The full motion archives, raw audio, feature cache, model weights and Slurm logs remain under HOME and are not part of the repository. Machine-readable provenance and output counts are in `docs/evaluation/external_edge_audit.json` and `docs/evaluation/external_edge_coverage.csv`.

## Contribution-study release provenance

The separately preserved A/B/C studies use the released EMA generator and prior
hashes above, based on source commit c014b848b34537057bc48462864aa93286555a74.
A validates 107,136 assignments, 35,712 diversity rows and 13 source sequences;
B validates 288 summaries, 1,440 stages and 32 frozen prompts; corrected C has
1,200 support-specific rows and reuses 8,160 valid residual rows. C required
2,040 shifted-control generations because original joints were not archived;
816 base/reference generations were not repeated. Original wrapped music scores
remain diagnostics and are not combined with the corrected scores.

See CONTRIBUTION_EVIDENCE.md for all protocol distinctions and the claim matrix,
[CONTRIBUTION_IMPLEMENTATION_AUDIT.md](https://github.com/syd127/542final/blob/a1d72e99a31c10e8230b5567c052f29ce978c24c/CONTRIBUTION_IMPLEMENTATION_AUDIT.md) for corrections, and
experiments/CONTRIBUTION_REPRODUCTION.md for CPU reproduction. Compact audits and
source hashes are in docs/evaluation/contributions/. The code-cache builder and
stored bridge curve fit provenance remain unverified; the experiment validates
the released checkpoint configuration, not a recovered historical fit process.
GPU allocation totals 3,436 seconds (0.954444 hours), including corrective replay
and superseded smoke diagnostics. No training, paper revision or Overleaf sync
was performed. Complete run artifacts are retained under HOME, never overwritten.
