# RhythmFlow evaluation status and CPU corrections

Archived inference run **67022732** remains immutable. The CPU correction bundle is at `$HOME/rhythmflow-542final/eval/evaluation-67022732-cpu-corrections-v1`. All 44 original artifacts in the pre-correction inventory matched their recorded SHA-256 hashes. The checkpoints also matched their recorded hashes. No training, fine-tuning, GPU inference or SLURM submission was performed during this correction. The pre-correction report is preserved as `historical_report_original.md` in the bundle.

## Status

| Scope | Status | Evidence or next result |
| --- | --- | --- |
| Archived test evaluation | Historical inference | Original checkpoint-tagged rows and confidence intervals remain available. The prior four evaluation jobs completed in archived accounting. The two historical GPU allocations total 1,184 seconds. |
| Retrieval | Implemented and CPU-verified | 139 original captions and 417 seed assignments exported. The caption-only motion results are pending inference. Archived retrieval is relabeled `retrieval_gt_dial` in copied tables. |
| Motorica provenance | CPU-replayed and partially unresolved | Packed normalization and prior audio fits replay exactly. Dial quantiles agree within tolerance with Motorica included. Historical bridge fit, builder commits, code cache ancestry and training logs remain unverified. |
| Keyframes | Implemented, CPU-verified and recomputed | Checkpoint–sampler guard, main versus diagnostic tables and estimated absolute seam acceleration from existing rows. A matched Stage 1 Gaussian comparison is blocked by the missing verified checkpoint. |
| Wrong donors | Implemented and CPU-verified | Three action donor assignments, strict transfer target exclusions and BPM/beat-count track planning. Corrected donor motion outcomes are pending inference. Existing music crossover and ordinary-noise effects were recomputed. |
| Visuals | CPU-verified | Six CFR MP4 previews each contain 60 frames, exactly 2 seconds of video and sample-exact audio. |
| Distribution | Recomputed and partially pending | Handcrafted kinematic and acceleration distances, seed diversity and three preview sets of spectral distances. Test-wide spectral metrics require generated trajectories. Learned-feature FID/FMD remains unavailable. |

The checkout remains on `main` at `d7166985db1eeffa9417817bd181715f71ac326c`. The live upstream ref was verified as `7d162367ebc3d3e1daa114b6e9aab3b84bc633b7` before editing. The README includes the teammate's upstream changes. No changes were committed or pushed.

## Checkpoints and reference protocol

- Generator `weights/generator.pt` SHA-256 `ae8034cc69bb68a8d421f268b9b573c8fcb7b45a24f8b4fab8327afa3be95445`. EMA, Stage 1 step 254000, bridge step 100000, and `exclude=["motorica"]`.
- Prior `weights/prior.pt` SHA-256 `63e2b25707bc9e580748b0b0d139270838c0483981009a8af26a2781912d28bf`. Step 10000, LoRA rank 16, cache tag `bridge_loo`, and the same exclusion. Caption-only retrieval requires the cache and generator, with no Phi forward pass.
- Test sequences for AIST++, FineDance, Motorica, LaFAN1 and 100STYLE are 20 / 19 / 14 / 13 / 73. The archive has 278 motion windows, 139 caption windows, 386 source/target pairs per transfer method, 2,232 Subject 5 windows per LaFAN1 gap and 50 beat sequences. Most generators used 5 Euler NFE, 60 frames at 30 fps and seeds 0/1/2 where indicated below. Paired noise keys use source sequence ID, start frame and noise seed.
- The [provenance audit](EVALUATION_PROVENANCE.md) records exact fit counts, file hashes, replay evidence and unverified links. Both checkpoint settings exclude Motorica from gradient training. Packed normalization nevertheless includes Motorica. The validation selector can include 1,503 Motorica windows. The evidence supports the checkpoint configuration wording only.

## Archived test results and corrected interpretation

These point estimates come from the archived results. They remain useful as checkpoint- and protocol-specific observations. The original run used a single sorted-sequence wrong-action donor rule. For AIST++, 20 of the 40 seed-0 wrong-action windows shared a label and 20 shared a track. The counts are separate; their intersection was not measured. 100STYLE shared labels for 128/146. Each donor sequence was used twice per source dataset. This establishes substantial donor structure. It does not provide results for the corrected donor assignments.

| Dataset | Correct actions MPJPE, cm | Historical wrong MPJPE, cm | No actions MPJPE, cm |
| --- | ---: | ---: | ---: |
| AIST++ | 19.80 | 38.97 | 34.02 |
| FineDance | 18.15 | 34.73 | 28.49 |
| Motorica | 20.30 | 37.47 | 32.58 |
| LaFAN1 | 27.16 | 124.17 | 97.98 |
| 100STYLE | 15.62 | 84.61 | 70.97 |

The archived transfer mean Spearman for AIST++ to FineDance was 0.419 correct, 0.280 wrong and 0.044 none. The wrong donor assignments in that result are historical. The old Motorica-to-Motorica target selection reused the source sequence twice. The corrected plan has no source–donor or target–source/donor sequence collisions.

The archived Phi text-only vs no-text travel hit rate was 69.6% vs 23.6%, and reach was 37.5% vs 36.6%. Oracle reach was 40.8%. These comparisons use the archived source windows and are unaffected by the retrieval relabel. The archived donor retrieval used hidden continuous GT dials and bins, including when choosing among equal-looking captions. Its hit rates cannot be used for a text-only baseline claim. The caption-only API matches exact ordered action words first, then action-word Jaccard overlap. Recognized comma-delimited attributes are ranked by explicit exact matches, fewer missing requested attributes and smaller ordinal distance. Omitted attributes contribute nothing. Unrecognized text contributes lexical action tokens, the first conflicting attribute per dial wins, and final ties use the smallest training sequence ID/start/row. Query ID, hidden bins and GT dials are absent from the API and the donor selection pathway.

### Keyframes

Bridge and SLERP form the primary short-window table. Gaussian condition, pin, guide and DNO from the bridge checkpoint are sampler diagnostics. The archived guide and DNO each cover one window per dataset. The new public entry points require an explicit diagnostic flag for Gaussian methods with a bridge checkpoint. A Stage 1 checkpoint supports matched condition and pin baselines under a common 2+2 mask, noise, NFE and metrics.

| Dataset | Bridge landing, cm | SLERP landing, cm | Bridge seam ratio | SLERP seam ratio | Bridge estimated seam, cm/frame² | SLERP estimated seam, cm/frame² |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| AIST++ | 0 | 0 | 1.76 | 0.83 | 1.185 [0.896, 1.472] | 0.776 [0.577, 0.961] |
| FineDance | 0 | 0 | 1.59 | 1.10 | 0.687 [0.590, 0.797] | 0.474 [0.409, 0.542] |
| Motorica | 0 | 0 | 1.61 | 0.69 | 1.134 [1.000, 1.258] | 0.554 [0.444, 0.665] |
| LaFAN1 | 0 | 0 | 1.84 | 1.31 | 1.302 [1.165, 1.461] | 0.974 [0.818, 1.131] |
| 100STYLE | 0 | 0 | 5.89 | 1.34 | 0.738 [0.662, 0.816] | 0.545 [0.467, 0.622] |

The 278 windows use `sequence_id,start,seed`, sequence bootstrap, 1,000 draws, seed 2026. Absolute whole-clip acceleration is archived. Absolute seam acceleration is estimated by multiplying archived seam ratios by the independently decoded CPU reference seam magnitude with the archived clamp and mask. The analogous whole-clip reconstruction agrees with the saved value to mean absolute error 0.00001469 and maximum 0.001854 cm/frame² across 2,790 rows. These are reconstructed seam values, with no generated-joint export for independent framewise confirmation. Raw acceleration ratios can be inflated by near-static references.

LaFAN1 retains zero velocity, SLERP and the bridge in the main benchmark. The archived Subject 5 L2P values for 5/15/30/45 frames were 1.523/3.694/6.600/9.329 for zero velocity, 0.373/1.249/2.316/3.447 for SLERP and 0.350/0.814/1.522/2.297 for bridge. All 24 archived numerical checks for zero velocity and SLERP fell within Ubisoft's expected ranges. [Ubisoft evaluation checks](https://github.com/ubisoft/ubisoft-laforge-animation-dataset/blob/master/evaluate_test.py)

### Music paired effects

The outcome is **own-track lock minus swapped-track lock**. Each effect compares this outcome under own-track conditioning with the same outcome under the stated reference. This is a crossover contrast for the swapped reference. Match keys are `sequence_id,start,seed,track,donor_track,n_windows`. Missing or nonfinite pairs are excluded. Valid seed effects are averaged by cluster with 1,000 percentile-bootstrap draws and seed 2026. AIST++ clusters by own track, other subsets by sequence. Reuse of swapped tracks can introduce dependence across clusters. Distinct track IDs do not establish distinct recordings when audio assets were copied under different names.

| Subset at mix 0.2 | Cluster / valid units | Sequences / seed pairs | Own vs swapped, 95% CI | Own vs ordinary, 95% CI |
| --- | --- | --- | --- | --- |
| AIST++ | Track / 9 | 18 / 54 | 0.338 [0.183, 0.467] | 0.069 [-0.048, 0.171] |
| FineDance all | Sequence / 19 | 19 / 57 | 0.742 [0.573, 0.909] | 0.395 [0.275, 0.520] |
| FineDance street | Sequence / 9 | 9 / 27 | 0.849 [0.643, 1.030] | 0.408 [0.211, 0.593] |
| Motorica | Sequence / 11 | 11 / 33 | 1.269 [0.904, 1.598] | 0.624 [0.399, 0.829] |

The 378-row table includes all three mixing coefficients, direct own-lock contrasts, bounce/foot/body crossover effects, relative and absolute acceleration, code recovery, and FineDance families. These effects reuse the original non-tempo-matched donor assignments. The archived phase-shift control and acceleration trade-off still limit musicality claims. The new BPM plan includes 50 sequences and 218 windows, of which 40 plans meet both tolerances (10 BPM and two interior beats), eight use the nearest valid match, and two have insufficient interior beats. Those two retain a labeled fallback and are excluded from metrics that require six interior beats on each side. The preview correction does not change the motion-domain beat statistics.

### Distribution metrics

The 105-row handcrafted table covers five descriptor Wasserstein-1 distances per dataset/condition, absolute-acceleration distribution distance and seed diversity. Descriptor coordinates are divided by the training IQR for the evaluated dataset. Motorica uses pooled excluding-Motorica training IQR. Absolute acceleration uses the matched dataset reference median as its scale. Diversity is native joint-space cm for seeds 1/2 versus seed 0. Archived generated and reference descriptor rows share sequence/start/seed; reference roughness was decoded from the packed store on CPU. Intervals resample original sequences (1,000 draws, seed 2026). Distances describe handcrafted features. For example, AIST++ travel Wasserstein distance in training-IQR units is 0.331 [0.223, 0.465] correct, 0.412 [0.241, 0.744] historical wrong, and 0.672 [0.354, 1.026] none.

Archived preview NPZs support one paired root-relative, motion-centered, Hann-windowed articulation power spectrum per music dataset. After excluding DC, each native-skeleton spectrum is normalized to unit power, making the metric invariant to a uniform scale. Frequency Wasserstein distances in Hz for ordinary / own 0.2 / swapped 0.2 are **0.460 / 0.444 / 0.453** on AIST++, **0.441 / 0.460 / 0.382** on FineDance and **0.095 / 0.185 / 0.165** on Motorica. These nine paired descriptions have one sequence per dataset and no confidence intervals. Full held-out spectral improvement and learned-feature FID or FMD cannot be scored from the currently saved CSVs.

### Audio preview validation

The original GIF-derived previews had a 1.8-second timeline for 2.0 seconds of source pose frames. The corrected versions render directly to CFR H.264 from the 60-frame joints NPZs at 30 fps. Frame PTS are 0 through 59/30. The audio crop starts at exactly the representable WAV sample for `start/fps` and encodes as lossless ALAC. FFprobe and decoded PCM checks passed on all six outputs. The synthetic regression test verifies first/last video markers as well as known audio samples at a nonzero source offset and at the last sample. The original WAV members and per-file sample offsets are in `previews/validation.json`. There were no missing requested WAV or NPZ inputs.

## Deliverables, verification and reproduction

| Artifact under the new bundle | Purpose |
| --- | --- |
| `provenance.json` | Hashes, input counts, CPU fit comparisons and validation-selector replay |
| `tables/manifest.json` and `tables/retained_summary.csv` | Source inventory, row counts, archived statistical estimates and corrected labels |
| `tables/keyframe_main.csv`, `tables/keyframe_diagnostic.csv`, `keyframe_seam/` | Split keyframe tables and reconstructed absolute seam with closure check |
| `tables/retrieval_gt_dial.csv` and `retrieval_plan/retrieval_plan.csv` | Archived contaminated baseline and 417 caption-only planned rows |
| `plans_manifest.json`, `donor_plan/motion_donor_plan.csv`, `music_plan/beat_plan.csv` | 834 motion assignments and 1,158 transfer assignments; 50 distinct-track audio assignments |
| `tables/historical_donor_audit.csv`, `tables/music_paired_effects.csv` | Legacy donor reuse audit and recomputed paired effects |
| `tables/handcrafted_distribution.csv`, `tables/preview_spectral.csv` | 105 distribution rows and 9 one-clip spectral comparisons |
| `previews/` | Six corrected videos and validation metadata |
| `archived_report_tables/` | English numerical archive and audit, including Ubisoft validation |
| `historical_report_original.md` | Preserved pre-correction report |

The CPU suite is `experiments/test_eval_cpu.py`. Tests cover two levels of caption isolation, missing and unknown text, seeded donor assignment and target exclusion, sampler compatibility, absolute acceleration, finite paired matching, spectral normalization and media timing markers. Run from the repository root using a **fresh** home output name for reproduction. The existing bundle and the original run are both retained.

```bash
RF="$HOME/rhythmflow-542final"
D="$RF/data/processed/unified"
ARCHIVE=/scratch/eecs542f26s001_class_root/eecs542f26s001_class/shared_data/rueyday_542final/data.tar
OLD=results/evaluation-67022732
OUT="$RF/eval/reproduce-cpu-v1"
PY="$HOME/.venvs/rhythmflow-542final/bin/python"
mkdir "$OUT"
source /sw/lmod/lmod/init/bash
module load ffmpeg/7.1.0
export CUDA_VISIBLE_DEVICES= OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLCONFIGDIR="$OUT/mpl"
"$PY" -B -m unittest discover -s experiments -p test_eval_cpu.py -v
"$PY" -IB experiments/eval_provenance.py --data "$D" --logs "$RF/logs" --out "$OUT/provenance.json"
"$PY" -IB experiments/eval_cpu_audit.py "$OLD" --data "$D" --out "$OUT/tables"
"$PY" -IB experiments/eval_cpu_audit.py "$OLD" --data "$D" --out "$OUT/keyframe_seam" --seam-only
"$PY" -IB experiments/eval_prompt.py --data "$D" --out "$OUT/retrieval_plan" \
  --retrieval-source "$OLD/prompt/prompt.csv" --plan-only --seeds 0 1 2
"$PY" -IB experiments/eval_motion.py --data "$D" --out "$OUT/donor_plan" --plan-only \
  --windows 2 --donor-seeds 101 202 303
"$PY" -IB experiments/eval_beats.py --data "$D" --out "$OUT/music_plan" --plan-only \
  --windows 5 --track-seed 404
"$PY" -IB experiments/eval_plan_audit.py "$OUT" --source "$OLD" --packed-index "$D/packed/index.json"
"$PY" -IB experiments/eval_preview.py "$OLD/beats" --archive "$ARCHIVE" --out "$OUT/previews"
"$PY" -IB experiments/report_audit.py --source "$OLD" --out "$OUT/archived_report_tables"
```

### Pending inference

The following commands are records for an independently approved inference session. None were executed during the CPU correction. Use the exact generator listed above, test split, fresh home output directories and 5 NFE. For all reported CIs, aggregate repeated seeds and donor draws within original sequence clusters, use 1,000 percentile bootstrap draws with seed 2026, and retain matched keys. For music use track clusters in AIST++ and sequence clusters elsewhere, reporting valid pair counts and matched-only sensitivity. For transfer report each donor seed and source-cluster results, with repeated target and donor sharing acknowledged. A paired comparison involving corrected transfer must use the refreshed correct/no-action rows because target assignment changed.

#### Resource planning

The only verified GPU tier is the archived Tesla V100-PCIE with **16 GB** of VRAM. That run completed the generator stages at motion/transfer batch size 16, prompt batch size 8 and up to five windows per music sequence. Use 16 GB VRAM as the initial allocation target for the commands below. Peak CUDA memory was not recorded, so these are reference configurations without a measured minimum. The archived 40 GB allocation was host RAM. No command below loads Phi for a forward pass.

| Pending experiment | Expected rows and model work | Indicative wall time on a comparable V100 after startup |
| --- | --- | --- |
| Caption-only retrieval | 417 generated windows, batch 8 | No isolated timing. The archived follow-up took 2m40s for 93 donor replacements plus a full CPU summary rebuild. |
| Wrong-action motion | 2,502 generated windows, batch 16 | Allow roughly 1–3 min initially. The archived mixed motion and keyframe prefix took about 81 s and also included diagnostic and interpolation work. |
| Corrected transfer | 2,702 rows, with 2,316 generated windows and 386 CPU retarget rows, batch 16 | Roughly 0.5–2 min with an already staged environment. The archived four generated conditions plus retargeting took about 20 s within the running motion process. The corrected plan adds two generated conditions. |
| BPM-matched music | 1,250 sequence-level rows, with 4,578 generated windows across the 21 stochastic conditions | Roughly 2–4 min. The archived beat stage took 118 s with the same aggregate number of windows but different donor assignments and window starts. |
| Optional full-test correct/none spectra | 1,668 generated fidelity rows, with 1,112 additional diversity rows from those same trajectories, batch 16 | No isolated spectral timing. Initial allowance of 1–3 min uses the 81 s mixed motion/keyframe prefix as a reference. |
| Matched Stage 1 Gaussian samplers | 1,668 generated rows, batch 16, blocked until the EMA checkpoint is verified | No verified timing or memory for that checkpoint. Use the archived 16 GB configuration only if the architecture and normalization contract match. |

The ranges are planning estimates. They exclude scheduler wait, cold weight loading, CPU bootstrap summaries and storage staging. Measure a small subset on the assigned device before requesting a larger workload. Existing keyframe, LaFAN1, prompt and music metrics remain available for comparisons on their original windows. The corrected transfer and BPM-matched comparisons require controls on the new targets or windows, respectively.

To avoid additional sampling, include `--spectral` in the first wrong-action run if those spectra are needed. Compute roughness, fidelity, descriptors, diversity and spectral scores from those same generated joints. The optional correct/none pass needs new trajectories because the original run retained only scalar metrics for those conditions. The archived beat preview NPZs remain usable for CPU rendering and preview-level spectra. Full generated trajectories are not persisted by the metric-only commands below.

```bash
# Use the same RF, D, OLD and PY definitions as above.
FUTURE="$RF/eval/pending-inference-v1"
G=weights/generator.pt

# 417 rows: 139 archived windows x three noise seeds, no Phi forward pass.
"$PY" -IB experiments/eval_prompt.py --device cuda --data "$D" --split test \
  --ckpt "$G" --prior weights/prior.pt --codes bridge_loo --batch-size 8 --steps 5 \
  --seeds 0 1 2 --retrieval-source "$OLD/prompt/prompt.csv" --out "$FUTURE/retrieval"

# 2,502 wrong-motion rows: 278 windows x three noise seeds x three donor seeds.
"$PY" -IB experiments/eval_motion.py --device cuda --data "$D" --split test \
  --ckpt "$G" --parts wrong_motion --windows 2 --batch-size 16 --steps 5 \
  --seeds 0 1 2 --donor-seeds 101 202 303 --out "$FUTURE/wrong_motion"

# 2,702 rows: 386 paired windows x (three wrong donors plus four other methods).
# Target assignment uses seed 111 and excludes every selected donor and the source.
"$PY" -IB experiments/eval_motion.py --device cuda --data "$D" --split test \
  --ckpt "$G" --parts transfer --windows 2 --batch-size 16 --steps 5 --seeds 0 \
  --donor-seeds 101 202 303 --out "$FUTURE/transfer"

# 1,250 metric rows: 50 sequences x (seven generated variants x three seeds + four controls).
"$PY" -IB experiments/eval_beats.py --device cuda --data "$D" --split test \
  --ckpt "$G" --windows 5 --steps 5 --seeds 0 1 2 --track-seed 404 \
  --mix 0.1 0.2 0.3 --out "$FUTURE/bpm_matched_beats"

# Optional test-wide articulation spectra. 1,668 spectral fidelity rows for correct/none.
# Add --spectral to the wrong_motion command to retain its 2,502 spectral rows.
"$PY" -IB experiments/eval_motion.py --device cuda --data "$D" --split test \
  --ckpt "$G" --parts motion --spectral --skip-sampling-diagnostics \
  --windows 2 --batch-size 16 --steps 5 \
  --seeds 0 1 2 --out "$FUTURE/motion_spectra"
```

The matched Stage 1 comparison requires a verified Stage 1 EMA checkpoint with the same skeleton vocabulary and packed normalization contract. Record its actual step and SHA-256 before use. Expected output is 1,668 rows (278 windows × 3 seeds × condition/pin). Use the same packed store and mask as archived bridge and SLERP. After checkpoint verification, the options are `--parts keyframes --samplers condition pin --windows 2 --steps 5 --batch-size 16 --seeds 0 1 2 --ckpt "$STAGE1" --out "$FUTURE/stage1_keyframes"` with the same `eval_motion.py` entry point and test split. The diagnostic flag applies only to bridge-checkpoint Gaussian experiments.

Future work includes verified builder and training logs, a matched Stage 1 checkpoint, and a validated external feature encoder if learned-feature distribution scores are needed. Contextual genre accuracy and blind evaluations of music quality remain open. The legacy small Transformer comparison is optional unless the paper claims an advantage over that baseline.
