# Experiments

Studies, evaluation and audits for RhythmFlow. Run every script from the checkout root,
for example `python experiments/eval_motion.py ...`. The scripts add `src/` (and, where
needed, `experiments/`) to the import path themselves.

The `contribution_*` scripts, `test_contribution_evidence.py` and the two `CONTRIBUTION_*.md`
protocols are listed with their SHA-256 in
[the release manifest](../docs/evaluation/contributions/RELEASE_MANIFEST.csv). Keep their
paths and contents unchanged. The `eval_*`, `music`, `keyframes` and `transfer` modules they
import also stay at this level.

## Studies

| Script | Question |
|---|---|
| `keyframes.py` | How to enforce keyframes at sampling time, and how the methods compare |
| `transfer.py` | Do latent actions transfer between bodies? |
| `music.py` | Three ways of making generated motion follow music, and how each was measured |
| `equivariance.py` | Is the generator time-shift equivariant? |
| `baseline_prior.py` | Small-transformer baseline for the language-model prior |
| `prompt_test.sh` | End-to-end prompt tests: does the measured motion follow the words? |
| `listening_study.py`, `listening_study.sbatch` | Blind own-track vs swapped-track listening study kit |
| `claim2_compare.py`, `claim2_eval.sbatch` | End-to-end latent actions vs a reconstruction tokenizer ([results](../docs/evaluation/tokenizer_comparison.md)) |

## Evaluation (archived run 67022732 and targeted run 2811)

| Script | What it does |
|---|---|
| `eval_job.sh` | Great Lakes job that runs the stages below in order |
| `eval_motion.py` | Motion fidelity, native-skeleton transfer and keyframe baselines |
| `eval_prompt.py` | Caption adherence, latent-action priors and prompt ablations |
| `eval_beats.py` | Beat-shaped noise with track-specificity and motion-quality controls |
| `eval_summary.py` | Sequence/track bootstrap tables from the evaluation CSVs |
| `eval_common.py`, `eval_donors.py`, `eval_retrieval.py` | Shared helpers, seeded action donors, caption-only retrieval |
| `eval_cpu_audit.py`, `eval_targeted_audit.py`, `eval_plan_audit.py`, `eval_provenance.py` | CPU-only audits of archived rows, plans and packed artifacts |
| `eval_preview.py` | Frame-exact MP4 previews with sample-exact audio |
| `report_audit.py` | English snapshot of the archived report tables |
| `test_eval_cpu.py` | CPU regression tests for the above |

## Contribution sensitivity studies (December 2026)

See [CONTRIBUTION_REPRODUCTION.md](CONTRIBUTION_REPRODUCTION.md) and
[CONTRIBUTION_TEMPORAL_PROTOCOL.md](CONTRIBUTION_TEMPORAL_PROTOCOL.md).

| Study | Inference | Summary and audit |
|---|---|---|
| A: keyframe noise width | `contribution_noise_width.py`, `contribution_noise_width_job.sh` | `contribution_noise_width_summary.py`, `contribution_merge_width.py`, `contribution_audit_width.py` |
| B: multi-window prompt seams | `contribution_prompt_seams.py`, `contribution_prompt_seams_job.sh` | `contribution_prompt_seams_summary.py`, `contribution_audit_prompt.py`, `contribution_stitching_audit.py` |
| C: temporal shifts | `contribution_temporal_shift.py`, `contribution_temporal_shift_job.sh`, `contribution_temporal_boundary.py` | `contribution_temporal_summary.py`, `contribution_audit_boundary.py`, `contribution_audit_temporal_statistics.py` |
| Shared | `contribution_code_statistics.py`, `contribution_gpu_accounting.py` | `contribution_export.py`, `contribution_export_temporal.py`, `contribution_figures.py`, `contribution_temporal_figure.py`, `test_contribution_evidence.py` |

## External baselines: `external/`

Adapters and Slurm jobs that score EDGE, Bailando, MDM, T2M-GPT, MotionGPT and published
motion tokenizers on our test plans. They import the shared `eval_*` modules from this
folder. `ext_edge.py` is hash-pinned in the
[EDGE audit](../docs/evaluation/external_edge_audit.json), so it is left byte-for-byte
unchanged and its job adds `experiments/` to `PYTHONPATH` instead. Protocol and commands:
[external_baselines.md](../docs/evaluation/external_baselines.md); results:
[external_baseline_results.md](../docs/evaluation/external_baseline_results.md).
