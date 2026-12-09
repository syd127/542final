# Validated contribution-study tables

Source base: c014b848b34537057bc48462864aa93286555a74. These new fixed-checkpoint
studies are distinct from the historical and external benchmark tables one directory
above. Full interpretation and all intervals: ../../../CONTRIBUTION_EVIDENCE.md.
No training, fine-tuning, paper revision or Overleaf synchronization is included.

| Files | Source run / population | Pairing / bootstrap unit |
| --- | --- | --- |
| noise_width_aggregate.csv; noise_width_paired.csv | contribution-noise-width-v1, 107,136 metrics and 35,712 diversity rows, 13 sequences | sequence_id,start,gap,seed; sequence_id |
| noise_width_sequence_statistics.csv | Same A raw rows reduced to sufficient per-sequence statistics; NPSS numerator/power sums retained | gap,method,sequence_id; sequence_id |
| noise_width_plan.json; width_specification.csv | Frozen A protocol and explicit initialization scales | Assignment hash references original HOME CSV |
| prompt_seam_*.csv | contribution-prompt-seams-v2/rotation-full-v1; 288 summaries / 32 prompts / 3 seeds; 1,440 stages | prompt_id,seed; prompt_id; by-body conditional subsets separate |
| prompt_summary_metrics.csv; prompt_planner_captions.csv; prompt_action_ids.csv; prompt_assignment.csv | Frozen 32-scenario set, 160 captions, 480 seed-action rows | prompt_id,stage,seed; shared format and fixed body caveats |
| code_statistics.csv; code_frequencies.csv; code_cache_provenance.json | Existing codes_bridge_loo cache: 315,893 overlapping windows | Descriptive; no bootstrap or verified cache builder checkpoint |
| within_motorica_correct_geometry.json | 28 transfer rows / 27 unique pairs; 8 same-offset geometries | Geometry audit, not a new transfer score |
| temporal/*temporal_*.csv | Boundary-safe C, 1,200 corrected metric rows, 8,160 reused residual rows | sequence_id,seed,family,shift,support,feature_scope; sequence_id and track separately |
| temporal/residual_sequence_seed_means.csv | Valid original residuals reduced within sequence/seed/control/support/feature scope | n_windows retained; not raw-motion redistribution |
| temporal/gpu_accounting* | 13 terminal allocations, 3,436 GPU-seconds | Allocation records, not active GPU time; excludes earlier project jobs |
| *audit*.json; *replay*.json; temporal/independent_validation.json | Output-level verification, independent statistics and deterministic replays | Counts and missing values retained |

All new confidence intervals are pointwise 95%, 1,000 bootstrap draws, seed 2026;
no multiplicity adjustment. NPSS uses power-weighted ratios of sums. Other A
metrics balance sequences; B balances prompts; C balances the stated cluster
units after finite-value filtering. Each aggregate/paired CSV reports sample
counts, source run, pairing key and bootstrap unit. C's beat association is
unavailable after boundary exclusion (2 sequences, 1 track), not evidence of no
association. Original circular-wrap music scores are diagnostic and not released
as final synchronization conclusions.

The 30 missing earlier B raw trajectories are disclosed; all metric rows are
complete and all 258 available raw trajectories passed independent checks.
B CSV source labels retain v1 for continuity; the population is exclusively v2.
Raw motion/audio, checkpoints, environments, caches and logs are excluded.
See FIGURE_INDEX.md for figures and ../../../experiments/CONTRIBUTION_REPRODUCTION.md
for reproducible CPU commands. All historical publication figures remain intact.

## Release serialization

The HOME inference/statistical artifacts retain their original bytes. Git CSV
release copies use LF line endings to pass whitespace checks; all parsed rows
match the source artifacts exactly. Source and release hashes are distinct in
export provenance and the release manifest. Original CRLF publication copies
are additionally archived at HOME eval/contribution-release-original-crlf-v1.tar.gz.
Bootstrap byte-identity claims compare original HOME tables to original HOME
replays, not normalized Git copies. Frozen assignment hashes identify the HOME
source CSV; the Git copy has LF line endings and its own manifest hash.
