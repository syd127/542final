# Contribution evaluation implementation audit

## Final status and scope

A, corrected rotation-crossfade B, and boundary-safe C completed inference.
All statistical validation described below passed. No training or fine-tuning
was performed. Existing valid external baselines were reused. Source base:
`c014b848b34537057bc48462864aa93286555a74`. Paper/Overleaf revisions are held
for independent scientific review. This current report supersedes initial
pre-inference status descriptions; the chronological notes remain in HOME
`eval/contribution-final-document-history-v1/` and the earlier handover bundle.

## What was already valid

The existing generator, prior, stored bridge, benchmark metric helpers and
historical evaluation artifacts were preserved. A's 107,136-row frozen
assignment was valid and reused; it was not regenerated because the agent
changed. The 60-frame/four-frame-overlap duration formula was valid:
60 + 4*(60-4) = 284 frames. Existing external prompt, tokenizer, music,
transfer and LaFAN1 literature results were reused without duplicate inference.

## Independently identified and corrected defects

| Issue | Scientific consequence | Correction / verification |
| --- | --- | --- |
| Diversity slice indexed batch rather than time | Wrong missing-frame diversity | Correct time axis; paired-seed tests and full assignment audit |
| Lost batch dimension / extra prior action dimension | Invalid sampler inputs | Correct batch and FSQ tensor shapes; real GPU smoke outputs checked |
| Crossfade computed but discarded | Baseline did not implement blending | Write overlap back and test analytic discontinuous trajectories |
| World-position crossfade changes bone lengths | Unphysical baseline could bias seam comparison | Replace primary with native local rotation SLERP + root LERP; retain old smoke only as diagnostic |
| Incorrect 60-frame seam stride | Metrics evaluated wrong boundaries | Four-frame overlap implies 56-frame appended stride; summary entry and exit joins checked |
| Global orientation / root-frame inconsistency | Accumulating body drift at joins | Explicit local/world transformations; five-body integration and raw-motion checks |
| Five dials collapsed to scalar | Invalid requested-attribute hit rates | Preserve all five calibrated percentiles; independently recompute all 1,440 stage rows |
| CSV schema from first row only | Incomplete fields / failed writes | Union of fields; all expected outputs and key sets validated |
| Duplicate main invocation | Duplicate generation | Single entry point; complete paired keys unique |
| Forty assignments from eight templates | Inflated independent prompt count | Archive v1 drafts; freeze 32 distinct authored scenarios in v2 before outcomes |
| A null-action versus source-action inconsistency | Reference-motion conditioning changes benchmark | Use null actions matching eval_motion.lafan; no hidden encoded source actions |
| NPSS unweighted averaging | Different spectral estimand | Retain numerator/power denominator and ratio-of-sums bootstrap |
| C music and acceleration crossed circular wrap | Artificial roughness / beat specificity | New boundary-v2 support-specific scores, original helper functions per continuous segment |
| C original joint arrays absent | Cannot repair scalar scores on CPU | Necessary replay of 2,040 shifted controls only; keep all 8,160 valid residual rows and skip 816 references |
| Broad flow-only loss claim | Incorrect architecture description | Verify checkpoint position/velocity/skating weights 5/10/2; no separate AE decoder or FSQ commitment loss remains correct |
| All transfer cells treated as different geometries | Overstates skeleton independence | Seven cross-dataset cells plus within-Motorica; eight of 27 within-Motorica pairs share offsets |
| Cached entropy interpreted as measured compression | Unverified checkpoint ancestry and ignored dependence | Descriptive marginal entropy only; nominal bitrate excludes side information |

## A mathematical and data audit

Observed keyframes have zero width and exact supplied poses in all methods.
Means depend only on observed poses, tested by perturbing hidden reference frames.
Nearest-frame distances and the hand ramp sqrt(min(d,59)/59) are explicit.
The legacy linear_distance_ramp identifier refers to this square-root width.
Absolute noise scale differs by design and is reported, not RMS-matched.
No claim isolates curve shape from amplitude. Albergo's Section 4.1 equation
was checked against the original paper; our variant is inspired initialization,
not reproduction of its trained model. Stored curve fit provenance remains unknown.

All 107,136 metrics and 35,712 diversity rows match frozen assignment keys;
all A landing errors are zero. All 8,928 empirical seed-0 benchmark components
match archived L2P/L2Q/NPSS exactly. Independent point estimates and complete
bootstrap replay passed. Thirteen source sequences are resampled together
with all their windows and seeds; NPSS retains spectral-power weighting.

## B physical and statistical audit

Crossfade applies shortest-path local quaternion SLERP and root translation
LERP over four frames (weights 0,1/3,2/3,1), then native FK. Corrected GPU smoke
bone error is below 3.6e-7 m; frames outside overlap are unchanged proposals.
All methods produce 284 frames. Overwriting/crossfade share independent proposals,
and bridge reuses their first window, then constrains subsequent windows.
Summary seam metrics include entry/exit; stage metrics retain exit-only diagnostics.
Velocity discontinuity compares pre/post-overlap velocity and may differ in ranking
from pose jumps. Exact overlap errors are measured separately for each method.

There are 288 complete summary rows, 1,440 stage rows, 160 captions and 480 action
rows. Independent metric/geometry checks cover all 258 saved raw trajectories;
30 earlier nonzero-seed trajectories are unavailable, not silently regenerated.
All 96 seed-0 representative clips are available. Independent summary points,
paired points and four bootstrap-table replays passed. The 32 authored scenarios
share a five-stage format and five fixed body assignments, limiting generalization.
All five dials use per-dataset train quantiles; do not pool with old calibration.

## C temporal and boundary audit

Coupled shifts roll noise, audio phase and chunk-aligned actions together;
noise-only and phase-only are partial interventions. Position-aligned controls
also roll learned absolute frame embeddings via a temporary hook removed in
finally. Residuals use active normalized 6D articulation rotations, exclude
root motion and invalid denominators, and retain valid nonwrapped temporal support.
No keyframe conditioning is present. The mathematical residual is specified in
experiments/CONTRIBUTION_TEMPORAL_PROTOCOL.md.

Primary score support is the unwrapped suffix; sensitivity scores both continuous
segments independently. Existing filters, +/-10 beat contexts and six-event
minimum remain unchanged. Second differences never cross wraps. Ground truth
uses identical support. All 1,200 rows reproduce from 60 cached arrays exactly;
9,819 missing field values remain missing. Four statistical replays are byte-identical.
Independent estimates reproduce 2,304 aggregate/paired points within 1.78e-15.
Only two sequences / one track retain finite beat association after exclusions;
rho and CI are unavailable. Old wrapped correlations remain diagnostics.

## CPU regression and resource verification

Nine original tests and 21 contribution tests pass (30 total). New tests cover
observed masks, hidden-target perturbation, matched Gaussian draws, weighted NPSS,
overlap seams, five dials, physical rotation interpolation, temporal hook cleanup,
complete statistical pipelines, wrap exclusion, analytic acceleration, unwrapped
primary support, and unavailable single-track intervals. CPU integration checks
use actual five-body geometry but do not substitute for output-level audits.

Thirteen terminal Slurm records total 3,436 allocated GPU-seconds (0.954444 h).
The superseded B job was cancelled before allocation; smoke/diagnostic/corrective
allocations are included. No running or queued contribution jobs remain. This
scope excludes earlier project/external-baseline accounting. See the public
accounting table and CONTRIBUTION_EVIDENCE.md for artifact paths and all numbers.
No new outputs were written to exhausted class storage. Historical artifacts,
checkpoints and publication figures are preserved; no LaTeX/Overleaf files changed.

## Source-hash qualification

B and corrected C release source hashes equal their recorded inference script
hashes exactly. A metadata records input/checkpoint/assignment/curve hashes but
does not record an inference-script digest. Its released source is the preserved
implementation used during this audit and its empirical outputs reproduce the
archived benchmark components, but a contemporaneous A script hash cannot be
retroactively attested. The release manifest hashes its present source bytes.

## Release serialization

The HOME inference/statistical artifacts retain their original bytes. Git CSV
release copies use LF line endings to pass whitespace checks; all parsed rows
match the source artifacts exactly. Source and release hashes are distinct in
export provenance and the release manifest. Original CRLF publication copies
are additionally archived at HOME eval/contribution-release-original-crlf-v1.tar.gz.
Bootstrap byte-identity claims compare original HOME tables to original HOME
replays, not normalized Git copies. Frozen assignment hashes identify the HOME
source CSV; the Git copy has LF line endings and its own manifest hash.
