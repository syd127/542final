# Controlled temporal-shift protocol (pre-inference specification)

Status: inference complete; original whole-window music scores are diagnostic.
Boundary-safe v2 scores and audits are complete; see the addendum below.
Existing ordinary/own/swapped/mixing/EDGE/Bailando statistics remain authoritative
and will not be regenerated for new baseline tables.

Let F(e, c; p) denote the five-Euler-step generator on one fixed skeleton,
without observed keyframes, with Gaussian noise e, action codes c and learned
absolute frame embeddings p. Let R_d circularly shift the time axis by d frames.
Action codes shift by d/15 symbols. Use d in {15, 30}.

For beat conditioning, z(e,a) = sqrt(1-alpha^2)e + alpha S(a), alpha=0.2.
S is the existing sound_noise implementation: fixed seed-0 projection of the two
beat-phase channels, standardized over the selected sequence windows.

The genuine joint-conditioning equivariance residual is

    || M_d [ F(R_d z, R_(d/15)c; p) - R_d F(z,c;p) ] ||_2
    / || M_d R_d [ F(z(e',a),c;p) - F(z(e,a),c;p) ] ||_2.

Only the six normalized rotation coordinates and active joints enter this
residual, matching the historical diagnostic's feature space. Record the
unnormalized numerator and denominator as well. A zero or numerically tiny
denominator yields a missing ratio, never an artificial zero.

Report two M_d masks: all circular frames and nonwrapped interior support.
The latter excludes wrapped positions and six frames at each edge of both
the original and shifted windows. Different shifts therefore have different
support lengths, which must be reported. The normalized-coordinate residual
is a sensitivity metric, not an angular error in degrees.

## Controls

1. Ordinary-noise coupled shift: shift noise and codes together.
2. Beat noise-only intervention: shift the Gaussian component only, keeping
   beat phase and codes fixed. Label as a conditioning intervention.
3. Beat phase-only intervention: shift phase only, keeping noise and codes fixed.
   Label as a conditioning intervention.
4. Beat coupled shift: shift Gaussian noise, beat phase and codes together.
5. Position-aligned coupled control: also shift the generator's frame embedding
   by d. Use a temporary forward hook on SkeletonEmbed output and remove it in
   a finally block; do not change parameters or claim a new trained architecture.
6. Independent Gaussian reference for each conditioning family, holding the
   audio and actions fixed.

Noise-only and phase-only interventions do not test mathematical equivariance
of the entire conditional map and cannot be pooled with coupled residuals.

There are no keyframe boundaries in this test. Both action conditioning and
absolute frame positions must be disclosed. Any effect confined to circular
wraps is a boundary artifact and must not be generalized to ordinary playback.

## Existing results and additional work

Reuse the fixed AIST++ matched-track manifest from run 2811: 20 sequences,
68 windows and seeds 0,1,2. Exact manifest hash and byte-level provenance must
be checked before execution. Existing scalar beat metrics cannot supply
trajectory-level equivariance errors; regenerating a required reference
trajectory is not a new ordinary/own/swapped comparison.

If both ordinary coupled shifts and all four beat interventions are retained,
the count is 14 generated windows per source-window/seed:
4 base/independent references + 2 ordinary shifts + 8 beat interventions.
The maximum is therefore 2,856 trajectory windows, not the earlier unverified
2,244 estimate. Reduce the control set only before examining results and record
the resulting hypothesis scope.

Reuse eval_beats.score for bounce/foot/body beat specificity and
eval_common.position_metrics for acceleration. Shift beat-event references
with phase-only and coupled conditions; preserve the donor pairing and audio
timebase. Keep nonshifted references for the noise-only intervention.
Do not interpret circular shifting as an ordinary noncircular musical edit.

Use sequence-clustered paired bootstrap intervals, 1,000 draws, seed 2026,
with track-cluster sensitivity analysis. Keep all windows and seeds of a
cluster together. Report effective cluster and beat-event counts, missing
ratios and missing lock metrics. Intervals are pointwise with no multiplicity
adjustment.

Correlation between the coupled residual and beat specificity is exploratory.
It cannot establish that architectural non-equivariance causes weak musical
synchronization. The position-aligned control may help localize numerical
sensitivity but does not establish that retraining with a new embedding would
improve synchronization.

## Root-frame control added before inference

The primary residual excludes root rotation as well as root translation, because
canonical start orientation can otherwise dominate an architectural comparison.
All active-joint rotations including root remain a labeled sensitivity analysis.
Both scopes use the same generated trajectories; no extra GPU generation occurs.

This doubles residual output rows to 8,160 for the full 68-window protocol
(840 for the seven-window smoke), while the maximum 2,856 full generated windows
and 600 full sequence/control metric rows are unchanged. Association analysis
uses articulation rotations and nonwrapped support. The matched-donor subset
is primary; all assignments are a separate sensitivity analysis.


## Validated boundary correction and final limitations

The original full-v1 has 8,160 valid residual rows, covering both feature scopes
and temporal supports. Original whole-window beat/acceleration scores crossed
circular wraps and remain diagnostic. The frozen contribution-temporal-boundary-v2
plan uses the unwrapped suffix as primary and both continuous segments, filtered
separately, as sensitivity. Acceleration differences never cross the wrap. Beat
contexts retain the existing +/-10-frame margin and minimum six events. Missing
metrics remain missing. Real-motion acceleration uses identical shifted support.

A necessary corrective replay generated only 2,040 shifted controls because
original raw joints were absent, skipped 816 references, and retained the exact
8,160 valid residual rows. It saved 60 raw-array caches for future CPU-only scoring.
The 1,200 corrected metric rows (600 per support) reproduce exactly from these
caches. Four complete statistical replays match byte for byte; 2,304 independent
aggregate/paired estimates agree within 1.78e-15.

After boundary exclusions, only two sequences on one track have finite paired
beat specificity for the association under every support/subset. Correlation and
its interval are unavailable, not zero. No wrapped correlation supports final
claims. Longer continuous temporal support is future work; no threshold was relaxed.
The corrected residual/acceleration table retains 16 sequences / eight tracks
in the matched subset. The near-zero position-aligned residual is diagnostic
evidence about absolute frame embeddings, not proof that shift sensitivity causes
limited synchronization.
