"""Validate temporal controls and compute sequence/track-clustered intervals."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

GROUP = ("family", "condition", "shift")
MUSIC = ("bounce_own_minus_wrong", "foot_own_minus_wrong", "body_own_minus_wrong",
         "accel_ratio", "accel_cm_per_frame2")


def read(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def write(path, rows):
    if not rows:
        raise ValueError(f"No rows for {path}")
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)


def cluster(values, unit, draws, rng):
    buckets = defaultdict(list)
    for row, value in values:
        if np.isfinite(value):
            buckets[row[unit]].append(value)
    means = np.asarray([np.mean(v) for v in buckets.values()])
    if not len(means):
        return np.nan, np.nan, np.nan, 0, 0
    if len(means) < 2:
        return float(means.mean()), np.nan, np.nan, len(means), sum(map(len, buckets.values()))
    picks = rng.integers(0, len(means), (draws, len(means)))
    lo, hi = np.percentile(means[picks].mean(1), [2.5, 97.5])
    return float(means.mean()), lo, hi, len(means), sum(map(len, buckets.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--scoring-support", choices=("unwrapped_suffix", "both_segments"), default="unwrapped_suffix")
    parser.add_argument("--subset", choices=("matched", "all"), default="matched")
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    metadata = json.loads((args.run / "metadata.json").read_text())
    metrics, residuals = read(args.run / "temporal_metrics.csv"), read(args.run / "temporal_residuals.csv")
    if len(metrics) != metadata["expected_metric_rows"] or len(residuals) != metadata["expected_residual_rows"]:
        raise ValueError("Incomplete temporal output counts")
    if metadata.get("boundary_protocol"):
        all_keys = [tuple(r[k] for k in ("sequence_id", "family", "condition", "shift", "seed", "scoring_support"))
                    for r in metrics]
        if len(all_keys) != len(set(all_keys)):
            raise ValueError("Duplicate boundary scoring keys")
        metrics = [r for r in metrics if r["scoring_support"] == args.scoring_support]
    key_fields = ("sequence_id", "family", "condition", "shift", "seed")
    metric_keys = [tuple(r[k] for k in key_fields) for r in metrics]
    residual_keys = [tuple(r[k] for k in (*key_fields, "start", "support", "feature_scope")) for r in residuals]
    if len(metric_keys) != len(set(metric_keys)) or len(residual_keys) != len(set(residual_keys)):
        raise ValueError("Duplicate temporal pairing keys")
    grouped_errors = defaultdict(list)
    for row in residuals:
        group = tuple(row[k] for k in key_fields) + (row["support"], row["feature_scope"])
        error, denominator = float(row["equivariance_error"]), float(row["denominator"])
        if denominator <= 1e-8 and np.isfinite(error):
            raise ValueError("A degenerate denominator produced a finite residual")
        grouped_errors[group].append(error)
    # One per-sequence/seed/control observation, averaging its windows.
    joined = []
    for row in metrics:
        for support, scope in ((u, f) for u in ("circular_all", "nonwrapped_interior") for f in ("all_rotations", "articulation_rotations")):
            group = tuple(row[k] for k in key_fields) + (support, scope)
            if group not in grouped_errors:
                raise ValueError("Missing matching temporal residual")
            values = np.asarray(grouped_errors[group])
            if len(values) != int(row["n_windows"]):
                raise ValueError("Residual window count mismatch")
            finite = values[np.isfinite(values)]
            joined.append(row | dict(support=support, feature_scope=scope, valid_residual_windows=len(finite),
                                     equivariance_error=float(finite.mean()) if len(finite) else np.nan))
    if args.subset == "matched":
        joined = [r for r in joined if r["donor_fallback"] == "matched"]
    if not joined:
        raise ValueError("No eligible rows in requested subset")
    rng = np.random.default_rng(2026)
    aggregate, paired = [], []
    for group in sorted({tuple(r[k] for k in GROUP) + (r["support"], r["feature_scope"]) for r in joined}):
        selected = [r for r in joined if tuple(r[k] for k in GROUP) + (r["support"], r["feature_scope"]) == group]
        labels = dict(zip((*GROUP, "support", "feature_scope"), group))
        for unit in ("sequence_id", "track"):
            for field in (*MUSIC, "equivariance_error"):
                estimate, lo, hi, count, valid = cluster([(r, float(r[field])) for r in selected], unit, 1000, rng)
                aggregate.append(labels | dict(metric=field, estimate=estimate, ci_low=lo, ci_high=hi,
                                               n_units=count, n_rows=len(selected), n_valid_rows=valid,
                                               bootstrap_unit=unit, bootstrap_draws=1000, bootstrap_seed=2026,
                                               source_run=metadata["source_run"], subset=args.subset, scoring_support=args.scoring_support if metadata.get("boundary_protocol") else "whole_clip_diagnostic"))
        if group[1] == "position_aligned":
            baseline = {(r["sequence_id"], r["seed"]): r for r in joined
                        if r["family"] == group[0] and r["condition"] == "coupled"
                        and r["shift"] == group[2] and r["support"] == group[3] and r["feature_scope"] == group[4]}
            for unit in ("sequence_id", "track"):
                for field in (*MUSIC, "equivariance_error"):
                    differences = [(r, float(r[field]) - float(baseline[(r["sequence_id"], r["seed"])][field]))
                                   for r in selected]
                    estimate, lo, hi, count, valid = cluster(differences, unit, 1000, rng)
                    paired.append(labels | dict(reference="coupled", metric=field, paired_difference=estimate,
                                                ci_low=lo, ci_high=hi, n_units=count, n_valid_pairs=valid,
                                                pairing_key="sequence_id,seed,family,shift,support",
                                                bootstrap_unit=unit, bootstrap_draws=1000, bootstrap_seed=2026,
                                                source_run=metadata["source_run"], subset=args.subset, scoring_support=args.scoring_support if metadata.get("boundary_protocol") else "whole_clip_diagnostic"))
    association = []
    targets = [r for r in joined if r["family"] == "beat_own_0.2"
               and r["condition"] == "coupled" and r["support"] == "nonwrapped_interior"
               and r["feature_scope"] == "articulation_rotations"]
    by_seq = defaultdict(list)
    for row in targets:
        pair = [float(row["equivariance_error"]), float(row["bounce_own_minus_wrong"])]
        if np.isfinite(pair).all():
            by_seq[(row["sequence_id"], row["track"])].append(pair)
    points = [(key, np.mean(values, axis=0)) for key, values in by_seq.items()]
    for unit_index, unit in ((0, "sequence_id"), (1, "track")):
        buckets = defaultdict(list)
        for key, values in points:
            buckets[key[unit_index]].append(values)
        arrays = list(buckets.values())
        values = np.asarray([v for array in arrays for v in array])
        def rho(v):
            return float(spearmanr(v[:, 0], v[:, 1]).statistic) if len(v) > 2 and np.ptp(v[:, 0]) and np.ptp(v[:, 1]) else np.nan
        value = rho(values) if len(values) else np.nan
        boot = []
        if len(arrays) > 1:
            for pick in rng.integers(0, len(arrays), (1000, len(arrays))):
                boot.append(rho(np.asarray([v for i in pick for v in arrays[i]])))
        valid = np.asarray(boot)[np.isfinite(boot)]
        lo, hi = np.percentile(valid, [2.5, 97.5]) if len(valid) else (np.nan, np.nan)
        association.append(dict(metric="spearman_error_vs_bounce_specificity", estimate=value,
                                ci_low=lo, ci_high=hi, n_sequences=len(points), n_units=len(arrays),
                                bootstrap_unit=unit, valid_bootstraps=len(valid),
                                interpretation="exploratory association; not causal",
                                bootstrap_draws=1000, bootstrap_seed=2026,
                                pairing_key="sequence_id; mean across shifts and seeds",
                                feature_scope="articulation_rotations", support="nonwrapped_interior",
                                source_run=metadata["source_run"], subset=args.subset, scoring_support=args.scoring_support if metadata.get("boundary_protocol") else "whole_clip_diagnostic"))
    args.out.mkdir(parents=True)
    write(args.out / "temporal_aggregate.csv", aggregate)
    write(args.out / "temporal_paired.csv", paired)
    write(args.out / "temporal_association.csv", association)
    if points:
        write(args.out / "temporal_sequence_points.csv", [
            dict(sequence_id=key[0], track=key[1], mean_equivariance_error=float(value[0]),
                 mean_bounce_specificity=float(value[1]), source_run=metadata["source_run"],
                 subset=args.subset, feature_scope="articulation_rotations",
                 support="nonwrapped_interior", bootstrap_unit="sequence_id",
                 n_seed_shift_rows=len(by_seq[key]))
            for key, value in points])
    (args.out / "validation.json").write_text(json.dumps(dict(
        metric_rows=len(metrics), residual_rows=len(residuals),
        missing_residual_ratios=sum(not np.isfinite(float(r["equivariance_error"])) for r in residuals),
        scope="smoke diagnostic only" if metadata["smoke"] else "full fixed-checkpoint sensitivity",
        bootstrap_draws=1000, bootstrap_seed=2026, multiple_comparison_adjustment=False), indent=2) + "\n")


if __name__ == "__main__":
    main()
