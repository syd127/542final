"""Audit and summarize the fixed-checkpoint noise-width sensitivity outputs."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

METHODS = ("binary_mask_albergo_style", "binary_width_interpolated_mean",
           "linear_distance_ramp", "empirical_bridge_width")
METRICS = ("l2p", "l2q", "position_error_cm", "articulation_power_wasserstein_hz",
           "npss", "landing_cm", "seam_accel_cm_per_frame2", "whole_accel_cm_per_frame2")
PAIR = ("sequence_id", "start", "gap", "seed")


def read(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def write(path, rows):
    if not rows:
        raise ValueError(f"Refusing to write an empty summary: {path}")
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(dict.fromkeys(key for row in rows for key in row)))
        writer.writeheader()
        writer.writerows(rows)


def ci(values, rng, draws):
    values = np.asarray(values, dtype=np.float64)
    if len(values) < 2:
        return np.nan, np.nan
    pick = rng.integers(0, len(values), size=(draws, len(values)))
    means = values[pick].mean(axis=1)
    return tuple(np.percentile(means, [2.5, 97.5]))


def cluster_values(rows, metric):
    grouped = defaultdict(list)
    for row in rows:
        value = float(row[metric])
        if np.isfinite(value):
            grouped[row["sequence_id"]].append(value)
    return {seq: float(np.mean(values)) for seq, values in grouped.items()}


def ratio_bootstrap(rows, rng, draws, reference=None):
    """Bootstrap complete sequence clusters, retaining reference spectral power."""
    by_seq = defaultdict(lambda: np.zeros(4 if reference else 2))
    for row in rows:
        n, d = float(row["npss_numerator"]), float(row["npss_weight"])
        values = [n, d]
        if reference is not None:
            other = reference[tuple(row[k] for k in PAIR)]
            values += [float(other["npss_numerator"]), float(other["npss_weight"])]
        if np.isfinite(values).all() and d > 0:
            by_seq[row["sequence_id"]] += values
    values = np.asarray(list(by_seq.values()))
    def statistic(totals):
        result = totals[..., 0] / totals[..., 1]
        if reference is not None:
            result = result - totals[..., 2] / totals[..., 3]
        return result
    if not len(values):
        return np.nan, np.nan, np.nan, 0
    estimate = statistic(values.sum(0))
    if len(values) < 2:
        return float(estimate), np.nan, np.nan, len(values)
    picks = rng.integers(0, len(values), (draws, len(values)))
    lo, hi = np.percentile(statistic(values[picks].sum(1)), [2.5, 97.5])
    return float(estimate), lo, hi, len(values)


def aggregate_metric(rows, metric, rng, draws):
    if metric == "npss":
        return ratio_bootstrap(rows, rng, draws)
    values = np.asarray(list(cluster_values(rows, metric).values()))
    lo, hi = ci(values, rng, draws)
    return float(np.mean(values)), lo, hi, len(values)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--diversity", type=Path, required=True)
    parser.add_argument("--assignment", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--expected-rows", type=int, default=107136)
    parser.add_argument("--draws", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    rows, diversity, assignment = read(args.metrics), read(args.diversity), read(args.assignment)
    if len(rows) != args.expected_rows:
        raise ValueError(f"Expected {args.expected_rows} metric rows, received {len(rows)}")
    expected_diversity = args.expected_rows // 3
    if len(diversity) != expected_diversity:
        raise ValueError(f"Expected {expected_diversity} diversity rows, received {len(diversity)}")
    keys = [tuple(row[key] for key in (*PAIR, "method")) for row in rows]
    if len(keys) != len(set(keys)):
        raise ValueError("Duplicate metric pairing keys detected")
    expected = {(tuple(row[key] for key in PAIR), row["method"]) for row in assignment}
    actual = {(tuple(row[key] for key in PAIR), row["method"]) for row in rows}
    if actual != expected:
        raise ValueError(f"Metric assignments mismatch: {len(expected - actual)} missing, {len(actual - expected)} extra")
    div_keys = [(r["sequence_id"], r["start"], r["gap"], r["method"]) for r in diversity]
    expected_div_keys = {(r["sequence_id"], r["start"], r["gap"], r["method"]) for r in assignment}
    if len(div_keys) != len(set(div_keys)) or set(div_keys) != expected_div_keys:
        raise ValueError("Diversity keys are duplicated, missing, or unexpected")
    hashes = {r["checkpoint_sha256"] for r in rows + diversity}
    if hashes != {"ae8034cc69bb68a8d421f268b9b573c8fcb7b45a24f8b4fab8327afa3be95445"}:
        raise ValueError("Unexpected checkpoint provenance in metric rows")
    by_variant = {(tuple(row[key] for key in PAIR), row["method"]): row for row in rows}
    invalid = {metric: 0 for metric in METRICS}
    for row in rows:
        for metric in METRICS:
            if not np.isfinite(float(row[metric])):
                invalid[metric] += 1
    rng = np.random.default_rng(args.seed)
    aggregates = []
    effects = []
    for gap in sorted({int(row["gap"]) for row in rows}):
        group = [row for row in rows if int(row["gap"]) == gap]
        for method in METHODS:
            selected = [row for row in group if row["method"] == method]
            for metric in METRICS:
                estimate, lo, hi, n = aggregate_metric(selected, metric, rng, args.draws)
                aggregates.append(dict(source_run="contribution-noise-width-v1", gap=gap,
                                       method=method, metric=metric, estimate=estimate,
                                       ci_low=lo, ci_high=hi, n_sequences=n, n_rows=len(selected),
                                       n_valid=sum(np.isfinite(float(row[metric])) for row in selected),
                                       pairing_key="sequence_id,start,gap,seed",
                                       bootstrap_unit="sequence_id", bootstrap_draws=args.draws,
                                       bootstrap_seed=args.seed))
            selected_div = [row for row in diversity if int(row["gap"]) == gap and row["method"] == method]
            values = cluster_values(selected_div, "diversity_cm")
            lo, hi = ci(list(values.values()), rng, args.draws)
            aggregates.append(dict(source_run="contribution-noise-width-v1", gap=gap,
                                   method=method, metric="diversity_cm",
                                   estimate=float(np.mean(list(values.values()))), ci_low=lo,
                                   ci_high=hi, n_sequences=len(values), n_rows=len(selected_div),
                                   n_valid=sum(np.isfinite(float(row["diversity_cm"])) for row in selected_div),
                                   pairing_key="sequence_id,start,gap; seeds=0,1,2",
                                   bootstrap_unit="sequence_id", bootstrap_draws=args.draws,
                                   bootstrap_seed=args.seed))
        reference = "empirical_bridge_width"
        for method in METHODS:
            if method == reference:
                continue
            for metric in METRICS:
                diffs = defaultdict(list)
                for row in group:
                    if row["method"] != method:
                        continue
                    key = (tuple(row[name] for name in PAIR), reference)
                    other = by_variant.get(key)
                    if (other is not None and np.isfinite(float(row[metric]))
                            and np.isfinite(float(other[metric]))):
                        diffs[row["sequence_id"]].append(float(row[metric]) - float(other[metric]))
                values = np.asarray([np.mean(v) for v in diffs.values()])
                lo, hi = ci(values, rng, args.draws)
                estimate = float(values.mean())
                if metric == "npss":
                    ref_rows = {tuple(r[k] for k in PAIR): r for r in group if r["method"] == reference}
                    estimate, lo, hi, _ = ratio_bootstrap(
                        [r for r in group if r["method"] == method], rng, args.draws, ref_rows)
                effects.append(dict(source_run="contribution-noise-width-v1", gap=gap,
                                    method=method, reference=reference, metric=metric,
                                    paired_difference=estimate, ci_low=lo, ci_high=hi,
                                    n_sequences=len(values), n_pairs=sum(map(len, diffs.values())),
                                    pairing_key="sequence_id,start,gap,seed",
                                    bootstrap_unit="sequence_id", bootstrap_draws=args.draws,
                                    bootstrap_seed=args.seed))
    for gap in sorted({int(row["gap"]) for row in diversity}):
        baseline = {(r["sequence_id"], r["start"]): r for r in diversity
                    if int(r["gap"]) == gap and r["method"] == "empirical_bridge_width"}
        for method in METHODS:
            if method == "empirical_bridge_width":
                continue
            grouped = defaultdict(list)
            for row in diversity:
                if int(row["gap"]) != gap or row["method"] != method:
                    continue
                other = baseline[(row["sequence_id"], row["start"])]
                value = float(row["diversity_cm"]) - float(other["diversity_cm"])
                if np.isfinite(value):
                    grouped[row["sequence_id"]].append(value)
            values = np.array([np.mean(v) for v in grouped.values()])
            lo, hi = ci(values, rng, args.draws)
            effects.append(dict(source_run="contribution-noise-width-v1", gap=gap,
                                method=method, reference="empirical_bridge_width",
                                metric="diversity_cm", paired_difference=float(values.mean()),
                                ci_low=lo, ci_high=hi, n_sequences=len(values),
                                n_pairs=sum(map(len, grouped.values())),
                                pairing_key="sequence_id,start,gap; matched seeds=0,1,2",
                                bootstrap_unit="sequence_id", bootstrap_draws=args.draws,
                                bootstrap_seed=args.seed))
    args.out.mkdir(parents=True, exist_ok=False)
    write(args.out / "noise_width_aggregate.csv", aggregates)
    write(args.out / "noise_width_paired.csv", effects)
    (args.out / "validation.json").write_text(__import__("json").dumps(
        dict(metric_rows=len(rows), diversity_rows=len(diversity), invalid_metric_counts=invalid,
             bootstrap_draws=args.draws, bootstrap_seed=args.seed), indent=2) + "\n")
    print(f"validated {len(rows)} metric rows and {len(diversity)} diversity rows; invalid metrics={invalid}")


if __name__ == "__main__":
    main()
