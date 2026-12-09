"""Independently audit C point estimates and verify saved bootstrap replays."""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path


FIELDS = ("sequence_id", "family", "condition", "shift", "seed")
CONFIGURATIONS = (("primary-matched", "unwrapped_suffix", "matched"),
                  ("primary-all", "unwrapped_suffix", "all"),
                  ("segments-matched", "both_segments", "matched"),
                  ("segments-all", "both_segments", "all"))


def read(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    residuals = defaultdict(list)
    for row in read(args.run / "full-v1/temporal_residuals.csv"):
        key = tuple(row[k] for k in FIELDS) + (row["support"], row["feature_scope"])
        value = float(row["equivariance_error"])
        if math.isfinite(value):
            residuals[key].append(value)
    raw = read(args.run / "full-v1/temporal_metrics.csv")
    checked, maximum, replays = 0, 0., {}
    for label, scoring_support, subset in CONFIGURATIONS:
        directory = args.run / f"statistics-{label}-v1"
        replay = args.run / f"statistics-{label}-replay-v1"
        for path in directory.glob("*.csv"):
            if path.read_bytes() != (replay / path.name).read_bytes():
                raise ValueError(f"Bootstrap replay differs: {path}")
            replays[label + "/" + path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        rows = [r for r in raw if r["scoring_support"] == scoring_support
                and (subset == "all" or r["donor_fallback"] == "matched")]
        def get(row, metric, support, scope):
            if metric != "equivariance_error":
                return float(row[metric])
            values = residuals[tuple(row[k] for k in FIELDS) + (support, scope)]
            return sum(values) / len(values) if values else math.nan
        for name in ("temporal_aggregate.csv", "temporal_paired.csv"):
            for result in read(directory / name):
                selected = [r for r in rows if all(r[k] == result[k]
                            for k in ("family", "condition", "shift"))]
                references = {(r["sequence_id"], r["seed"]): r for r in rows
                              if r["family"] == result["family"] and r["condition"] == "coupled"
                              and r["shift"] == result["shift"]}
                groups = defaultdict(list)
                for row in selected:
                    value = get(row, result["metric"], result["support"], result["feature_scope"])
                    if name == "temporal_paired.csv":
                        reference = references[(row["sequence_id"], row["seed"])]
                        value -= get(reference, result["metric"], result["support"], result["feature_scope"])
                    if math.isfinite(value):
                        groups[row[result["bootstrap_unit"]]].append(value)
                estimate = sum(sum(v)/len(v) for v in groups.values())/len(groups) if groups else math.nan
                expected = float(result["estimate" if name == "temporal_aggregate.csv" else "paired_difference"])
                if math.isnan(expected):
                    if not math.isnan(estimate):
                        raise ValueError("A missing estimate became finite")
                else:
                    error = abs(estimate - expected)
                    if not math.isfinite(error) or error > 1e-12:
                        raise ValueError(f"Independent point estimate mismatch: {result}")
                    maximum = max(error, maximum)
                if len(groups) != int(result["n_units"]):
                    raise ValueError("Independent finite-cluster count mismatch")
                checked += 1
    output = dict(status="passed", independently_reproduced_point_estimates=checked,
                  max_absolute_difference=maximum, source="raw temporal metrics and residual rows",
                  bootstrap_draws=1000, bootstrap_seed=2026, byte_identical_replays=replays)
    args.out.write_text(json.dumps(output, indent=2) + "\n")
    print(f"Verified {checked} estimates and {len(replays)} replay tables; max difference {maximum}")


if __name__ == "__main__":
    main()
