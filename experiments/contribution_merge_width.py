"""Audit and merge completed gap shards without changing source artifacts."""
import argparse
import csv
import json
from pathlib import Path

from eval_common import digest, write_rows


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
    rows, diversity, sources = [], [], []
    expected_hash = digest(args.run / "plan/noise_width_assignment.csv")
    for gap in (5, 15, 30, 45):
        source = args.run / f"gap{gap}-null-v1"
        meta = json.loads((source / "metadata.json").read_text())
        if (meta["assignment_sha256"] != expected_hash or meta["executed_gaps"] != [gap]
                or meta["nfe"] != 5 or not meta["latent_action_condition"].startswith("null_action")):
            raise ValueError(f"Protocol mismatch in {source}")
        metric_file, diversity_file = source / "noise_width_metrics.csv", source / "noise_width_diversity.csv"
        found, found_div = read(metric_file), read(diversity_file)
        if len(found) != 26784 or len(found_div) != 8928:
            raise ValueError(f"Incomplete shard {gap}: {len(found)} metrics, {len(found_div)} diversity")
        if any(int(r["gap"]) != gap for r in found + found_div):
            raise ValueError(f"Unexpected gap rows in shard {gap}")
        rows.extend(found)
        diversity.extend(found_div)
        sources.append(dict(gap=gap, metric_sha256=digest(metric_file),
                            diversity_sha256=digest(diversity_file), metadata=meta))
    keys = [(r["sequence_id"], r["start"], r["gap"], r["method"], r["seed"]) for r in rows]
    if len(keys) != len(set(keys)):
        raise ValueError("Duplicate merged metric keys")
    assignment = read(args.run / "plan/noise_width_assignment.csv")
    expected = {(r["sequence_id"], r["start"], r["gap"], r["method"], r["seed"]) for r in assignment}
    if set(keys) != expected:
        raise ValueError("Merged results do not match frozen assignments")
    args.out.mkdir(parents=True)
    write_rows(args.out / "noise_width_metrics.csv", rows)
    write_rows(args.out / "noise_width_diversity.csv", diversity)
    (args.out / "merge_provenance.json").write_text(json.dumps(
        dict(metric_rows=len(rows), diversity_rows=len(diversity),
             frozen_assignment_sha256=expected_hash, sources=sources), indent=2) + "\n")
    print(f"Merged and audited {len(rows)} metrics, {len(diversity)} diversity rows")


if __name__ == "__main__":
    main()
