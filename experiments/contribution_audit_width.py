"""Independently audit completed width shards and archived seed-zero equivalence."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

FIELDS = ("sequence_id", "start", "gap", "method", "seed")
REQUIRED = ("l2p", "l2q", "npss", "position_error_cm", "articulation_power_wasserstein_hz",
            "landing_cm", "seam_accel_cm_per_frame2", "whole_accel_cm_per_frame2")


def read(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def key(row):
    return row["sequence_id"], row["start"], int(float(row["gap"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--gaps", type=int, nargs="+", default=[5, 15, 30, 45])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    assignment_file = args.run / "plan/noise_width_assignment.csv"
    assignments = read(assignment_file)
    archive = {key(r): r for r in read(args.archive) if r["condition"] == "bridge"}
    findings = []
    for gap in args.gaps:
        file = args.run / f"gap{gap}-null-v1/noise_width_metrics.csv"
        rows = read(file)
        div = read(file.with_name("noise_width_diversity.csv"))
        keys = [tuple(r[k] for k in FIELDS) for r in rows]
        expected = {tuple(r[k] for k in FIELDS) for r in assignments if int(r["gap"]) == gap}
        if len(keys) != 26784 or len(set(keys)) != len(keys) or set(keys) != expected:
            raise ValueError(f"Invalid assignment coverage at gap {gap}")
        if len(div) != 8928:
            raise ValueError(f"Invalid diversity count at gap {gap}")
        invalid = {field: sum(not np.isfinite(float(r[field])) for r in rows) for field in REQUIRED}
        if any(invalid.values()):
            raise ValueError(f"Invalid metrics at gap {gap}: {invalid}")
        if any(float(r["landing_cm"]) != 0 or int(r["valid_joints"]) != 22 for r in rows):
            raise ValueError("Unexpected landing error or active-joint count")
        selected = [r for r in rows if r["method"] == "empirical_bridge_width" and r["seed"] == "0"]
        replay = {}
        for field in ("l2p", "l2q", "npss_numerator", "npss_weight"):
            difference = np.array([abs(float(r[field]) - float(archive[key(r)][field])) for r in selected])
            replay[field] = dict(pairs=len(difference), maximum_absolute_difference=float(difference.max()),
                                 mean_absolute_difference=float(difference.mean()))
            if not np.allclose(difference, 0, atol=1e-6, rtol=0):
                raise ValueError(f"Archived seed0 replay discrepancy at gap {gap}/{field}")
        findings.append(dict(gap=gap, rows=len(rows), diversity_rows=len(div),
                             invalid_metrics=invalid, landing_max_cm=0,
                             archive_seed0_replay=replay, sha256=digest(file)))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(dict(status="passed", source_assignment_sha256=digest(assignment_file),
                                        archived_csv_sha256=digest(args.archive), findings=findings), indent=2) + "\n")
    print(f"Audited {len(findings)} completed gaps and their archived seed0 counterparts")


if __name__ == "__main__":
    main()
