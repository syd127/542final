"""Recompute corrected C scores exclusively from saved motion/audio arrays."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from contribution_temporal_boundary import boundary_score


def resolve(run, filename, seen=None):
    seen = set() if seen is None else seen
    if run in seen:
        raise ValueError("Cyclic cache reuse")
    seen.add(run)
    path = run / filename
    if path.is_file():
        return path
    previous = json.loads((run / "metadata.json").read_text()).get("reused_smoke_directory")
    if not previous:
        raise FileNotFoundError(filename)
    return resolve(Path(previous), filename, seen)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    with (args.run / "temporal_metrics.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    groups = {}
    for row in rows:
        groups.setdefault((row["sequence_id"], row["seed"]), []).append(row)
    maximum = 0.
    missing = 0
    for (seq, seed), selected in groups.items():
        path = resolve(args.run, f"motion_seq{seq}_seed{seed}.npz")
        with np.load(path) as data:
            for row in selected:
                shift = int(row["shift"])
                key = f"{row['family']}__{row['condition']}__{shift}"
                refs = {side: data[side + "_audio"] for side in ("own", "wrong")}
                if row["condition"] in ("phase_only", "coupled", "position_aligned"):
                    refs = {side: np.roll(array, shift, axis=1) for side, array in refs.items()}
                expected = boundary_score(data[key], np.roll(data["real_joints"], shift, axis=1),
                                          data["feet"], refs, shift, row["scoring_support"])
                for field, value in expected.items():
                    if isinstance(value, str):
                        if value != row[field]:
                            raise ValueError(f"Protocol label mismatch: {field}")
                        continue
                    observed = float(row[field])
                    if np.isnan(value):
                        if not np.isnan(observed):
                            raise ValueError("Missing metric was imputed")
                        missing += 1
                    else:
                        difference = abs(float(value) - observed)
                        maximum = max(maximum, difference)
                        if difference > 1e-8:
                            raise ValueError(f"Cache replay mismatch: {field}, {difference}")
    args.out.write_text(json.dumps(dict(status="passed",rows=len(rows),cache_archives=len(groups),
                                       max_absolute_metric_difference=maximum,
                                       missing_field_values_preserved=missing,
                                       inference=False,training=False),indent=2)+"\n")
    print(f"Recomputed all {len(rows)} corrected rows from {len(groups)} caches; max difference {maximum}")


if __name__ == "__main__":
    main()
