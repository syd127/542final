"""Export boundary-safe temporal metrics and descriptive cluster statistics."""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import shutil


def read(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    run = args.base / "contribution-temporal-boundary-v2"
    sources = []
    def copy(source, name):
        target = args.out / name
        shutil.copy2(source, target)
        if target.suffix == ".csv":
            target.write_bytes(target.read_bytes().replace(b"\r\n", b"\n"))
        sources.append(dict(source=str(source), release=name,
                            source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                            release_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
                            bytes=target.stat().st_size))
    for label in ("primary-matched", "primary-all", "segments-matched", "segments-all"):
        for path in sorted((run / f"statistics-{label}-v1").glob("*.csv")):
            copy(path, label + "_" + path.name)
    for name in ("cpu-score-replay-audit-v1.json", "bootstrap-replay-v1.json", "plan.json"):
        copy(run / name, name)
    for name in ("metadata.json", "independent_validation.json", "temporal_metrics.csv"):
        copy(run / "full-v1" / name, name)
    copy(args.base / "contribution-gpu-accounting-final-v1/gpu_accounting.csv", "gpu_accounting.csv")
    copy(args.base / "contribution-gpu-accounting-final-v1/summary.json", "gpu_accounting_summary.json")
    groups = defaultdict(list)
    fields = ("sequence_id", "family", "condition", "shift", "seed", "support", "feature_scope")
    for row in read(run / "full-v1/temporal_residuals.csv"):
        groups[tuple(row[k] for k in fields)].append(float(row["equivariance_error"]))
    rows = [dict(zip(fields, key)) | dict(equivariance_error=sum(values)/len(values),
             n_windows=len(values), source_run="contribution-temporal-shift-v1",
             bootstrap_unit="sequence_id", interpretation="valid residuals reused; no music metrics")
            for key, values in groups.items()]
    with (args.out / "residual_sequence_seed_means.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (args.out / "provenance.json").write_text(json.dumps(dict(
        source_run=str(run), sources=sources,
        residual_reduction="Arithmetic mean within sequence/seed/control/support/feature scope; raw rows remain in HOME",
        primary_population="matched donor subset; 16 sequences, eight tracks; per-metric finite denominators vary",
        beat_association="Unavailable after boundary exclusion: two sequences, one track",
        excluded="Raw joints, audio, model weights, environments and Slurm logs"), indent=2)+"\n")


if __name__ == "__main__":
    main()
