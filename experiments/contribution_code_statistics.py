"""Describe existing discrete action caches without inferring checkpoint provenance."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packed", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    cache = args.packed / "codes_bridge_loo.npy"
    index = args.packed / "index.json"
    dials = args.packed / "dials.npz"
    sequences = json.loads(index.read_text())["sequences"]
    codes = np.load(cache)
    with np.load(dials) as data:
        seq = data["seq"].copy()
        starts = data["start"].copy()
    if codes.shape != (len(seq), 4) or not np.isin(codes, np.arange(64)).all():
        raise ValueError(f"Invalid code-cache shape or ID range: {codes.shape}")
    if len(set(zip(seq.tolist(), starts.tolist()))) != len(seq):
        raise ValueError("Duplicate cached sequence/start pairs")
    datasets = np.asarray([sequences[i]["dataset"] for i in seq])
    splits = np.asarray([sequences[i]["split"] for i in seq])
    rows, frequency_rows = [], []
    for dataset in sorted(set(datasets)):
        for split in sorted(set(splits)):
            use = (datasets == dataset) & (splits == split)
            values = codes[use].ravel()
            if not len(values):
                continue
            counts = np.bincount(values, minlength=64)
            p = counts[counts > 0] / counts.sum()
            entropy = float(-(p * np.log2(p)).sum())
            rows.append(dict(dataset=dataset, split=split, windows=int(use.sum()),
                             sequences=len(set(seq[use])), codes=len(values),
                             used_codes=int((counts > 0).sum()), codebook_size=64,
                             marginal_entropy_bits_per_code=entropy,
                             two_codes_per_second_times_marginal_entropy=2 * entropy,
                             nominal_payload_bits_per_second=12,
                             provenance_status="cache builder checkpoint hash unverified",
                             statistical_scope="descriptive overlapping cached windows; no population CI"))
            for code, count in enumerate(counts):
                frequency_rows.append(dict(dataset=dataset, split=split, code_id=code,
                                           count=int(count), frequency=float(count / counts.sum())))
    args.out.mkdir(parents=True, exist_ok=False)
    for name, values in (("code_statistics.csv", rows), ("code_frequencies.csv", frequency_rows)):
        with (args.out / name).open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(values[0]))
            writer.writeheader()
            writer.writerows(values)
    (args.out / "provenance.json").write_text(json.dumps(dict(
        files={str(p): sha256(p) for p in (cache, index, dials)},
        code_cache_shape=list(codes.shape), script_sha256=sha256(Path(__file__)), inference=False, training=False,
        limitations=["Cache hash verifies bytes, not its builder checkpoint.",
                     "Marginal entropy ignores temporal dependence and coding overhead.",
                     "Training caches overlap; counts are not independent samples.",
                     "Dataset predictability and skeleton independence are not established."]),
        indent=2) + "\n")
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
