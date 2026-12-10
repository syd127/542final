"""Audit tokenizer row keys and reproduce the AIST++ comparison tables."""
import argparse
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # experiments/: shared eval modules
from eval_summary import DIALS, bootstrap, grouped_function, grouped_mean, paired_means, result, rho
from ext_prompt import read
from ext_publish_tables import write_release_rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("historical", "t2m-gpt", "motiongpt", "bailando", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    args = p.parse_args()
    reference = [r for r in read(args.historical) if r["dataset"] == "aistpp" and r["condition"] == "correct"]
    all_external = {method: read(path) for method, path in (
        ("t2m_gpt", args.t2m_gpt), ("motiongpt", args.motiongpt), ("bailando_vq", args.bailando))}
    keys = lambda rows: {(r["sequence_id"], r["start"]) for r in rows}
    reference_keys = keys(reference)
    if len(reference_keys) != 40 or len(reference) != 120 or len({r["sequence_id"] for r in reference}) != 20:
        raise ValueError("Expected 40 windows and 120 archived rows from 20 AIST++ sequences")
    for name, rows in all_external.items():
        if len(rows) != len(reference_keys) or keys(rows) != reference_keys or {r["condition"] for r in rows} != {name}:
            raise ValueError(f"Invalid or duplicate window keys for {name}")
    combined = {"rhythmflow": reference} | all_external
    summary = []
    for name, rows in combined.items():
        rng = np.random.default_rng(2026)
        for field in ("joint_cm", "accel_ratio", *(f"source_{d}" for d in DIALS), *(f"generated_{d}" for d in DIALS)):
            if not all(np.isfinite(float(r[field])) for r in rows):
                raise ValueError(f"Nonfinite {field} for {name}")
        stats = {"source_run": "67022732" if name == "rhythmflow" else "external_tokenizers",
                 "n_windows": len(reference_keys), "n_rows": len(rows), "bootstrap_unit": "sequence_id",
                 "pairing_key": "sequence_id,start", "seed": 2026, "draws": 1000,
                 "metric_space": rows[0].get("metric_space", "aistpp_24_packed"),
                 "bitrate": rows[0].get("bitrate", 12)}
        for field in ("joint_cm", "accel_ratio"):
            values = list(grouped_mean(rows, field, "sequence").values())
            lo, hi = bootstrap(values, 1000, rng)
            summary.append(result("motion", "aistpp", name, field, "sequence", np.mean(values), lo, hi, len(values)) | stats)
        for dial in DIALS:
            est, lo, hi, n = grouped_function(rows, (f"source_{dial}", f"generated_{dial}"), "sequence", rho, 1000, rng)
            summary.append(result("motion", "aistpp", name, f"rho_{dial}", "sequence", est, lo, hi, n) | stats)

    first, second = all_external["motiongpt"], all_external["t2m_gpt"]
    diffs = paired_means(first, second, "joint_cm", "sequence")
    if len(diffs) != 20:
        raise ValueError("Missing HumanML3D tokenizer sequence pairs")
    lo, hi = bootstrap(diffs, 1000, np.random.default_rng(2026))
    summary.append(result("motion", "aistpp", "motiongpt", "joint_cm_difference", "sequence", np.mean(diffs),
                          lo, hi, len(diffs), "t2m_gpt") | {"source_run": "external_tokenizers", "n_windows": 40,
                          "n_rows": 80, "bootstrap_unit": "sequence_id", "pairing_key": "sequence_id,start",
                          "seed": 2026, "draws": 1000, "metric_space": "humanml3d_22_canonical"})
    if args.out.exists():
        raise FileExistsError(args.out)
    write_release_rows(args.out, summary)


if __name__ == "__main__":
    main()
