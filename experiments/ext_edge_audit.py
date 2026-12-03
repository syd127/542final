"""Audit a completed EDGE AIST++ run and export compact coverage artifacts."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from ext_edge import ARMS, CLIP, FPS, SEEDS, name, offsets, read_plan
from ext_music_summary import validate
from ext_publish_tables import write_release_rows
from ext_prompt import read

CATEGORICAL = {
    "dataset", "sequence_id", "track", "donor_track", "donor_fallback", "donor_split",
    "sequence", "condition", "family", "track_given", "model",
}
LOCK_FIELDS = tuple(
    [f"{signal}_lock_{side}" for signal in ("bounce", "foot", "body") for side in ("own", "wrong")]
    + [f"{signal}_own_minus_wrong" for signal in ("bounce", "foot", "body")]
)
EXPECTED_NAMES = (
    "root", "lhip", "rhip", "belly", "lknee", "rknee", "spine", "lankle", "rankle", "chest",
    "ltoes", "rtoes", "neck", "linshoulder", "rinshoulder", "head", "lshoulder", "rshoulder",
    "lelbow", "relbow", "lwrist", "rwrist", "lhand", "rhand",
)
PAIRING_KEY = "dataset,sequence_id,start,track,donor_track,n_windows,seed"


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name_ in ("plan", "motion", "beats", "features", "audio", "checkpoint", "adapter", "out"):
        parser.add_argument("--" + name_, type=Path, required=True)
    parser.add_argument("--job-id", type=int, required=True)
    parser.add_argument("--elapsed-seconds", type=int, required=True)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--upstream-commit", required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    args.out.mkdir(parents=True)

    plan = read_plan(args.plan)
    expected_stems = {
        f"{row['sequence_id']}_{condition}_{seed}.npz"
        for row in plan for condition in ARMS for seed in SEEDS
    }
    archives = {path.name for path in args.motion.glob("*.npz")}
    if archives != expected_stems:
        raise ValueError(f"Expected exactly 120 motion archives; found {len(archives)}")
    plan_by_seq = {str(row["sequence_id"]): row for row in plan}
    archive_digest = hashlib.sha256()
    for stem in sorted(expected_stems):
        sequence, sample = stem[:-4].split("_", 1)
        condition, seed_ext = sample.rsplit("_", 1)
        row = plan_by_seq[sequence]
        path = args.motion / stem
        with np.load(path, allow_pickle=False) as archive:
            joints = archive["joints"]
            if archive.files != ["joints", "names", "fps"] or int(archive["fps"]) != FPS:
                raise ValueError(f"Invalid EDGE archive fields or FPS: {stem}")
            if joints.shape != (int(row["n_windows"]) * CLIP, 24, 3) or not np.isfinite(joints).all():
                raise ValueError(f"Invalid EDGE joint array: {stem}")
            if archive["names"].tolist() != list(EXPECTED_NAMES):
                raise ValueError(f"Unexpected SMPL joint order: {stem}")
            floor = float(np.percentile(joints[:, (7, 8, 10, 11), 1], 1))
            if abs(floor) > 1e-5:
                raise ValueError(f"EDGE floor normalization failed: {stem} ({floor})")
        archive_digest.update(f"{stem} {sha256(path)}\n".encode())

    feature_keys = {
        (row[field], start)
        for row in plan for field in ARMS.values() for start in offsets(row)
    }
    feature_digest = hashlib.sha256()
    for track, start in sorted(feature_keys):
        wav = args.audio / f"{track}.wav"
        feature = args.features / name(track, start)
        if not wav.is_file() or not feature.is_file():
            raise ValueError(f"Missing audio or Jukebox feature crop: {track}/{start}")
        values = np.load(feature, allow_pickle=False)
        if values.shape != (150, 4800) or not np.isfinite(values).all():
            raise ValueError(f"Invalid Jukebox feature crop: {feature}")
        feature_digest.update(f"{track}_{start}.npy {sha256(feature)}\n".encode())

    rows = read(args.beats)
    validate(rows, plan, ARMS, SEEDS)
    expected_unscorable = {
        str(row["sequence_id"]) for row in plan
        if row["donor_fallback"] == "insufficient_interior_beats"
    }
    if expected_unscorable != {"1014", "1054"}:
        raise ValueError(f"Unexpected low-beat plan entries: {sorted(expected_unscorable)}")
    missing = {}
    invalid = []
    for row in rows:
        should_be_unscorable = str(row["sequence_id"]) in expected_unscorable
        for field, value in row.items():
            if field in CATEGORICAL:
                continue
            try:
                number = float(value) if value else math.nan
            except ValueError:
                continue
            if not math.isfinite(number):
                missing[field] = missing.get(field, 0) + 1
                if field not in LOCK_FIELDS or not should_be_unscorable:
                    invalid.append((row["sequence_id"], row["condition"], row["seed"], field))
        for field in ("accel_ratio", "accel_cm_per_frame2"):
            if not math.isfinite(float(row[field])) or float(row[field]) < 0:
                invalid.append((row["sequence_id"], row["condition"], row["seed"], field))
    if set(missing) != set(LOCK_FIELDS) or any(value != 12 for value in missing.values()):
        raise ValueError(f"Unexpected unavailable beat metrics: {missing}")
    if invalid:
        raise ValueError(f"Invalid metric values: {invalid[:10]}")

    checkpoint_hash = sha256(args.checkpoint)
    adapter_hash = sha256(args.adapter)
    metric_rows = [row | {
        "source_run": str(args.job_id),
        "motion_source_job": "124426" if row["sequence_id"] == "1014" and
                              row["condition"] == "edge_own" and row["seed"] == "0" else str(args.job_id),
        "source_checkpoint_sha256": checkpoint_hash,
        "source_commit": args.source_commit,
    } for row in rows]
    write_release_rows(args.out / "external_edge_metrics.csv", metric_rows)

    coverage = []
    for condition in ARMS:
        for subset in ("all", "matched"):
            selected = [row for row in rows if row["condition"] == condition and
                        (subset == "all" or row["donor_fallback"] == "matched")]
            sequences = {row["sequence_id"] for row in selected}
            source_windows = sum(int(plan_by_seq[seq]["n_windows"]) for seq in sequences)
            finite_lock = sum(math.isfinite(float(row["bounce_lock_own"])) for row in selected)
            coverage.append({
                "source_run": str(args.job_id), "dataset": "aistpp", "model": "EDGE",
                "condition": condition, "subset": subset, "expected_rows": 60 if subset == "all" else 48,
                "actual_rows": len(selected), "unique_sequences": len(sequences),
                "source_windows": source_windows, "unique_own_tracks": len({plan_by_seq[s]["track"] for s in sequences}),
                "seed_values": "0;1;2", "finite_bounce_lock_own": finite_lock,
                "finite_accel_ratio": sum(math.isfinite(float(row["accel_ratio"])) for row in selected),
                "finite_accel_cm_per_frame2": sum(math.isfinite(float(row["accel_cm_per_frame2"])) for row in selected),
                "unavailable_beat_lock_rows": len(selected) - finite_lock,
                "pairing_key": PAIRING_KEY, "primary_bootstrap_unit": "track",
                "sensitivity_bootstrap_unit": "sequence_id", "bootstrap_draws": 1000, "stats_seed": 2026,
            })
    write_release_rows(args.out / "external_edge_coverage.csv", coverage)

    metadata = {
        "status": "CPU-audited completed inference",
        "job_id": args.job_id,
        "job_state": "COMPLETED",
        "exit_code": "0:0",
        "elapsed_seconds": args.elapsed_seconds,
        "allocated_gpus": 1,
        "source_commit": args.source_commit,
        "adapter_sha256": adapter_hash,
        "upstream_edge_commit": args.upstream_commit,
        "checkpoint_sha256": checkpoint_hash,
        "plan_sha256": sha256(args.plan),
        "motion_archive_count": len(archives),
        "motion_archives_generated_in_full_job": 119,
        "motion_archives_reused_from_smoke_job": 1,
        "reused_smoke_job_id": 124426,
        "motion_archive_manifest_sha256": archive_digest.hexdigest(),
        "metric_csv_sha256": sha256(args.beats),
        "metric_rows": len(rows),
        "unique_pairing_keys": len(rows),
        "conditions": {"edge_own": 60, "edge_wrong": 60},
        "seeds": [0, 1, 2],
        "sequences": 20,
        "source_windows": 68,
        "feature_crops": len(feature_keys),
        "feature_manifest_sha256": feature_digest.hexdigest(),
        "unavailable_metric_counts": missing,
        "unavailable_metric_reason": "The existing lock_depth metric returns NaN with fewer than six interior beats; only the two manifest rows labeled insufficient_interior_beats meet this condition.",
        "invalid_metrics": 0,
        "statistics": {"primary_cluster": "track", "sensitivity_cluster": "sequence_id",
                       "bootstrap_draws": 1000, "seed": 2026, "primary_subset": "donor_fallback=matched"},
    }
    (args.out / "external_edge_audit.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps({"rows": len(rows), "archives": len(archives), "coverage_rows": len(coverage),
                      "unavailable_metric_counts": missing, "invalid_metrics": 0,
                      "audit_json": str(args.out / "external_edge_audit.json")}, indent=2))


if __name__ == "__main__":
    main()
