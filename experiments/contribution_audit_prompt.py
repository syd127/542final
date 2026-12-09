"""Independently audit prompt metrics, available trajectories and fixed skeletons."""
import argparse
import csv
import json
from pathlib import Path
import sys
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from dataset import Store
DIALS = ("energy", "travel", "level", "reach", "updown")


def read(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def resolve(run, filename, visited=None):
    visited = set() if visited is None else visited
    if run in visited or len(visited) > 8:
        raise ValueError("Invalid reuse chain")
    visited.add(run)
    if (run / filename).is_file():
        return run / filename
    metadata = json.loads((run / "metadata.json").read_text())
    previous = metadata.get("reused_smoke_directory")
    return resolve(Path(previous), filename, visited) if previous else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    summaries = read(args.run / "prompt_seam_summary.csv")
    stages = read(args.run / "prompt_seam_stage_metrics.csv")
    if len(summaries) != 288 or len(stages) != 1440:
        raise ValueError("Incomplete prompt population")
    groups = {}
    for row in stages:
        values = json.loads(row["measured_percentiles_json"])
        targets = json.loads(row["requested_targets_json"])
        for dial in DIALS:
            value = float(values[dial])
            if not np.isfinite(value) or not 0 <= value <= 1.01:
                raise ValueError("Invalid measured percentile")
            category = int(np.searchsorted((.12, .35, .65, .88), value))
            observed = category if category < 2 else -1 if category == 2 else category - 1
            if int(row["hit_" + dial]) != int(observed == targets[dial]):
                raise ValueError("Incorrect raw hit label")
        groups.setdefault((row["prompt_id"], row["method"], row["seed"]), []).append(row)
    store = Store(args.data)
    bodies = {dataset: next(i for i, e in enumerate(store.seqs)
                           if e["dataset"] == dataset and e["split"] == "test" and e["length"] >= 60)
              for dataset in {r["dataset"] for r in summaries}}
    missing, checked, max_bone = [], [], 0.0
    discrepancies = {}
    seams = np.array([56, 60, 112, 116, 168, 172, 224, 228])
    for row in summaries:
        key = (row["prompt_id"], row["method"], row["seed"])
        found = groups[key]
        if len(found) != 5:
            raise ValueError("Incomplete prompt stages")
        hits = np.array([[int(r["hit_" + d]) for d in DIALS] for r in found])
        if not np.isclose(hits.mean(), float(row["requested_attribute_hit_rate"]), atol=1e-12):
            raise ValueError("Incorrect aggregate hit rate")
        filename = (f"preview_{row['prompt_id']}_{row['method']}.npz" if row["seed"] == "0"
                    else f"trajectory_{row['prompt_id']}_seed{row['seed']}_{row['method']}.npz")
        path = resolve(args.run, filename)
        if path is None:
            missing.append(key)
            continue
        with np.load(path) as data:
            joints, parents = data["joints"], data["parents"]
            if len(joints) != 284 or int(data["fps"]) != 30 or not np.isfinite(joints).all():
                raise ValueError(f"Invalid saved trajectory: {path}")
        seq = bodies[row["dataset"]]
        lengths = np.linalg.norm(joints[:, 1:] - joints[:, parents[1:]], axis=-1)
        target = np.linalg.norm(store.sk["offsets"][seq, 1:joints.shape[1]], axis=-1)
        bone_error = float(np.max(np.abs(lengths - target[None])))
        if bone_error > 1e-5:
            raise ValueError(f"Bone length failed: {path}, {bone_error}")
        max_bone = max(max_bone, bone_error)
        v, a, jerk = (np.diff(joints, n=i, axis=0) for i in (1, 2, 3))
        expected = dict(pose_discontinuity_cm=100 * np.linalg.norm(v[seams - 1], axis=-1).mean(),
                        velocity_discontinuity_cm_per_second=3000 * np.linalg.norm(v[seams] - v[seams - 2], axis=-1).mean(),
                        seam_acceleration_cm_per_frame2=100 * np.linalg.norm(a[seams - 1], axis=-1).mean(),
                        seam_jerk_cm_per_frame3=100 * np.linalg.norm(jerk[seams - 1], axis=-1).mean(),
                        whole_clip_acceleration_cm_per_frame2=100 * np.linalg.norm(a, axis=-1).mean())
        for field, value in expected.items():
            error = abs(float(value) - float(row[field]))
            discrepancies[field] = max(discrepancies.get(field, 0), error)
            if error > 1e-3:
                raise ValueError(f"Trajectory metric discrepancy: {field}, {error}")
        checked.append(str(path))
    if any(seed == "0" for _, _, seed in missing):
        raise ValueError("Missing required seed-zero representative preview")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(dict(status="passed",summary_rows=288,stage_rows=1440,
                                        trajectory_files_checked=len(checked),raw_trajectories_not_archived=missing,
                                        max_bone_length_error_m=max_bone,max_metric_discrepancies=discrepancies,
                                        skeleton_selector_reconstructed_from_source=bodies,
                                        limitation="Some valid original-smoke nonzero-seed trajectories were not archived; metrics remain complete"),
                                   indent=2) + "\n")
    print(f"Audited 288 summaries, 1440 stages, {len(checked)} trajectories; {len(missing)} raw files unavailable")


if __name__ == "__main__":
    main()
