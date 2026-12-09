"""Export compact audited contribution tables; never copy raw motion or weights."""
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


def write(path, rows):
    if path.exists():
        raise FileExistsError(path)
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def copy(source, target, provenance):
    if target.exists():
        raise FileExistsError(target)
    shutil.copy2(source, target)
    if target.suffix == ".csv":
        target.write_bytes(target.read_bytes().replace(b"\r\n", b"\n"))
    with source.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    provenance.append(dict(source=str(source),release=str(target),bytes=target.stat().st_size,source_sha256=digest,
                           release_sha256=hashlib.sha256(target.read_bytes()).hexdigest()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    provenance = []
    a = args.base / "contribution-noise-width-v1"
    b = args.base / "contribution-prompt-seams-v2"
    for name in ("noise_width_aggregate.csv", "noise_width_paired.csv"):
        copy(a / "statistics-v1" / name, args.out / name, provenance)
    for name in ("prompt_seam_aggregate.csv", "prompt_seam_paired.csv",
                 "prompt_seam_by_skeleton.csv", "prompt_seam_paired_by_skeleton.csv"):
        copy(b / "statistics-v1" / name, args.out / name, provenance)
    for name in ("code_statistics.csv", "code_frequencies.csv", "within_motorica_correct_geometry.json"):
        copy(args.base / "contribution-code-statistics-v2" / name,args.out / name,provenance)
    copy(b / "plan/prompt_seam_assignment.csv",args.out / "prompt_assignment.csv",provenance)
    for name in ("audit-all-gaps-v1.json","independent-statistical-audit-v1.json","bootstrap-replay-v1.json"):
        copy(a / name,args.out / ("width_" + name),provenance)
    for name in ("independent-trajectory-audit-v1.json","independent-statistics-audit-v1.json"):
        copy(b / name,args.out / ("prompt_" + name),provenance)
    metrics = read(a / "merged-v1/noise_width_metrics.csv")
    diversity = read(a / "merged-v1/noise_width_diversity.csv")
    groups = defaultdict(list)
    for row in metrics:
        groups[(row["gap"],row["method"],row["sequence_id"])].append(row)
    div = defaultdict(list)
    for row in diversity:
        div[(row["gap"],row["method"],row["sequence_id"])].append(float(row["diversity_cm"]))
    fields = ("l2p","l2q","position_error_cm","articulation_power_wasserstein_hz",
              "landing_cm","seam_accel_cm_per_frame2","whole_accel_cm_per_frame2")
    result=[]
    for key, rows in groups.items():
        result.append(dict(zip(("gap","method","sequence_id"),key)) | dict(
            source_run="contribution-noise-width-v1",n_seed_window_rows=len(rows),
            **{field:sum(float(r[field]) for r in rows)/len(rows) for field in fields},
            npss_numerator_sum=sum(float(r["npss_numerator"]) for r in rows),
            npss_weight_sum=sum(float(r["npss_weight"]) for r in rows),
            diversity_cm=sum(div[key])/len(div[key]),bootstrap_unit="sequence_id"))
    write(args.out / "noise_width_sequence_statistics.csv", result)
    summary = read(b / "rotation-full-v1/prompt_seam_summary.csv")
    omit = {"planner_captions","checkpoint_sha256","prior_sha256"}
    write(args.out / "prompt_summary_metrics.csv",
          [{k:v for k,v in r.items() if k not in omit} for r in summary])
    captions = read(b / "rotation-full-v1/prompt_seam_captions.csv")
    write(args.out / "prompt_planner_captions.csv",[{k:v for k,v in r.items() if k!="planner_raw"} for r in captions])
    copy(b / "rotation-full-v1/prompt_seam_actions.csv",args.out / "prompt_action_ids.csv",provenance)
    (args.out / "export_provenance.json").write_text(json.dumps(dict(
        source_run_paths=dict(width=str(a),prompt=str(b)),copied_files=provenance,
        derived_tables="Cluster sufficient statistics and compact prompt rows derived without rounding",
        excluded="datasets, checkpoints, raw motion/audio, environments, caches and Slurm logs"),indent=2)+"\n")
    print(f"Exported compact verified A/B and descriptive cache tables to {args.out}")


if __name__ == "__main__":
    main()
