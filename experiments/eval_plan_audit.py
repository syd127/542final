"""Validate frozen plans and write a source-linked assignment manifest."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path


def load(path):
    with path.open() as handle:
        return list(csv.DictReader(handle))


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("bundle", type=Path)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--packed-index", type=Path, required=True)
    args = p.parse_args()
    files = {"retrieval": "retrieval_plan/retrieval_plan.csv", "motion": "donor_plan/motion_donor_plan.csv",
             "beats": "music_plan/beat_plan.csv"}
    plans = {name: load(args.bundle / rel) for name, rel in files.items()}
    pairs = {(r["sequence_id"], r["start"], r["seed"]) for r in plans["retrieval"]}
    source_rows = load(args.source / "prompt/prompt.csv")
    expected = {(r["sequence_id"], r["start"], str(seed)) for r in source_rows if r["condition"] == "real"
                for seed in (0, 1, 2)}
    if len(plans["retrieval"]) != 417 or pairs != expected:
        raise ValueError("Retrieval plan does not match archived windows and seeds")
    entries = json.loads(args.packed_index.read_text())["sequences"]
    if any(entries[int(r["donor_sequence_id"])]["split"] != "train" or
           entries[int(r["donor_sequence_id"])]["dataset"] == "motorica" for r in plans["retrieval"]):
        raise ValueError("Retrieval plan has an ineligible donor")
    groups = defaultdict(list)
    for row in plans["motion"]:
        if (row["sequence_id"] == row["donor_sequence_id"] or
                (row["transfer_target"] and row["target_sequence_id"] in
                 (row["sequence_id"], row["donor_sequence_id"]))):
            raise ValueError("An action or target assignment has a sequence collision")
        groups["motion", row["dataset"], row["transfer_target"], row["donor_seed"]].append(row)
    eligible_tracks = {(e["dataset"], e["music"]) for e in entries if e["split"] == "test"}
    for row in plans["beats"]:
        if row["track"] == row["donor_track"] or (row["dataset"], row["donor_track"]) not in eligible_tracks:
            raise ValueError("A beat plan has an ineligible donor track")
        groups["beats", row["dataset"], "", row["track_seed"]].append(row)
    counts = []
    for (plan, dataset, target, seed), rows in sorted(groups.items()):
        key = "donor_track" if plan == "beats" else "donor_sequence_id"
        uses = Counter(row[key] for row in rows)
        counts.append(dict(source_run="67022732", plan=plan, dataset=dataset, transfer_target=target,
                           assignment_seed=seed, n_rows=len(rows), unique_donors=len(uses),
                           max_reuse=max(uses.values()), repeat_fraction=1-len(uses)/len(rows),
                           same_label=sum(int(r["donor_same_label"]) for r in rows),
                           same_track=sum(int(r["donor_same_track"]) for r in rows),
                           fallback_counts=dict(Counter(r["donor_fallback"] for r in rows)),
                           pairing_key="sequence_id,start,seed,track,donor_track,n_windows" if plan == "beats"
                           else "sequence_id,start,seed,donor_seed",
                           bootstrap_unit="track" if plan == "beats" and dataset == "aistpp" else "sequence_id"))
    output = dict(source_run="67022732", source_prompt_sha256=digest(args.source / "prompt/prompt.csv"),
                  packed_index_sha256=digest(args.packed_index),
                  plan_counts={k: len(v) for k, v in plans.items()},
                  plan_sha256={name: digest(args.bundle / rel) for name, rel in files.items()},
                  retrieval=dict(pairing_key="sequence_id,start,seed", bootstrap_unit="sequence_id",
                                 rules=dict(Counter(r["match_rule"] for r in plans["retrieval"]))),
                  donor_reuse=counts)
    with (args.bundle / "plans_manifest.json").open("x") as handle:
        handle.write(json.dumps(output, indent=2) + "\n")
    print("Validated all retrieval, action donor, transfer target, and audio assignment plans")


if __name__ == "__main__":
    main()
