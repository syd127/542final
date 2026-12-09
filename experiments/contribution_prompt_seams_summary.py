"""Validate and bootstrap paired prompt-seam metrics by prompt cluster."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

METHODS = ("keyframe_overwrite", "rotation_crossfade", "empirical_keyframe_bridge")
METRICS = ("pose_discontinuity_cm", "velocity_discontinuity_cm_per_second",
           "seam_acceleration_cm_per_frame2", "seam_jerk_cm_per_frame3",
           "whole_clip_acceleration_cm_per_frame2", "exact_overlap_error_cm",
           "requested_attribute_hit_rate", "hit_rate_energy", "hit_rate_travel",
           "hit_rate_level", "hit_rate_reach", "hit_rate_updown")


def read(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def write(path, rows):
    if not rows:
        raise ValueError(f"Refusing to write an empty table: {path}")
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def bootstrap(values, draws, rng):
    values = np.asarray(values, dtype=np.float64)
    if len(values) < 2:
        return np.nan, np.nan
    picks = rng.integers(0, len(values), size=(draws, len(values)))
    return tuple(np.percentile(values[picks].mean(axis=1), [2.5, 97.5]))


def by_prompt(rows, method, metric):
    groups = defaultdict(list)
    for row in rows:
        if row["method"] == method:
            value = float(row[metric])
            if np.isfinite(value):
                groups[row["prompt_id"]].append(value)
    return {prompt: float(np.mean(values)) for prompt, values in groups.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--stages", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--draws", type=int, default=1000)
    parser.add_argument("--expected-prompts", type=int, default=32)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    summaries, stages = read(args.summary), read(args.stages)
    if len(summaries) != args.expected_prompts * 9 or len(stages) != args.expected_prompts * 45:
        raise ValueError(f"Unexpected prompt summary or stage row count; found {len(summaries)} and {len(stages)}")
    summary_keys = [(r["prompt_id"], r["method"], r["seed"]) for r in summaries]
    stage_keys = [(r["prompt_id"], r["stage"], r["method"], r["seed"]) for r in stages]
    if len(summary_keys) != len(set(summary_keys)) or len(stage_keys) != len(set(stage_keys)):
        raise ValueError("Duplicate prompt, stage, method, or seed pairing keys detected")
    if {r["method"] for r in summaries} != set(METHODS):
        raise ValueError("Unexpected method coverage in prompt-seam summary")
    if {r["seed"] for r in summaries} != {"0", "1", "2"}:
        raise ValueError("Prompt-seam summary must include seeds 0, 1, and 2")
    prompts = {f"prompt_{i:02d}" for i in range(args.expected_prompts)}
    expected = {(p, m, str(s)) for p in prompts for m in METHODS for s in range(3)}
    if set(summary_keys) != expected:
        raise ValueError("Incomplete prompt/method/seed coverage")
    expected_stages = {(p, str(k), m, str(s)) for p in prompts for k in range(5) for m in METHODS for s in range(3)}
    if set(stage_keys) != expected_stages:
        raise ValueError("Incomplete stage pairing coverage")
    for row in summaries:
        if int(row["output_frames"]) != 284:
            raise ValueError("Duration mismatch")
        for metric in METRICS:
            if not np.isfinite(float(row[metric])):
                raise ValueError(f"Invalid metric {metric}: {row['prompt_id']}/{row['method']}/{row['seed']}")
    rng = np.random.default_rng(args.seed)
    aggregate, effects = [], []
    reference = "empirical_keyframe_bridge"
    for metric in METRICS:
        reference_values = by_prompt(summaries, reference, metric)
        for method in METHODS:
            values = by_prompt(summaries, method, metric)
            observed = list(values.values())
            lo, hi = bootstrap(observed, args.draws, rng)
            aggregate.append(dict(source_run="contribution-prompt-seams-v1", method=method,
                                  metric=metric, estimate=float(np.mean(observed)), ci_low=lo,
                                  ci_high=hi, n_prompts=len(observed), n_prompt_seed_rows=sum(
                                      r["method"] == method for r in summaries),
                                  pairing_key="prompt_id,seed", bootstrap_unit="prompt_id",
                                  bootstrap_draws=args.draws, bootstrap_seed=args.seed))
            if method == reference:
                continue
            common = sorted(set(values) & set(reference_values))
            diffs = np.asarray([values[prompt] - reference_values[prompt] for prompt in common])
            lo, hi = bootstrap(diffs, args.draws, rng)
            effects.append(dict(source_run="contribution-prompt-seams-v1", method=method,
                                reference=reference, metric=metric,
                                paired_difference=float(diffs.mean()), ci_low=lo, ci_high=hi,
                                n_prompts=len(common), n_prompt_seed_pairs=sum(r["method"] == method for r in summaries),
                                pairing_key="prompt_id,seed", bootstrap_unit="prompt_id",
                                bootstrap_draws=args.draws, bootstrap_seed=args.seed))
    by_skeleton, paired_skeleton = [], []
    for dataset in sorted({r["dataset"] for r in summaries}):
        subset = [r for r in summaries if r["dataset"] == dataset]
        for metric in METRICS:
            ref_values = by_prompt(subset, reference, metric)
            for method in METHODS:
                values = by_prompt(subset, method, metric)
                observed = list(values.values())
                lo, hi = bootstrap(observed, args.draws, rng)
                by_skeleton.append(dict(skeleton_dataset=dataset, method=method, metric=metric,
                                        estimate=float(np.mean(observed)), ci_low=lo, ci_high=hi,
                                        n_prompts=len(observed), skeleton_bodies=1,
                                        bootstrap_unit="prompt_id", bootstrap_draws=args.draws,
                                        bootstrap_seed=args.seed, source_run="contribution-prompt-seams-v1"))
                if method == reference:
                    continue
                common = sorted(set(values) & set(ref_values))
                diffs = np.asarray([values[prompt] - ref_values[prompt] for prompt in common])
                lo, hi = bootstrap(diffs, args.draws, rng)
                paired_skeleton.append(dict(skeleton_dataset=dataset, method=method, reference=reference,
                                            metric=metric, paired_difference=float(diffs.mean()),
                                            ci_low=lo, ci_high=hi, n_prompts=len(common),
                                            n_prompt_seed_pairs=len(common) * 3, skeleton_bodies=1,
                                            pairing_key="prompt_id,seed", bootstrap_unit="prompt_id",
                                            bootstrap_draws=args.draws, bootstrap_seed=args.seed,
                                            source_run="contribution-prompt-seams-v1"))
    args.out.mkdir(parents=True, exist_ok=False)
    write(args.out / "prompt_seam_aggregate.csv", aggregate)
    write(args.out / "prompt_seam_paired.csv", effects)
    write(args.out / "prompt_seam_by_skeleton.csv", by_skeleton)
    write(args.out / "prompt_seam_paired_by_skeleton.csv", paired_skeleton)
    print(f"validated {len(summaries)} prompt-seed-method rows and {len(stages)} stage rows")


if __name__ == "__main__":
    main()
