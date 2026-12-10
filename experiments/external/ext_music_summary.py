"""Audit paired AIST++ beat and roughness effects from completed external runs."""
import argparse
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # experiments/: shared eval modules
from eval_common import write_rows
from eval_targeted_audit import average, index, number
from ext_edge import read_plan
from ext_prompt import read

KEYS = ("dataset", "sequence_id", "start", "track", "donor_track", "n_windows", "seed")
METRICS = ("bounce_lock_own", "bounce_lock_wrong", "bounce_own_minus_wrong", "foot_own_minus_wrong",
           "body_own_minus_wrong", "accel_ratio", "accel_cm_per_frame2")


def validate(rows, plan, arms, seeds):
    indexed = index(rows, (*KEYS, "condition"))
    expected = {tuple(map(str, (p["dataset"], p["sequence_id"], p["start"], p["track"], p["donor_track"],
                                p["n_windows"], seed, arm)))
                for p in plan for seed in seeds for arm in arms}
    if indexed.keys() != expected:
        raise ValueError(f"Unexpected music keys or row count for {arms}: {len(indexed)}")
    plans = {str(r["sequence_id"]): r for r in plan}
    for row in rows:
        p = plans[row["sequence_id"]]
        for field in ("track_seed", "donor_fallback", "donor_split", "donor_uses", "donor_same_label"):
            if row[field] != str(p[field]):
                raise ValueError(f"Music plan disagreement for {field}: {row['sequence_id']}")
        side = arms[row["condition"]]
        if side is not None and row["track_given"] != row[side]:
            raise ValueError(f"Incorrect conditioning audio: {row['sequence_id']}")
        for metric in ("accel_ratio", "accel_cm_per_frame2"):
            v = number(row, metric)
            if not np.isfinite(v) or v < 0:
                raise ValueError(f"Invalid roughness metric: {row['sequence_id']}")
        for signal in ("bounce", "foot", "body"):
            a, b, d = (number(row, f"{signal}_{suffix}") for suffix in ("lock_own", "lock_wrong", "own_minus_wrong"))
            np.testing.assert_allclose(a - b, d, atol=1e-12, equal_nan=True)


def effects(rows, conditions):
    own, swapped = ([r for r in rows if r["condition"] == arm] for arm in conditions)
    wrong = index(swapped, KEYS)
    # The archived statistics reader expects CSV strings. Preserve numeric zero as a finite value.
    return [r | {field: str(number(r, field) - number(wrong[tuple(r[k] for k in KEYS)], field))
                 for field in METRICS} for r in own]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("plan", "rhythmflow", "bailando", "out"):
        parser.add_argument("--" + field, type=Path, required=True)
    parser.add_argument("--edge", type=Path)
    parser.add_argument("--edge-job-id", type=int)
    args = parser.parse_args()
    if (args.edge is None) != (args.edge_job_id is None) or (args.edge_job_id is not None and args.edge_job_id < 1):
        parser.error("Pass both --edge and a positive --edge-job-id for a completed EDGE run")
    plan = read_plan(args.plan)
    spec = {
        "rhythmflow": (args.rhythmflow, {"beat_own_0.2": "track", "beat_wrong_0.2": "donor_track",
                                        "ordinary": None}, (0, 1, 2)),
        "bailando": (args.bailando, {"bailando_own": "track", "bailando_wrong": "donor_track"}, (0,)),
    }
    if args.edge:
        spec["edge"] = (args.edge, {"edge_own": "track", "edge_wrong": "donor_track"}, (0, 1, 2))
    validated = {}
    for model, (path, arms, seeds) in spec.items():
        rows = [r for r in read(path) if r["dataset"] == "aistpp" and r["condition"] in arms]
        validate(rows, plan, arms, seeds)
        if model == "bailando":
            # Repeat deterministic values solely for comparison with three paired RhythmFlow draws.
            rows = [row | {"seed": str(seed)} for row in rows for seed in (0, 1, 2)]
        validated[model] = rows

    output = []
    sources = {"rhythmflow": "2811", "bailando": "119228", "edge": str(args.edge_job_id)}
    for subset in ("matched", "all"):
        local = {m: [r for r in rows if subset == "all" or r["donor_fallback"] == "matched"]
                 for m, rows in validated.items()}
        contrasts = {m: effects(rows, tuple(spec[m][1])[:2]) for m, rows in local.items()}
        for model, rows in local.items():
            arms = tuple(spec[model][1])
            for unit in ("track", "sequence_id"):
                for metric in METRICS:
                    meta = dict(model=model, subset=subset, metric=metric, source_run=sources[model],
                                independent_seed_draws=len(spec[model][2]), stats_seed=2026, bootstrap_draws=1000)
                    for arm_index, arm in enumerate(arms):
                        selected = [r for r in rows if r["condition"] == arm
                                    and (model != "bailando" or r["seed"] == "0")]
                        output.append(meta | dict(condition=arm, comparison="absolute", reference="") |
                                      average(selected, metric, unit, KEYS))
                        if model != "rhythmflow":
                            actual = [r for r in rows if r["condition"] == arm]
                            target = tuple(spec["rhythmflow"][1])[arm_index]
                            reference = index([r for r in local["rhythmflow"] if r["condition"] == target], KEYS)
                            output.append(meta | dict(condition=arm, comparison="arm_minus_rhythmflow", reference=target) |
                                          average(actual, metric, unit, KEYS, reference))
                    actual = contrasts[model]
                    selected = [r for r in actual if model != "bailando" or r["seed"] == "0"]
                    output.append(meta | dict(condition="own_minus_swapped", comparison="within_model", reference=arms[1]) |
                                  average(selected, metric, unit, KEYS))
                    if model != "rhythmflow":
                        output.append(meta | dict(condition="own_minus_swapped", comparison="contrast_minus_rhythmflow",
                                                  reference="rhythmflow") |
                                      average(actual, metric, unit, KEYS, index(contrasts["rhythmflow"], KEYS)))
                    if model == "edge":
                        other = local["bailando"]
                        other_arms = ("bailando_own", "bailando_wrong")
                        other_contrast = index(contrasts["bailando"], KEYS)
                        for arm_index, arm in enumerate(arms):
                            actual_arm = [r for r in rows if r["condition"] == arm]
                            reference_arm = index([r for r in other if r["condition"] == other_arms[arm_index]], KEYS)
                            output.append(meta | dict(condition=arm, comparison="arm_minus_bailando",
                                                      reference=other_arms[arm_index]) |
                                          average(actual_arm, metric, unit, KEYS, reference_arm))
                        output.append(meta | dict(condition="own_minus_swapped", comparison="contrast_minus_bailando",
                                                  reference="bailando") |
                                      average(actual, metric, unit, KEYS, other_contrast))
    if args.out.exists():
        raise FileExistsError(args.out)
    write_rows(args.out, output)


if __name__ == "__main__":
    main()
