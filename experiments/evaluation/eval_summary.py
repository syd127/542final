"""Build sequence/track bootstrap tables from the evaluation CSV files."""
import argparse
from collections import defaultdict
import csv
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr, wasserstein_distance

DIALS = ("energy", "travel", "level", "reach", "updown")
GROUPS = {
    "transfer": ("transfer_target",),
    "motion_wrong_donors": ("donor_seed",),
    "lafan": ("gap",),
    "beats": ("family",),
    "prior_bits": ("has_music", "has_previous"),
}
PRIMARY = {
    "motion": "none", "keyframes": "bridge", "beats": "ordinary", "prompt": "phi_no_text",
    "planner": "direct", "prior_bits": "text_only", "lafan": "slerp",
}
METRICS = {
    "motion": ("joint_cm", "accel_ratio", "accel_cm_per_frame2", "code_recovery",
               "reference_contact_skate_cm_s", "diversity_cm", "articulation_power_wasserstein_hz"),
    "motion_wrong_donors": ("joint_cm", "accel_ratio", "accel_cm_per_frame2", "code_recovery",
                            "reference_contact_skate_cm_s", "articulation_power_wasserstein_hz"),
    "retrieval_text_only": tuple(f"hit_{d}" for d in DIALS) + ("what_supported", "what_centroid_hit"),
    "keyframes": ("key_cm", "seam_ratio", "seam_accel_cm_per_frame2", "accel_ratio",
                  "accel_cm_per_frame2", "joint_cm", "reference_contact_skate_cm_s"),
    "sampling_diagnostics": ("equivariance_error", "joint_cm", "accel_ratio"),
    "beats": tuple(f"{s}_lock_{side}" for s in ("bounce", "foot", "body") for side in ("own", "wrong"))
             + tuple(f"{s}_own_minus_wrong" for s in ("bounce", "foot", "body"))
             + ("tempo_power_own", "tempo_power_wrong", "symmetry_own", "symmetry_wrong",
                "bas_own", "bas_wrong", "motion_beats_per_second", "audio_beats_per_second_own",
                "audio_beats_per_second_wrong", "accel_ratio", "bounce_size_ratio", "code_recovery",
                "reference_contact_skate_cm_s", "joint_cm"),
    "prompt": tuple(f"hit_{d}" for d in DIALS) + ("what_supported", "what_centroid_hit"),
    "planner": tuple(f"hit_{d}" for d in DIALS) + ("planner_fallback",),
    "dial_sweep": tuple(f"hit_{d}" for d in DIALS),
    "prior_bits": ("bits_per_action",),
    "lafan": ("l2p", "l2q"),
}


def bootstrap(values, draws, rng):
    v = np.asarray(values)
    n = len(v)
    if n < 2:
        return np.nan, np.nan
    means = v[rng.integers(0, n, (draws, n))].mean(1)
    return np.percentile(means, [2.5, 97.5])


def column(row, key):
    return float(row[key]) if row.get(key) else np.nan


def member(row, unit):
    return row["track"] if unit == "track" else row["sequence_id"]


def grouped_mean(rows, metric, unit):
    found = defaultdict(list)
    for row in rows:
        v = column(row, metric)
        if np.isfinite(v):
            found[member(row, unit)].append(v)
    return {key: float(np.mean(vals)) for key, vals in found.items()}


def paired_means(rows, baseline, metric, unit):
    def key(row, seed):
        return row["sequence_id"], row["start"], seed, row.get("expected", "")

    matches = {key(row, row["seed"]): row for row in baseline}
    deterministic = all(row["seed"] == "-1" for row in rows)
    if deterministic:
        grouped = defaultdict(list)
        for row in baseline:
            grouped[key(row, "-1")].append(column(row, metric))
        matches = {k: {metric: np.mean(v)} for k, v in grouped.items()}
    result = []
    for row in rows:
        ref = matches.get(key(row, row["seed"]), matches.get(key(row, "-1")))
        if ref is None:
            continue
        lhs, rhs = column(row, metric), column(ref, metric)
        if np.isfinite(lhs) and np.isfinite(rhs):
            result.append(row | {"difference": lhs - rhs})
    return list(grouped_mean(result, "difference", unit).values())


def rho(x, y):
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        return np.nan
    return spearmanr(x, y).statistic


def grouped_function(rows, fields, unit, function, draws, rng):
    groups = defaultdict(list)
    for row in rows:
        tup = [column(row, f) for f in fields]
        if np.isfinite(tup).all():
            groups[member(row, unit)].append(tup)
    arrays = [np.asarray(a) for a in groups.values()]
    n = len(arrays)
    if n == 0:
        return np.nan, np.nan, np.nan, 0
    value = function(*np.concatenate(arrays).T)
    if n < 2 or not np.isfinite(value):
        return value, np.nan, np.nan, n
    boot = [function(*np.concatenate([arrays[i] for i in pick]).T)
            for pick in rng.integers(0, n, (draws, n))]
    valid = [v for v in boot if np.isfinite(v)]
    lo, hi = np.percentile(valid, [2.5, 97.5]) if valid else (np.nan, np.nan)
    return value, lo, hi, n


def result(table, subset, condition, metric, unit, value, lo, hi, n, reference=""):
    return dict(table=table, subset=subset, condition=condition, metric=metric, unit=unit,
                estimate=value, ci_low=lo, ci_high=hi, n_units=n, reference=reference)


def summarize(rows, table, draws, rng):
    subsets = defaultdict(lambda: defaultdict(list))
    for row in rows:
        tags = tuple(row.get(field, "") for field in GROUPS.get(table, ()))
        subset = (row["dataset"],) + tags
        subsets[subset][row["condition"]].append(row)
        if table in ("beats", "prior_bits") and any(tags):
            overall = (row["dataset"],) if row["dataset"] != "finedance" or table != "beats" else ("finedance_all",)
            subsets[overall][row["condition"]].append(row)
            if table == "prior_bits":
                subsets[(row["dataset"], f"has_music={row['has_music']}")][row["condition"]].append(row)
    for subset, conditions in subsets.items():
        label = "/".join(subset)
        units = ("sequence", "track") if table == "beats" and subset[0] == "aistpp" else ("sequence",)
        for unit in units:
            for name, rs in conditions.items():
                for metric in METRICS.get(table, ()):
                    mapped = grouped_mean(rs, metric, unit)
                    observed = list(mapped.values())
                    if not observed:
                        continue
                    lo, hi = bootstrap(observed, draws, rng)
                    yield result(table, label, name, metric, unit, np.mean(observed), lo, hi, len(observed))
                    reference = PRIMARY.get(table)
                    if reference and name != reference and reference in conditions:
                        diffs = paired_means(rs, conditions[reference], metric, unit)
                        if diffs:
                            lo, hi = bootstrap(diffs, draws, rng)
                            yield result(table, label, name, metric, unit, np.mean(diffs), lo, hi, len(diffs), reference)
                special = []
                if table == "transfer":
                    special = [(f"rho_{d}", (f"source_{d}", f"generated_{d}"), rho) for d in DIALS]
                if table == "motion" and name in ("correct", "wrong", "none"):
                    special = [(f"wasserstein_{d}", (f"source_{d}", f"generated_{d}"),
                                wasserstein_distance) for d in DIALS]
                if table == "dial_sweep":
                    special = [(f"rho_{d}", (f"asked_{d}", f"pct_{d}"), rho) for d in DIALS]
                if table == "lafan":
                    special = [("npss", ("npss_numerator", "npss_weight"), lambda a, b: a.sum() / b.sum())]
                    for metric in ("l2p", "l2q"):
                        value, lo, hi, n = grouped_function(rs, (metric,), unit, np.mean, draws, rng)
                        if n:
                            yield result(table, label, name, metric, "window_weighted", value, lo, hi, n)
                for metric, fields, f in special:
                    value, lo, hi, n = grouped_function(rs, fields, unit, f, draws, rng)
                    if n:
                        yield result(table, label, name, metric, unit, value, lo, hi, n)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--draws", type=int, default=1000)
    p.add_argument("--out", type=Path, help="New summary path; existing files are protected")
    args = p.parse_args()
    rng = np.random.default_rng(2026)
    records = []
    for path in sorted(set(args.directory.glob("*/*.csv")) | set(args.directory.glob("*.csv"))):
        if path.parent.name.endswith("-smoke"):
            continue
        table = path.stem
        if table not in METRICS and table != "transfer":
            continue
        with path.open() as handle:
            records.extend(summarize(list(csv.DictReader(handle)), table, args.draws, rng))
    if not records:
        raise SystemExit("no recognized evaluation CSVs")
    output = args.out or args.directory / "summary.csv"
    with output.open("x", newline="") as handle:
        w = csv.DictWriter(handle, fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)
    print(f"{len(records)} results -> {output}", flush=True)


if __name__ == "__main__":
    main()
