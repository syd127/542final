"""Validate and summarize the targeted evaluation without loading a model."""
import argparse
from collections import Counter, defaultdict
import csv
from fractions import Fraction
from hashlib import file_digest
from itertools import product
import json
from math import fsum
from pathlib import Path

import numpy as np
from scipy.stats import rankdata, spearmanr

WINDOW = ("dataset", "sequence_id", "start")
PAIR = (*WINDOW, "seed")
DONOR = (*PAIR, "donor_seed")
CROSS = (*PAIR, "transfer_target")
AUDIO = (*PAIR, "track", "donor_track", "n_windows")
DIALS = ("energy", "travel", "level", "reach", "updown")
SPECTRUM = "articulation_power_wasserstein_hz"
MOTION = ("joint_cm", "code_recovery", SPECTRUM, "accel_cm_per_frame2", "accel_ratio",
          "reference_contact_skate_cm_s")
BEATS = ("bounce_lock_own", "foot_lock_own", "body_lock_own", "bounce_own_minus_wrong",
         "foot_own_minus_wrong", "body_own_minus_wrong", "bas_own", "accel_ratio",
         "accel_cm_per_frame2", "joint_cm", "code_recovery")
MIXES = ("0.1", "0.2", "0.3")
DRAWS = 1000
BOOT_SEED = 2026
GENERATOR_SHA = "ae8034cc69bb68a8d421f268b9b573c8fcb7b45a24f8b4fab8327afa3be95445"
PRIOR_SHA = "63e2b25707bc9e580748b0b0d139270838c0483981009a8af26a2781912d28bf"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def read(path):
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        require(len(reader.fieldnames) == len(set(reader.fieldnames)), f"Duplicate columns in {path}")
        rows = list(reader)
    require(all(None not in row and all(v is not None for v in row.values()) for row in rows),
            f"Malformed CSV rows in {path}")
    return rows


def key(row, fields):
    return tuple(row[field] for field in fields)


def index(rows, fields):
    result = {key(row, fields): row for row in rows}
    require(len(result) == len(rows), f"Duplicate keys for {fields}")
    return result


def exact(actual, expected, name):
    require(actual.keys() == expected.keys(),
            f"{name}: {len(actual.keys() - expected.keys())} extra keys, "
            f"{len(expected.keys() - actual.keys())} missing keys")


def check_fields(actual, expected, fields):
    for k, row in actual.items():
        require(key(row, fields) == key(expected[k], fields), f"Unexpected assignment for {k}: {fields}")


def number(row, metric):
    return float(row.get(metric) or "nan")


def arms(rows):
    result = defaultdict(list)
    for row in rows:
        result[row["condition"]].append(row)
    return result


def check_inputs(root, paths):
    frozen = json.loads((root / "plans_manifest.json").read_text())
    digests = {name: digest(path) for name, path in paths.items()}
    for name, frozen_name in (("retrieval_plan", "retrieval"), ("donor_plan", "motion"), ("beat_plan", "beats")):
        require(digests[name] == frozen["plan_sha256"][frozen_name], f"Changed frozen {name}")
    require(digests["historical_prompt"] == frozen["source_prompt_sha256"], "Changed archived prompt")
    preflight = {
        "retrieval": {"seeds": [0, 1, 2], "batch_size": 8, "codes": "bridge_loo", "prior_step": 10000,
                      "prior_sha256": PRIOR_SHA, "retrieval_source_sha256": digests["historical_prompt"]},
        "motion": {"seeds": [0, 1, 2], "batch_size": 16, "windows": 2, "donor_seeds": [101, 202, 303],
                   "spectral": True, "skip_sampling_diagnostics": True},
        "transfer": {"seeds": [0], "batch_size": 16, "windows": 2, "donor_seeds": [101, 202, 303]},
        "beats": {"seeds": [0, 1, 2], "windows": 5, "track_seed": 404, "mix": [0.1, 0.2, 0.3]},
    }
    for name, config in preflight.items():
        path = paths[name].parent / "metadata.json"
        meta = json.loads(path.read_text())
        expected = config | {"device": "cuda", "steps": 5, "split": "test", "generator_step": 254000,
                             "bridge_step": 100000, "checkpoint_sha256": GENERATOR_SHA,
                             "excluded": ["motorica"]}
        for field, value in expected.items():
            require(meta.get(field) == value, f"{name}: unexpected metadata for {field}")
        digests[f"{name}_metadata"] = digest(path)
    return digests


def validate(root, old):
    paths = {
        "retrieval": "retrieval/retrieval_text_only.csv",
        "motion": "motion/motion.csv",
        "wrong": "motion/motion_wrong_donors.csv",
        "transfer": "transfer/transfer.csv",
        "beats": "bpm_matched_beats/beats.csv",
        "retrieval_plan": "retrieval_plan/retrieval_plan.csv",
        "donor_plan": "donor_plan/motion_donor_plan.csv",
        "beat_plan": "music_plan/beat_plan.csv",
    }
    paths = {name: root / rel for name, rel in paths.items()} | {"historical_prompt": old / "prompt/prompt.csv"}
    digests = check_inputs(root, paths)
    data = {name: read(path) for name, path in paths.items()}
    counts = {"retrieval": 417, "motion": 2780, "wrong": 2502, "transfer": 2702,
              "beats": 1250, "retrieval_plan": 417, "donor_plan": 1992, "beat_plan": 50}
    for name, count in counts.items():
        require(len(data[name]) == count, f"{name}: expected {count} rows")
    retrieval = index(data["retrieval"], PAIR)
    require({r["condition"] for r in retrieval.values()} == {"retrieval_text_only"}, "Unexpected retrieval arm")
    donors = ("donor_sequence_id", "donor_start", "donor_split")
    plan = index(data["retrieval_plan"], PAIR)
    exact(retrieval, plan, "Retrieval")
    check_fields(retrieval, plan, (*donors, "caption", "match_rule", "donor_row"))
    historical = arms(data["historical_prompt"])
    for condition in ("phi_text", "phi_no_text", "oracle", "retrieval"):
        baseline = index(historical[condition], PAIR)
        exact(retrieval, baseline, condition)
        check_fields(retrieval, baseline, ("caption", "expected", "track"))
        asked = [f"asked_{dial}" for dial in DIALS]
        check_fields(retrieval, baseline, asked)
    for row in retrieval.values():
        for dial in DIALS:
            hit = row.get(f"hit_{dial}", "")
            require(hit in ("0", "1") if row.get(f"asked_{dial}") else hit == "",
                    f"Invalid hit result for {dial}")
            require(np.isfinite(number(row, f"raw_{dial}")), f"Invalid dial {dial}")
        require(row["donor_split"] == "train" and row["caption"] == row["expected"], "Invalid retrieval input")

    action_fields = (*donors, "donor_same_track", "donor_same_label", "donor_uses", "donor_fallback")
    action = [r for r in data["donor_plan"] if not r["transfer_target"]]
    expected = {key(r, DONOR): r for a, seed in product(action, ("0", "1", "2")) for r in [a | {"seed": seed}]}
    wrong = index(data["wrong"], DONOR)
    exact(wrong, expected, "Wrong motion")
    check_fields(wrong, expected, action_fields)
    require({r["condition"] for r in wrong.values()} == {"wrong"}, "Unexpected wrong action arm")
    motion = arms(data["motion"])
    expected = {key(r, PAIR): r for r in expected.values()}
    for condition in ("correct", "none"):
        exact(index(motion[condition], PAIR), expected, condition)
        exact(index(motion[f"{condition}_diversity"], PAIR),
              {k: v for k, v in expected.items() if v["seed"] != "0"}, f"{condition}_diversity")
    require(set(motion) == {"correct", "none", "correct_diversity", "none_diversity"}, "Unexpected motion arm")

    transfer_plan = [r for r in data["donor_plan"] if r["transfer_target"]]
    transfer = arms(data["transfer"])
    require(set(transfer) == {"correct", "none", "wrong", "same_body", "naive_retarget"}, "Unexpected transfer arm")
    for condition, rows in transfer.items():
        cols = (*CROSS, "donor_seed") if condition == "wrong" else CROSS
        seed = "-1" if condition == "naive_retarget" else "0"
        expected = {key(r, cols): r for p in transfer_plan for r in [p | {"seed": seed}]}
        actual = index(rows, cols)
        exact(actual, expected, condition)
        if condition == "same_body":
            require(all(r["sequence_id"] == r["target_sequence_id"] and r["start"] == r["target_start"]
                        and r["dataset"] == r["target_dataset"] for r in rows), "Invalid same-body target")
        else:
            check_fields(actual, expected, ("target_start", "target_sequence_id"))
            require(all(r["target_dataset"] == r["transfer_target"] and r["sequence_id"] != r["target_sequence_id"]
                        for r in rows), "Invalid cross-skeleton target")
        if condition == "wrong":
            check_fields(actual, expected, action_fields)
            require(all(r["target_sequence_id"] != r["donor_sequence_id"] for r in rows),
                    "Target and donor collide")
    refs = index(transfer["correct"], CROSS)
    for condition, rows in transfer.items():
        for r in rows:
            ref = refs[key(r | {"seed": "0"}, CROSS)]
            source_dials = tuple(f"source_{dial}" for dial in DIALS)
            require(key(r, source_dials) == key(ref, source_dials), "Mismatched transfer source dials")
        for dial in DIALS:
            require(all(np.isfinite(number(r, f"generated_{dial}")) for r in rows), f"Invalid transfer {dial}")

    beats = arms(data["beats"])
    generated = ["ordinary", *(f"beat_{side}_{mix}" for side, mix in product(("own", "wrong"), MIXES))]
    controls = {"real": "-1", "real_phase_shift_wrong": "-1", "retime_own": "0", "retime_wrong": "0"}
    require(set(beats) == set(generated) | controls.keys(), "Unexpected music arm")
    for condition, rows in beats.items():
        seeds = ("0", "1", "2") if condition in generated else (controls[condition],)
        expected = {key(r, AUDIO): r for p, seed in product(data["beat_plan"], seeds) for r in [p | {"seed": seed}]}
        actual = index(rows, AUDIO)
        exact(actual, expected, condition)
        check_fields(actual, expected, ("track_seed", "donor_fallback", "own_plan_bpm", "donor_plan_bpm",
                                        "own_plan_beats", "donor_plan_beats", "donor_uses",
                                        "donor_same_track", "donor_same_label", "donor_split"))
        for row in rows:
            require(row["track"] != row["donor_track"], "Music track collision")
            expected_track = row["track"] if condition.startswith(("beat_own", "retime_own")) else (
                row["donor_track"] if "wrong" in condition else "")
            require(row["track_given"] == expected_track, f"Wrong conditioning track for {condition}")
            mix = float(condition.rsplit("_", 1)[-1]) if condition.startswith("beat_") else 0.0
            require(float(row["mix"]) == mix, f"Wrong mixing coefficient for {condition}")

    metrics = {
        "correct": MOTION, "none": MOTION, "correct_diversity": ("diversity_cm",),
        "none_diversity": ("diversity_cm",), "wrong": MOTION,
    }
    missing = {}
    for source, selections in (("motion", motion | {"wrong": data["wrong"]}), ("beats", beats)):
        for condition, rows in selections.items():
            for metric in metrics[condition] if source == "motion" else BEATS:
                require(all(metric in row and row[metric] for row in rows), f"Missing column value for {metric}")
                values = np.array([number(row, metric) for row in rows])
                optional = any(x in metric for x in ("skate", "lock", "minus_wrong", "bas", "wasserstein"))
                require(not np.isinf(values).any() and (optional or np.isfinite(values).all()),
                        f"Invalid values in {source}/{condition}/{metric}")
                valid = values[np.isfinite(values)]
                if metric not in BEATS[:6]:
                    require((valid >= 0).all(), f"Negative {metric}")
                if metric in ("code_recovery", "bas_own"):
                    require((valid <= 1).all(), f"Out-of-range {metric}")
                n_missing = int(np.isnan(values).sum())
                if n_missing:
                    missing[f"{source}/{condition}/{metric}"] = n_missing
    manifest = {"row_counts": counts, "missing_metric_counts": missing, "draws": DRAWS,
                "bootstrap_seed": BOOT_SEED, "source_artifact_sha256": digests}
    return data, manifest


def interval(draws):
    valid = np.asarray(draws)[np.isfinite(draws)]
    if len(valid) <= 1:
        return np.nan, np.nan
    bounds = np.quantile(valid, [.025, .975])
    ordered = sorted(valid)
    for q, bound in zip((Fraction(1, 40), Fraction(39, 40)), bounds):
        offset = q * (len(valid) - 1)
        left = int(offset)
        independent = ordered[left] + float(offset - left) * (ordered[min(left + 1, len(valid) - 1)] - ordered[left])
        np.testing.assert_allclose(bound, independent, atol=1e-12)
    return tuple(bounds)


def average(rows, metric, unit, fields, other=None):
    a = index(rows, fields)
    if other is not None:
        exact(a, other, "Paired mean")
    grouped = defaultdict(list)
    effective_sequences = set()
    for k, row in sorted(a.items()):
        value = number(row, metric)
        if other is not None:
            value -= number(other[k], metric)
        if np.isfinite(value):
            grouped[key(row, ("dataset", unit))].append(value)
            effective_sequences.add(key(row, ("dataset", "sequence_id")))
    n = len(grouped)
    means = np.array([np.mean(v) for v in grouped.values()])
    audited = np.array([fsum(v) / len(v) for v in grouped.values()])
    np.testing.assert_allclose(means, audited, atol=1e-12)
    point = float(means.mean()) if n else np.nan
    lo, hi = np.nan, np.nan
    if n:
        np.testing.assert_allclose(point, fsum(audited) / n, atol=1e-12)
    if n > 1:
        draw = np.random.default_rng(BOOT_SEED).integers(n, size=(DRAWS, n))
        sims = means[draw].mean(axis=1)
        audited_sims = np.stack([np.bincount(row, minlength=n) for row in draw]) @ audited / n
        np.testing.assert_allclose(sims, audited_sims, atol=1e-12)
        lo, hi = interval(sims)
    return dict(estimate=point, ci_low=lo, ci_high=hi, n_rows=len(a),
                n_valid=sum(map(len, grouped.values())), n_sequences=len(effective_sequences), n_units=n,
                pairing_key=",".join(fields), bootstrap_unit=unit)


def motion_statistics(data):
    conditions = arms(data["motion"]) | {"wrong": data["wrong"]}
    for dataset in sorted({r["dataset"] for r in data["motion"]}):
        local = {k: [r for r in v if r["dataset"] == dataset] for k, v in conditions.items()}
        for condition, rows in local.items():
            fields = DONOR if condition == "wrong" else PAIR
            metrics = ("diversity_cm",) if condition.endswith("_diversity") else MOTION
            for metric in metrics:
                yield dict(dataset=dataset, condition=condition, reference="", metric=metric, donor_seed="all") | average(
                    rows, metric, "sequence_id", fields)
        for metric in MOTION:
            yield dict(dataset=dataset, condition="correct", reference="none", metric=metric, donor_seed="") | average(
                local["correct"], metric, "sequence_id", PAIR, index(local["none"], PAIR))
        for method in ("correct", "none"):
            baseline = index(local[method], PAIR)
            for donor_seed in ("all", "101", "202", "303"):
                wrong = [r for r in local["wrong"] if donor_seed in ("all", r["donor_seed"])]
                matched = {key(r, DONOR): baseline[key(r, PAIR)] for r in wrong}
                for metric in MOTION:
                    yield dict(dataset=dataset, condition="wrong", reference=method, metric=metric,
                               donor_seed=donor_seed) | average(wrong, metric, "sequence_id", DONOR, matched)


def prompt_statistics(data):
    historical = arms(data["historical_prompt"])
    refs = {"phi_text": historical["phi_text"], "phi_no_text": historical["phi_no_text"], "oracle": historical["oracle"],
            "retrieval_gt_dial": historical["retrieval"]}
    for dataset in ("all", *sorted({r["dataset"] for r in data["retrieval"]})):
        retrieval = [r for r in data["retrieval"] if dataset in ("all", r["dataset"])]
        for dial in DIALS:
            metric = f"hit_{dial}"
            for method, rows in (("retrieval_text_only", data["retrieval"]), *refs.items()):
                local = [r for r in rows if dataset in ("all", r["dataset"])]
                yield dict(dataset=dataset, condition=method, reference="", metric=metric,
                           reference_run="") | average(local, metric, "sequence_id", PAIR)
                if method != "retrieval_text_only":
                    yield dict(dataset=dataset, condition="retrieval_text_only", reference=method,
                               reference_run="67022732", metric=metric) | average(
                        retrieval, metric, "sequence_id", PAIR, index(local, PAIR))


def music_statistics(data):
    conditions = arms(data["beats"])
    for dataset in sorted({r["dataset"] for r in data["beats"]}):
        populations = {"all": lambda r: True, "matched": lambda r: r["donor_fallback"] == "matched"}
        families = {r["family"] for r in data["beats"] if r["dataset"] == dataset} - {"all"}
        populations |= {f"family:{family}": lambda r, f=family: r["family"] == f for family in sorted(families)}
        for subset, accept in populations.items():
            local = {k: [r for r in v if r["dataset"] == dataset and accept(r)] for k, v in conditions.items()}
            units = ("track", "sequence_id") if dataset == "aistpp" else ("sequence_id",)
            for unit in units:
                for condition, rows in local.items():
                    for metric in BEATS:
                        yield dict(dataset=dataset, subset=subset, condition=condition, reference="",
                                   metric=metric) | average(rows, metric, unit, AUDIO)
                for mix in MIXES:
                    own = f"beat_own_{mix}"
                    for other in (f"beat_wrong_{mix}", "ordinary"):
                        baseline = index(local[other], AUDIO)
                        for metric in BEATS:
                            yield dict(dataset=dataset, subset=subset, condition=own, reference=other,
                                       metric=metric) | average(local[own], metric, unit, AUDIO, baseline)


def rank_correlations(x, y):
    a, b = rankdata(x, axis=1), rankdata(y, axis=1)
    a -= a.mean(axis=1, keepdims=True)
    b -= b.mean(axis=1, keepdims=True)
    scale = np.sqrt((a**2).sum(axis=1) * (b**2).sum(axis=1))
    return np.divide((a*b).sum(axis=1), scale, out=np.full(len(scale), np.nan), where=scale > 0)


def transfer_statistics(data):
    conditions = arms(data["transfer"])
    for src, dst in sorted({(r["dataset"], r["transfer_target"]) for r in data["transfer"]}):
        local = {c: [r for r in rows if (r["dataset"], r["transfer_target"]) == (src, dst)]
                 for c, rows in conditions.items()}
        base = index(local["correct"], WINDOW)
        windows = sorted(base)
        groups = defaultdict(list)
        for i, window in enumerate(windows):
            groups[window[1]].append(i)
        units = list(groups.values())
        n = len(units)
        resampled = np.random.default_rng(BOOT_SEED).integers(n, size=(DRAWS, n))
        checked = {c: index(local[c], WINDOW) for c in ("correct", "none", "same_body", "naive_retarget")}
        checked |= {f"wrong:{s}": index([r for r in local["wrong"] if r["donor_seed"] == s], WINDOW)
                    for s in ("101", "202", "303")}
        for c, rows in checked.items():
            exact(rows, base, c)
        for dial in DIALS:
            x = np.array([number(base[w], f"source_{dial}") for w in windows])
            require(np.isfinite(x).all(), f"Nonfinite transfer source dial {dial}")
            rho = {}
            samples = {}
            for c, pool in checked.items():
                y = np.array([number(pool[w], f"generated_{dial}") for w in windows])
                rho[c] = rank_correlations(x[None, :], y[None, :])[0]
                np.testing.assert_allclose(rho[c], spearmanr(x, y).statistic, atol=1e-12, equal_nan=True)
                simulations = np.empty(DRAWS)
                if len({len(unit) for unit in units}) == 1:
                    draw_indices = np.array(units)[resampled].reshape(DRAWS, -1)
                    simulations = rank_correlations(x[draw_indices], y[draw_indices])
                else:
                    for i, draw in enumerate(resampled):
                        ids = np.concatenate([units[k] for k in draw])
                        simulations[i] = rank_correlations(x[ids][None, :], y[ids][None, :])[0]
                for draw_positions in range(0, DRAWS, 37):
                    ids = np.concatenate([units[k] for k in resampled[draw_positions]])
                    np.testing.assert_allclose(simulations[draw_positions], spearmanr(x[ids], y[ids]).statistic,
                                               atol=1e-12, equal_nan=True)
                samples[c] = simulations
            wrong = [f"wrong:{seed}" for seed in ("101", "202", "303")]
            rho["wrong"] = np.mean([rho[c] for c in wrong])
            samples["wrong"] = np.mean([samples[c] for c in wrong], axis=0)
            effects = [(c, "") for c in rho] + [("correct", c) for c in ("none", "wrong", *wrong)]
            for method, ref in effects:
                point = rho[method] - (rho[ref] if ref else 0)
                draws = samples[method] - (samples[ref] if ref else 0)
                lo, hi = interval(draws) if n > 1 else (np.nan, np.nan)
                yield dict(dataset=src, transfer_target=dst, metric=f"spearman_{dial}", condition=method,
                           reference=ref, estimate=point, ci_low=lo, ci_high=hi, n_sequences=n, n_units=n,
                           n_rows=len(windows), n_valid=len(windows), n_valid_bootstraps=int(np.isfinite(draws).sum()),
                           pairing_key="dataset,transfer_target,sequence_id,start,seed,donor_seed",
                           bootstrap_unit="sequence_id")


def write(path, rows):
    rows = list(rows)
    with path.open("x", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)


def save_figure(fig, stem):
    fig.savefig(stem.with_suffix(".pdf"), metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(stem.with_suffix(".png"), dpi=300)


def figure(out, prompt, motion, music):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def errorbars(ax, rows, labels, scale=1):
        for i, row in enumerate(rows):
            value, lo, hi = (scale * row[f] for f in ("estimate", "ci_low", "ci_high"))
            color = "#1B6A81" if value >= 0 else "#B14B47"
            if np.isfinite(value):
                ax.scatter(value, i, color=color, s=21, zorder=3)
            if np.isfinite(lo) and np.isfinite(hi):
                ax.hlines(i, lo, hi, color=color, linewidth=1.4)
        ax.set_yticks(range(len(labels)), labels)
        ax.invert_yaxis()
        ax.axvline(0, color="0.65", linewidth=0.8, linestyle="--")
        ax.grid(axis="x", color="0.93")
        ax.spines[["top", "right"]].set_visible(False)

    display = {"aistpp": "AIST++", "finedance": "FineDance", "lafan1": "LaFAN1",
               "motorica": "Motorica", "100style": "100STYLE"}
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42, "svg.fonttype": "none"})
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.4), layout="constrained")
    p = [r for r in prompt if r["dataset"] == "all" and r["reference"] == "phi_text"]
    errorbars(axes[0], p, [r["metric"][4:].capitalize() for r in p], 100)
    axes[0].set(xlabel="Change in hit rate (percentage points)", title="Caption retrieval minus Phi text")
    m = [r for r in motion if r["metric"] == SPECTRUM and r["donor_seed"] == "all"
         and r["condition"] == "wrong" and r["reference"] == "correct"]
    errorbars(axes[1], m, [display[r["dataset"]] for r in m])
    axes[1].set(xlabel="Change in spectral distance (Hz)", title="Wrong actions minus correct actions")
    save_figure(fig, out / "retrieval_motion_effects")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(8.6, 5.8), layout="constrained")
    panels = (
        ("bounce_own_minus_wrong", "beat_wrong", "Own track vs. swapped track", "Change in bounce-lock specificity"),
        ("accel_cm_per_frame2", "ordinary", "Own track vs. ordinary noise", "Change in acceleration (cm/frame²)"),
    )
    for ax, (metric, reference, title, xlabel) in zip(axes, panels):
        rows = [r for r in music if r["subset"] == "matched" and r["metric"] == metric
                and r["reference"].startswith(reference)
                and r["bootstrap_unit"] == ("track" if r["dataset"] == "aistpp" else "sequence_id")]
        errorbars(ax, rows, [f"{display[r['dataset']]} · α {r['condition'].rsplit('_', 1)[1]}" for r in rows])
        ax.set(xlabel=xlabel, title=title)
    fig.suptitle("Beat specificity and motion roughness with matched music donors")
    save_figure(fig, out / "matched_music_effects")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--historical", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    data, manifest = validate(args.run, args.historical)
    source = (args.run / "job_id.txt").read_text().strip()
    tables = {f"{name}.csv": list(fn(data)) for name, fn in
              (("retrieval", prompt_statistics), ("motion", motion_statistics),
               ("transfer", transfer_statistics), ("music", music_statistics))}
    args.out.mkdir(parents=True, exist_ok=False)
    for name, rows in tables.items():
        for row in rows:
            is_historical = name == "retrieval.csv" and row["condition"] != "retrieval_text_only"
            row["source_run"] = "67022732" if is_historical else source
        write(args.out / name, rows)
    figure(args.out, tables["retrieval.csv"], tables["motion.csv"], tables["music.csv"])
    manifest["source_run"] = source
    manifest["inference_commit"] = (args.run / "source_commit.txt").read_text().strip()
    manifest["table_sha256"] = {name: digest(args.out / name) for name in tables}
    manifest["statistics_checks"] = [
        "Independent Python fsum for point estimates and cluster means",
        "Bootstrap resampling checked by independent cluster-count weighting for mean effects",
        "SciPy Spearman check for all point estimates and 28 resamples per arm and dial",
        "Independent percentile interpolation for every reported confidence interval",
    ]
    (args.out / "audit.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Validated {sum(manifest['row_counts'][k] for k in ('retrieval', 'motion', 'wrong', 'transfer', 'beats'))} "
          f"inference rows and wrote {sum(map(len, tables.values()))} audited statistics")


if __name__ == "__main__":
    main()
