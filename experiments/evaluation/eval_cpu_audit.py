"""Recompute named statistics from archived rows and joint arrays without inference."""
import argparse
import csv
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.stats import wasserstein_distance
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_common import write_rows
from eval_summary import bootstrap
from dataset import Clips, Store, decode
from train import BAND

RUN = "67022732"
DIALS = ("energy", "travel", "level", "reach", "updown")
SIGNALS = ("bounce", "foot", "body")


def read(path):
    with path.open() as handle:
        return list(csv.DictReader(handle))


def value(row, field):
    v = row.get(field)
    return float(v) if v else np.nan


def effect(rows, method, comparison, signal, unit, crossover=False):
    """Use exactly matched examples and aggregate repeated seeds within clusters."""
    def key(r):
        return tuple(r[k] for k in ("sequence_id", "start", "seed", "track", "donor_track", "n_windows"))
    a, b = ({key(r): r for r in rows if r["condition"] == name} for name in (method, comparison))
    if any(len(pool) != sum(r["condition"] == name for r in rows)
           for name, pool in ((method, a), (comparison, b))):
        raise ValueError("Duplicate music pairing keys")
    grouped = defaultdict(list)
    valid = set()
    n_pairs = 0
    field = signal + ("_own_minus_wrong" if crossover else "_lock_own")
    if signal in ("accel_ratio", "accel_cm_per_frame2", "code_recovery"):
        field = signal
    for k in sorted(a.keys() & b.keys()):
        ar, br = a[k], b[k]
        av, bv = value(ar, field), value(br, field)
        if np.isfinite(av) and np.isfinite(bv):
            grouped[ar[unit]].append(av - bv)
            valid.add(ar["sequence_id"])
            n_pairs += 1
    means = [np.mean(v) for v in grouped.values()]
    lo, hi = bootstrap(means, 1000, np.random.default_rng(2026))
    return dict(metric=field, estimate=float(np.mean(means)) if means else np.nan, ci_low=lo, ci_high=hi,
                n_units=len(means), n_sequences=len(valid), n_pairs=n_pairs, bootstrap_unit=unit,
                source_run=RUN, pairing_key="sequence_id,start,seed,track,donor_track,n_windows",
                condition=method, reference=comparison)


def music_effects(rows):
    for dataset in sorted({r["dataset"] for r in rows}):
        population = [r for r in rows if r["dataset"] == dataset]
        strata = {"all": population}
        if dataset == "finedance":
            strata.update({f: [r for r in population if r["family"] == f]
                           for f in sorted({r["family"] for r in population})})
        for family, subset in strata.items():
            unit = "track" if dataset == "aistpp" else "sequence_id"
            for a in (.1, .2, .3):
                method = f"beat_own_{a:g}"
                for other in (f"beat_wrong_{a:g}", "ordinary"):
                    for signal in (*SIGNALS, "accel_ratio", "accel_cm_per_frame2", "code_recovery"):
                        for cross in ((False, True) if signal in SIGNALS else (False,)):
                            yield effect(subset, method, other, signal, unit, cross) | dict(
                                dataset=dataset, family=family, mix=a)


def split_tables(source, out, store):
    old = read(source / "summary.csv")
    sizes = {path.stem: len(read(path)) for path in sorted(source.glob("*/*.csv"))
             if not path.parent.name.endswith("-smoke")}
    groups = defaultdict(list)
    for row in old:
        group = row["table"]
        if group == "keyframes":
            group = "keyframe_main" if row["condition"] in ("bridge", "slerp") else "keyframe_diagnostic"
        if row["condition"] == "retrieval":
            row["condition"] = "retrieval_gt_dial"
        if row["reference"] == "retrieval":
            row["reference"] = "retrieval_gt_dial"
        row.update(source_run=RUN, bootstrap_unit="sequence_id" if row["unit"] == "window_weighted" else row["unit"],
                   pairing_key=("sequence_id,start,seed,expected" if row["reference"] else
                                "sequence_id,start" if row["table"] in ("transfer", "motion", "lafan") else ""))
        groups[group].append(row)
    write_rows(out / "keyframe_main.csv", groups.pop("keyframe_main"))
    write_rows(out / "keyframe_diagnostic.csv", groups.pop("keyframe_diagnostic"))
    write_rows(out / "retained_summary.csv", [r for rs in groups.values() for r in rs])
    prompt = [r | {"condition": "retrieval_gt_dial", "source_run": RUN}
              for r in read(source / "prompt/prompt.csv") if r["condition"] == "retrieval"]
    write_rows(out / "retrieval_gt_dial.csv", prompt)
    donors = []
    motion = read(source / "motion/motion.csv")
    for dataset in sorted({r["dataset"] for r in motion}):
        rows = [r for r in motion if r["dataset"] == dataset and r["condition"] == "wrong" and r["seed"] == "0"]
        used = Counter(r["donor_sequence_id"] for r in rows)
        donors.append(dict(source_run=RUN, dataset=dataset, n_windows=len(rows), unique_donors=len(used),
                           pairing_key="sequence_id,start", bootstrap_unit="none",
                           max_reuse=max(used.values()), repeat_fraction=1-len(used)/len(rows),
                           same_label=sum(store.seqs[int(r["sequence_id"])]["label"] ==
                                          store.seqs[int(r["donor_sequence_id"])]["label"] for r in rows),
                           same_track=sum(bool(r["track"]) and r["track"] ==
                                          store.seqs[int(r["donor_sequence_id"])]["music"] for r in rows)))
    write_rows(out / "historical_donor_audit.csv", donors)
    return sizes


def ground_roughness(store, keys):
    clips = Clips(store, "test", train=False, per_dataset=0)
    clips.fixed = keys
    stats = {k: torch.as_tensor(v) for k, v in store.stats.items()}
    result = {}
    for i, key in enumerate(keys):
        item = clips[i]
        j = decode(item["x"][None], stats, item["offsets"][None], item["parents"][None])[0]
        acc = j.diff(n=2, dim=0).norm(dim=-1)[:, item["jmask"].bool()]
        result[key] = float(acc.mean() * 100)
    return result


def distribution(source, packed, store):
    raw = np.load(packed / "dials.npz")
    seq = raw["seq"]
    entries = store.seqs
    chosen = np.array([e["split"] == "train" and e["dataset"] != "motorica" for e in entries])[seq]
    datasets = np.array([e["dataset"] for e in entries])[seq]
    motion = [r for r in read(source / "motion/motion.csv") if r["condition"] in ("correct", "wrong", "none")]
    ground = ground_roughness(store, sorted({(int(r["sequence_id"]), int(r["start"])) for r in motion}))
    diversity = [r for r in read(source / "motion/motion.csv") if r["condition"].endswith("_diversity")]
    scopes = []
    for ds in sorted(set(datasets)):
        in_dataset = chosen & (datasets == ds)
        spread = np.subtract(*np.percentile(raw["raw"][in_dataset if in_dataset.any() else chosen],
                                             [75, 25], axis=0))
        scale_scope = ds + "_train" if in_dataset.any() else "pooled_train_excluding_motorica"
        subset = [r for r in motion if r["dataset"] == ds]
        real_values = [ground[(int(r["sequence_id"]), int(r["start"]))] for r in subset
                       if r["condition"] == "correct" and r["seed"] == "0"]
        for condition in ("correct", "wrong", "none"):
            rows = [r for r in subset if r["condition"] == condition]
            n = len({r["sequence_id"] for r in rows})
            info = dict(source_run=RUN, dataset=ds, condition=condition, n_sequences=n, n_rows=len(rows),
                        pairing_key="sequence_id,start,seed", bootstrap_unit="sequence_id")
            fields = [(f"wasserstein_{d}_train_iqr", f"generated_{d}", f"source_{d}", max(float(s), 1e-8), scale_scope)
                      for d, s in zip(DIALS, spread)]
            fields.append(("wasserstein_acceleration_gt_median", "accel_cm_per_frame2", None,
                           max(float(np.median(real_values)), 1e-8), "same_dataset_test_reference_median"))
            for metric, x, y, scale, norm in fields:
                by_seq = defaultdict(list)
                for r in rows:
                    ref = value(r, y) if y else ground[(int(r["sequence_id"]), int(r["start"]))]
                    by_seq[r["sequence_id"]].append((value(r, x), ref))
                arrays = [np.asarray(m) for m in by_seq.values()]
                def distance(a):
                    xx, yy = np.concatenate(a).T
                    return wasserstein_distance(xx, yy) / scale
                boot = [distance([arrays[i] for i in pick]) for pick in
                        np.random.default_rng(2026).integers(0, n, (1000, n))]
                lo, hi = np.quantile(boot, [.025, .975])
                scopes.append(info | dict(metric=metric, normalization=norm, scale=scale,
                                          estimate=distance(arrays), ci_low=lo, ci_high=hi))
            grouped = defaultdict(list)
            for row in diversity:
                if row["dataset"] == ds and row["condition"] == condition + "_diversity":
                    grouped[row["sequence_id"]].append(value(row, "diversity_cm"))
            means = [np.mean(v) for v in grouped.values()]
            lo, hi = bootstrap(means, 1000, np.random.default_rng(2026))
            scopes.append(info | dict(metric="diversity_cm", normalization="native_centimeters", scale=1.,
                                      estimate=np.mean(means), ci_low=lo, ci_high=hi,
                                      n_rows=sum(map(len, grouped.values()))))
    return scopes


def spectrum(joints):
    # Remove translation and mean pose, then compare normalized articulation power.
    j = joints[:, 1:] - joints[:, :1]
    j = (j - j.mean(axis=0)) * np.hanning(len(j))[:, None, None]
    p = np.abs(np.fft.rfft(j, axis=0)) ** 2
    p = p.sum(axis=(1, 2))[1:]
    if p.sum() == 0:
        raise ValueError("Cannot normalize a zero-power spectrum")
    return p / p.sum()


def preview_spectra(source):
    for real in sorted((source / "beats").glob("preview_*_real.npz")):
        dataset = real.stem.split("_")[1]
        with np.load(real) as r:
            ref = spectrum(r["joints"])
            start, seq, fps = (int(r[k]) for k in ("start", "sequence_id", "fps"))
        for variant in ("ordinary", "beat_own_0.2", "beat_wrong_0.2"):
            path = real.with_name(f"preview_{dataset}_{variant}.npz")
            with np.load(path) as p:
                if (int(p["start"]), int(p["sequence_id"]), int(p["fps"])) != (start, seq, fps):
                    raise ValueError(f"Preview pairing mismatch: {path}")
                got = spectrum(p["joints"])
            freq = np.arange(1, len(ref) + 1) * fps / (2 * len(ref))
            yield dict(source_run=RUN, dataset=dataset, condition=variant, sequence_id=seq,
                       start=start, n_sequences=1, n_rows=1, pairing_key="sequence_id,start,seed=0",
                       bootstrap_unit="none", normalization="unit_power_within_native_skeleton",
                       metric="articulation_power_wasserstein_hz",
                       estimate=wasserstein_distance(freq, freq, ref, got),
                       ci_low="", ci_high="", reference_file=real.name, output_file=path.name)


def seam_tables(source, out, store):
    rows = read(source / "motion/keyframes.csv")
    keys = sorted({(int(r["sequence_id"]), int(r["start"])) for r in rows})
    clips = Clips(store, "test", train=False, per_dataset=0)
    clips.fixed = keys
    stats = {k: torch.as_tensor(v) for k, v in store.stats.items()}
    denominators = {}
    for i, key in enumerate(keys):
        sample = clips[i]
        j = decode(sample["x"][None], stats, sample["offsets"][None], sample["parents"][None])[0]
        acc = j.diff(n=2, dim=0).norm(dim=-1)[:, sample["jmask"].bool()]
        # Seam band matches the two observed frames at each end of the archived run.
        centers = torch.arange(1, len(j) - 1)
        seam = (centers <= 1 + BAND) | (centers >= len(j) - 2 - BAND)
        denominators[key] = (float(acc.sum()), acc.numel(), float(acc[seam].sum()), acc[seam].numel())
    results, groups, closure = [], defaultdict(list), []
    for row in rows:
        key = int(row["sequence_id"]), int(row["start"])
        total, n, seam, n_seam = denominators[key]
        predicted = value(row, "accel_ratio") * max(total, 1e-8) * 100 / n
        stored = value(row, "accel_cm_per_frame2")
        closure.append(abs(predicted - stored))
        absolute = value(row, "seam_ratio") * max(seam, 1e-8) * 100 / n_seam
        family = "main" if row["condition"] in ("bridge", "slerp") else "diagnostic"
        results.append(row | dict(source_run=RUN, seam_accel_estimate_cm_per_frame2=absolute,
                                  keyframe_table=family, reference_seam_accel_cm_per_frame2=100 * seam / n_seam,
                                  whole_clip_closure_error=abs(predicted - stored),
                                  bootstrap_unit="sequence_id", pairing_key="sequence_id,start,seed"))
        fields = ("key_cm", "seam_ratio", "accel_cm_per_frame2")
        for metric, measure in [(m, value(row, m)) for m in fields] + [
                ("seam_accel_estimate_cm_per_frame2", absolute)]:
            groups[family, row["dataset"], row["condition"], metric, row["sequence_id"]].append(measure)
    summary = defaultdict(list)
    samples = Counter()
    for (family, ds, method, metric, _), vals in groups.items():
        key = family, ds, method, metric
        summary[key].append(np.mean(vals))
        samples[key] += len(vals)
    records = []
    for (family, ds, method, metric), vals in sorted(summary.items()):
        lo, hi = bootstrap(vals, 1000, np.random.default_rng(2026))
        records.append(dict(source_run=RUN, table=family, dataset=ds, condition=method, metric=metric,
                            estimate=np.mean(vals), ci_low=lo, ci_high=hi,
                            n_rows=samples[family, ds, method, metric], n_units=len(vals),
                            pairing_key="sequence_id,start,seed", bootstrap_unit="sequence_id"))
    write_rows(out / "keyframe_seam_rows.csv", results)
    write_rows(out / "keyframe_roughness_summary.csv", records)
    (out / "numeric_check.json").write_text(json.dumps(
        dict(source_run=RUN, n_rows=len(results), mean_whole_clip_closure_error=float(np.mean(closure)),
             max_whole_clip_closure_error=max(closure),
             derivation="original seam ratio times CPU-reconstructed reference seam mean"), indent=2) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("--data", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--seam-only", action="store_true")
    args = p.parse_args()
    if args.source.resolve().name != RUN:
        p.error("Expected the archived run 67022732 as the source")
    args.out.mkdir(parents=True, exist_ok=False)
    store = Store(args.data)
    if args.seam_only:
        seam_tables(args.source, args.out, store)
        return
    counts = split_tables(args.source, args.out, store)
    write_rows(args.out / "music_paired_effects.csv", list(music_effects(read(args.source / "beats/beats.csv"))))
    write_rows(args.out / "handcrafted_distribution.csv", distribution(args.source, args.data / "packed", store))
    write_rows(args.out / "preview_spectral.csv", list(preview_spectra(args.source)))
    files = [p for folder in ("motion", "prompt", "beats", "prompt-smoke")
             for p in (args.source / folder).iterdir() if p.is_file()]
    files += [p for p in args.source.iterdir() if p.is_file()]
    files += sorted((args.source / "beats/previews").glob("*"))
    def sha(path):
        with path.open("rb") as handle:
            return hashlib.file_digest(handle, "sha256").hexdigest()
    manifest = dict(source_run=RUN, source_path=str(args.source.resolve()), csv_row_counts=counts,
                    source_sha256={str(p.relative_to(args.source)): sha(p) for p in sorted(files)},
                    bootstrap_seed=2026, bootstrap_draws=1000,
                    unavailable=["learned-feature FID/FMD", "test-wide spectra: generated trajectories absent",
                                 "absolute seam acceleration: original keyframe CSV stores seam ratios only"])
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Audit tables written to {args.out}")


if __name__ == "__main__":
    main()
