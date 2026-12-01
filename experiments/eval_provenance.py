"""Audit packed artifacts and replay available fit routines without model inference."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "make_dataset")]
from dataset import WEIGHTS
from make_dataset import bridge_curve, statistics
from language import MUSIC, Windows


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def array_hash(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def counts(entries, ids):
    return dict(sorted(Counter(entries[i]["dataset"] for i in ids).items()))


def quantiles(raw, datasets):
    frequencies = Counter(datasets)
    weights = np.array([1 / frequencies[d] for d in datasets])
    quant = []
    for dial in raw.T:
        order = np.argsort(dial)
        cdf = np.cumsum(weights[order])
        quant.append(np.interp(np.linspace(0, 1, 101), cdf / cdf[-1], dial[order]))
    return np.asarray(quant)


def fit_draws(entries, curve):
    eligible = [r for r in entries if r["split"] == "train" and r["length"] >= 60]
    rng = np.random.default_rng(0)
    p = np.array([r["length"] - 59 for r in eligible], dtype=np.float64)
    datasets = np.array([r["dataset"] for r in eligible])
    for d in sorted(set(datasets)):
        mask = datasets == d
        p[mask] *= WEIGHTS[d] / p[mask].sum()
    p /= p.sum()
    drawn = Counter()
    for _ in range(1500 if curve else 20000):
        i = rng.choice(len(eligible), p=p) if curve else rng.integers(len(eligible))
        row = eligible[i]
        rng.integers(0, row["length"] - 59)
        drawn[row["dataset"]] += 1
    return dict(sorted(drawn.items()))


def compare(a, b):
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape:
        return dict(shape_match=False)
    return dict(shape_match=True, exact=bool(np.array_equal(a, b)),
                max_abs_error=float(np.max(np.abs(a-b))),
                close=bool(np.allclose(a, b, rtol=1e-6, atol=1e-8)), replay_value_sha256=array_hash(a))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True, type=Path)
    p.add_argument("--weights", type=Path, default=Path("weights"))
    p.add_argument("--logs", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    packed = args.data / "packed"
    index = json.loads((packed / "index.json").read_text())
    entries = index["sequences"]
    rot, root = (np.load(packed / file, mmap_mode="r") for file in ("rot6d.npy", "root.npy"))
    dials = np.load(packed / "dials.npz")
    datasets = np.array([entries[i]["dataset"] for i in dials["seq"]])
    splits = np.array([entries[i]["split"] for i in dials["seq"]])
    raw = dials["raw"]
    gen, prior = [torch.load(args.weights / p, map_location="cpu", weights_only=False)
                  for p in ("generator.pt", "prior.pt")]
    files = {str(path): sha(path) for path in sorted(packed.glob("*")) if path.is_file()}
    files.update({str(path): sha(path) for path in (args.weights / "generator.pt", args.weights / "prior.pt")})
    answer = dict(source_run="67022732", replay_code_commit="d7166985db1eeffa9417817bd181715f71ac326c",
                  historical_builder_commit="unverified", index_keys=sorted(index),
                  input_and_output_file_sha256=files, split_counts={}, replay={})
    for split in sorted(set(splits)):
        answer["split_counts"][split] = dict(
            sequences=counts(entries, [i for i, r in enumerate(entries) if r["split"] == split]),
            dial_and_code_rows=counts(entries, dials["seq"][splits == split]))
    answer["value_sha256"] = dict(
        normalization=hashlib.sha256(json.dumps(index["stats"], sort_keys=True).encode()).hexdigest(),
        dial_quantiles=array_hash(dials["quantiles"]),
        checkpoint_bridge=array_hash(gen["bridge_curve"]),
        packed_bridge=array_hash(np.load(packed / "bridge_curve.npy")),
        prior_audio=array_hash(np.stack(prior["audio_stats"])))
    for label, scope in (("packed_train", entries), ("packed_train_without_motorica",
                           [r for r in entries if r["dataset"] != "motorica"])):
        fit = statistics(scope, rot, root)
        train = (splits == "train") & np.isin(datasets, list({r["dataset"] for r in scope}))
        curve = bridge_curve(scope, rot, root, index["stats"])
        answer["replay"][label] = dict(
            normalization_draws=fit_draws(scope, False), bridge_draws=fit_draws(scope, True),
            normalization={k: compare(fit[k], index["stats"][k]) for k in fit},
            packed_bridge=compare(curve, np.load(packed / "bridge_curve.npy")),
            checkpoint_bridge=compare(np.minimum(curve / curve[-1], 1), gen["bridge_curve"]),
            dial_quantiles=compare(quantiles(raw[train], datasets[train]), dials["quantiles"]))
    saved_curve = np.load(packed / "bridge_curve.npy")
    answer["checkpoint_vs_packed_curve"] = compare(np.minimum(saved_curve / saved_curve[-1], 1), gen["bridge_curve"])
    music_root = args.data.parent
    MUSIC.update(aistpp=str(music_root / "audio_30fps"),
                 finedance=str(args.data / "audio/finedance"), motorica=str(args.data / "audio/motorica"))
    tag = prior["args"]["codes"]
    exclude = prior["args"]["exclude"]
    for scope, do_exclude in (("prior_config", exclude), ("no_exclusion_counterfactual", [])):
        w = Windows(str(args.data), tag, "train", exclude=do_exclude)
        picked = w.rng.choice(w.rows, min(3000, len(w.rows)), replace=False)
        valid, audio, used = [], [], set()
        for r in picked:
            e = entries[w.seq[r]]
            values = w.audio(e, int(w.start[r]))
            if values is not None:
                audio.append(values[::6])
                valid.append(w.seq[r])
                used.add(Path(MUSIC[e["dataset"]]) / f"{e['music']}.npy")
        all_audio = np.concatenate(audio)
        fit = np.stack((all_audio.mean(0), all_audio.std(0).clip(1e-3)))
        answer["replay"][scope] = dict(
            eligible=counts(entries, w.seq[w.rows]), sampled=counts(entries, w.seq[picked]),
            accepted=counts(entries, valid), audio_frames=len(all_audio),
            accepted_input_sha256=array_hash(all_audio), output=compare(fit, prior["audio_stats"]),
            files={str(path): sha(path) for path in sorted(used)})
    val = Windows(str(args.data), tag, "val", exclude=exclude, train=False)
    w = Windows(str(args.data), tag, "train", exclude=exclude)
    order = list(DataLoader(range(len(val)), batch_size=64, shuffle=True,
                                             generator=torch.Generator().manual_seed(0)))
    first = val.rows[np.concatenate(order[:prior["args"]["val_batches"]])]
    answer["prior_selector"] = dict(train_rows=counts(entries, w.seq[w.rows]),
                                    val_rows=counts(entries, val.seq[val.rows]),
                                    first_metric_first_20_batches=counts(entries, val.seq[first]),
                                    code_shape=list(w.codes.shape), code_range=[int(w.codes.min()), int(w.codes.max())],
                                    cache_row_alignment="shape and index bounds; encoding checkpoint unverified")
    answer["checkpoint_arguments"] = dict(generator=gen["args"], prior=prior["args"],
                                          generator_step=gen["step"], bridge_step=gen["bridge_step"], prior_step=prior["step"])
    answer["available_logs"] = {path.name: sha(path) for path in sorted(args.logs.glob("*.out"))}
    args.out.open("x").write(json.dumps(answer, indent=2) + "\n")
    print(f"Provenance audit written to {args.out}")


if __name__ == "__main__":
    main()
