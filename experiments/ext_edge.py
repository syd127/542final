"""Generate and score EDGE using the frozen AIST++ music assignments."""
import argparse
import csv
import json
import math
from pathlib import Path
import pickle
import re
import sys
from tempfile import mkdtemp

import numpy as np

FPS = 30
CLIP = 60
HORIZON = 150
HOP = 75
ARMS = {"edge_own": "track", "edge_wrong": "donor_track"}
SEEDS = (0, 1, 2)


def read_plan(path):
    with path.open(newline="") as handle:
        rows = [row for row in csv.DictReader(handle) if row["dataset"] == "aistpp"]
    for row in rows:
        if any(not re.fullmatch(r"[A-Za-z0-9]+", row[k]) for k in ARMS.values()):
            raise ValueError("Invalid AIST++ track ID")
        for k in ("sequence_id", "start", "n_windows"):
            row[k] = int(row[k])
        if row["track"] == row["donor_track"] or row["start"] < 0 or row["n_windows"] < 2:
            raise ValueError("Invalid paired audio assignment")
    if len(rows) != 20 or len({r["sequence_id"] for r in rows}) != 20 or sum(r["n_windows"] for r in rows) != 68:
        raise ValueError("Expected the 20 AIST++ sequences and 68 windows from run 2811")
    return rows


def offsets(row):
    count = 1 + max(0, math.ceil((row["n_windows"] * CLIP - HORIZON) / HOP))
    return [row["start"] + HOP * i for i in range(count)]


def name(track, start):
    return f"{track}_{start}.npy"


def features(args, plans):
    import jukemirlib

    args.features.mkdir(parents=True, exist_ok=True)
    fields = ("track",) if args.smoke else ARMS.values()
    for track, start in sorted({(r[field], frame) for r in plans for field in fields for frame in offsets(r)}):
        path = args.features / name(track, start)
        if path.exists():
            if np.load(path, allow_pickle=False).shape != (HORIZON, 4800):
                raise ValueError(f"Invalid cached Jukebox features: {path}")
            continue
        wav = args.audio / f"{track}.wav"
        audio = jukemirlib.load_audio(str(wav), offset=start/FPS, duration=HORIZON/FPS)
        expected = HORIZON * 44100 // FPS
        if not len(audio):
            raise ValueError(f"No source audio for {wav} at frame {start}")
        audio = np.pad(audio[:expected], (0, max(0, expected-len(audio))))
        values = jukemirlib.extract(audio, layers=[66], downsample_target_rate=FPS)[66]
        if values.shape != (HORIZON, 4800) or not np.isfinite(values).all():
            raise ValueError(f"Unexpected feature shape or nonfinite values: {values.shape}")
        with path.open("xb") as handle:
            np.save(handle, values, allow_pickle=False)


def generate(args, plans):
    import torch

    sys.path.insert(0, str(args.upstream.resolve()))
    from EDGE import EDGE
    from vis import smpl_joints
    args.motion.mkdir(parents=True, exist_ok=True)
    model = EDGE("jukebox", str(args.checkpoint.resolve()))
    model.eval()
    with torch.inference_mode():
        for row in plans:
            for arm, field in (("edge_own", "track"),) if args.smoke else ARMS.items():
                track = row[field]
                cond = torch.tensor(np.stack([np.load(args.features / name(track, n), allow_pickle=False)
                                              for n in offsets(row)]), device=model.accelerator.device)
                for seed in (0,) if args.smoke else SEEDS:
                    stem = f"{row['sequence_id']}_{arm}_{seed}"
                    target = args.motion / f"{stem}.npz"
                    if target.exists():
                        continue
                    torch.manual_seed(seed)
                    run = Path(mkdtemp(prefix=f"{stem}.", dir=args.motion))
                    model.diffusion.render_sample(
                        (len(cond), HORIZON, model.repr_dim), cond, model.normalizer, 0, str(run),
                        fk_out=str(run), name=[f"{stem}_slice{i}.wav" for i in range(len(cond))],
                        sound=False, mode="long", render=False,
                    )
                    files = list(run.glob("*.pkl"))
                    if len(files) != 1:
                        raise RuntimeError(f"Expected one EDGE export for {stem}")
                    with files[0].open("rb") as handle:
                        native = np.asarray(pickle.load(handle)["full_pose"])
                    # EDGE encodes Y-up AIST++ by rotating +90 degrees about X.
                    joints = native[..., [0, 2, 1]].copy()
                    joints[..., 2] *= -1
                    joints = joints[:row["n_windows"] * CLIP]
                    if joints.shape != (row["n_windows"] * CLIP, 24, 3) or not np.isfinite(joints).all():
                        raise ValueError(f"Unexpected joint output for {stem}: {joints.shape}")
                    # Match the packed AIST++ floor convention. Translation does not affect lock or acceleration.
                    joints[..., 1] -= np.percentile(joints[:, (7, 8, 10, 11), 1], 1)
                    with target.open("xb") as handle:
                        np.savez_compressed(handle, joints=joints, names=smpl_joints, fps=FPS)


def score(args, plans, arms=ARMS, seeds=SEEDS, model="EDGE"):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import torch
    from eval_beats import read_tracks, score as beat_score
    from eval_common import Clips, Store, decode, position_metrics, write_rows
    from eval_cpu_audit import effect
    from eval_summary import summarize

    audio = read_tracks(args.data.parent)["aistpp"]
    store = Store(args.data)
    clips = Clips(store, "test", train=False, per_dataset=0)
    stats = {key: torch.as_tensor(value) for key, value in store.stats.items()}
    rows = []
    for row in plans:
        seq, start, count = (row[k] for k in ("sequence_id", "start", "n_windows"))
        entry = store.seqs[seq]
        if entry["split"] != "test" or entry["dataset"] != "aistpp" or entry["music"] != row["track"]:
            raise ValueError(f"Plan targets the wrong packed sequence: {row}")
        clips.fixed = [(seq, start + n * CLIP) for n in range(count)]
        parts = [clips[i] for i in range(count)]
        batch = {k: torch.stack([part[k] for part in parts]) for k in parts[0]}
        if store.maxj != 24 or int(batch["jmask"][0].sum()) != 24:
            raise ValueError("AIST++ must use 24 SMPL joints")
        expected_parents = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19, 20, 21]
        parents = batch["parents"][0].tolist()
        if parents[1:] != expected_parents[1:]:
            raise ValueError("Packed AIST++ joint ordering does not match SMPL")
        ground = decode(batch["x"], stats, batch["offsets"], batch["parents"])
        refs = {side: audio[row[field]][start:start+count*CLIP].reshape(count, CLIP, -1)
                for side, field in (("own", "track"), ("wrong", "donor_track"))}
        for arm in arms:
            for seed in seeds:
                with np.load(args.motion / f"{seq}_{arm}_{seed}.npz", allow_pickle=False) as archive:
                    if int(archive["fps"]) != FPS:
                        raise ValueError(f"Expected a 30 fps {model} export")
                    joints = torch.as_tensor(archive["joints"], dtype=ground.dtype).reshape(count, CLIP, 24, 3)
                quality = position_metrics(joints, ground, batch)
                rows.append(row | {"sequence": entry["name"], "seed": seed, "condition": arm, "family": "all",
                                   "track_given": row[arms[arm]], "model": model}
                            | beat_score(joints, batch, refs)
                            | {k: float(np.mean(quality[k])) for k in ("accel_ratio", "accel_cm_per_frame2")})
    args.out.mkdir(parents=True, exist_ok=False)
    write_rows(args.out / "beats.csv", rows)
    summary = list(summarize(rows, "beats", 1000, np.random.default_rng(2026)))
    for subset in ("all", "matched"):
        selected = [r for r in rows if subset == "all" or r["donor_fallback"] == "matched"]
        for unit in ("track", "sequence_id"):
            for signal, crossover in (("bounce", True), ("accel_ratio", False), ("accel_cm_per_frame2", False)):
                row = effect(selected, *arms, signal, unit, crossover)
                summary.append(row | {"source_run": f"external_{model.lower()}", "subset": subset})
    write_rows(args.out / "summary.csv", summary)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("plan", "features", "generate", "score"))
    p.add_argument("--plan", type=Path, required=True)
    for key in ("audio", "data", "features", "upstream", "checkpoint", "motion", "out"):
        p.add_argument(f"--{key}", type=Path)
    p.add_argument("--limit", type=int, help="Development smoke only. Use the full plan for scoring.")
    p.add_argument("--smoke", action="store_true", help="Reuse one two-window plan, own track and seed zero.")
    args = p.parse_args()
    plans = read_plan(args.plan)
    if args.smoke:
        if args.stage not in ("features", "generate") or args.limit is not None:
            p.error("--smoke requires features or generate without --limit")
        plans = [next(row for row in plans if row["n_windows"] == 2)]
    if args.limit is not None:
        if args.stage == "score" or not 1 <= args.limit <= len(plans):
            p.error("--limit is only for testing upstream generation")
        plans = plans[:args.limit]
    if args.stage == "plan":
        print(json.dumps({"sequences": len(plans), "windows": sum(r["n_windows"] for r in plans),
                          "feature_crops": len({(r[k], f) for r in plans for k in ARMS.values() for f in offsets(r)}),
                          "expected_rows": len(plans) * len(ARMS) * len(SEEDS)}, indent=2))
    else:
        {"features": features, "generate": generate, "score": score}[args.stage](args, plans)


if __name__ == "__main__":
    main()
