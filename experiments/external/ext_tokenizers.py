"""Reconstruct the archived AIST++ windows with released motion tokenizers."""
import argparse
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evaluation"))  # shared eval modules
from ext_prompt import NAMES, PARENTS, dials_for, read
from eval_common import Clips, Store, decode, dial_fields, position_metrics, write_rows
from eval_summary import grouped_function, result, rho, summarize


def packed_windows(data, archive):
    store = Store(data)
    clips = Clips(store, "test", train=False, per_dataset=0)
    stats = {k: torch.as_tensor(v) for k, v in store.stats.items()}
    plan = [row for row in read(archive) if row["dataset"] == "aistpp"
            and row["condition"] == "correct" and row["seed"] == "0"]
    keys = [(int(r["sequence_id"]), int(r["start"])) for r in plan]
    if len(keys) != 40 or len(set(keys)) != 40:
        raise ValueError("Expected 40 unique AIST++ reference windows")
    clips.fixed = keys
    for i, row in enumerate(plan):
        sequence = store.seqs[keys[i][0]]
        if sequence["split"] != "test" or sequence["name"] != row["sequence"]:
            raise ValueError(f"Invalid AIST++ evaluation window: {keys[i]}")
        batch = {key: value[None] for key, value in clips[i].items()}
        if batch["parents"][0, 1:22].tolist() != PARENTS[1:].tolist():
            raise ValueError("Packed AIST++ ordering differs from HumanML3D")
        yield row, batch, decode(batch["x"], stats, batch["offsets"], batch["parents"])[0]


def resample(joints, source_fps, rate, frames):
    t = np.arange(len(joints)) / source_fps
    q = np.arange(frames) / rate
    return np.stack([np.interp(q, t, column) for column in joints.reshape(len(joints), -1).T], axis=1).reshape(
        frames, *joints.shape[1:])


def resources(args):
    # Released HumanML3D preprocessing still refers to the removed NumPy alias.
    if not hasattr(np, "float"):
        np.float = float
    sys.path.insert(0, str(args.preprocessing.resolve()))
    from data_loaders.humanml.scripts import motion_process as mp

    # Use the upstream HumanML3D preprocessing settings for sample 000021.
    mp.l_idx1, mp.l_idx2 = 5, 8
    mp.fid_r, mp.fid_l = [8, 11], [7, 10]
    mp.face_joint_indx = [2, 1, 17, 16]
    mp.n_raw_offsets = torch.from_numpy(mp.t2m_raw_offsets)
    mp.kinematic_chain = mp.t2m_kinematic_chain
    template = torch.from_numpy(np.load(args.template, allow_pickle=False).reshape(-1, 3)[:22])
    mp.tgt_offsets = mp.Skeleton(mp.n_raw_offsets, mp.kinematic_chain, "cpu").get_offsets_joints(template)
    return mp


def load_model(args):
    sys.path.insert(0, str(args.upstream.resolve()))
    if args.model == "t2m_gpt":
        from models.vqvae import HumanVQVAE

        with patch.object(torch.Tensor, "cuda", lambda tensor: tensor):
            model = HumanVQVAE(SimpleNamespace(dataname="t2m", quantizer="ema_reset", mu=.99),
                               nb_code=512, down_t=2)
        model.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=True)["net"])
        reconstruct = lambda x: model.forward_decoder(model.encode(x))
        stat_names = ("Mean", "Std")
    else:
        from ext_motiongpt import load_tokenizer

        state = torch.load(args.checkpoint, map_location="cpu", weights_only=False, mmap=True)["state_dict"]
        model = load_tokenizer(state)
        reconstruct = lambda x: model.decode(model.encode(x)[0][0])
        stat_names = ("mean", "std")
    model.to(args.device).eval()
    mean, std = (torch.as_tensor(np.load(args.normalization / (key + ".npy")), dtype=torch.float32,
                                device=args.device) for key in stat_names)
    if mean.shape != (263,) or std.shape != (263,) or not torch.all(std > 0):
        raise ValueError("Invalid tokenizer feature normalization")
    return reconstruct, mean, std


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=("t2m_gpt", "motiongpt"), required=True)
    for key in ("data", "archive", "upstream", "preprocessing", "template", "normalization", "checkpoint", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = p.parse_args()
    mp = resources(args)
    reconstruct, mean, std = load_model(args)
    rows = []
    with torch.inference_mode():
        for original, batch, ground in packed_windows(args.data, args.archive):
            # Hold the final source pose for the extra feature and derivative samples.
            native = resample(ground[:, :22].numpy(), 30, 20, 42).astype(np.float32)
            features, reference, _, _ = mp.process_file(native, .002)
            if features.shape != (41, 263) or not np.isfinite(features).all():
                raise ValueError(f"Invalid HumanML3D preprocessing for {original['sequence']}")
            features = np.pad(features, ((0, 3), (0, 0)), mode="edge")
            x = torch.as_tensor(features, device=args.device).float()[None]
            predicted = mp.recover_from_ric(reconstruct((x - mean) / std) * std + mean, 22)[0, :41].cpu().numpy()
            generated_dials = dials_for(predicted, 20)
            reference_dials = [float(original[f"source_{field}"]) for field in ("energy", "travel", "level", "reach", "updown")]
            a = torch.as_tensor(resample(predicted, 20, 30, 60), dtype=torch.float32)[None]
            b = torch.as_tensor(resample(reference, 20, 30, 60), dtype=torch.float32)[None]
            batch["jmask"] = batch["jmask"][:, :len(NAMES)]
            metrics = position_metrics(a, b, batch)
            fields = {key: original[key] for key in ("dataset", "sequence_id", "sequence", "start", "track", "seed")}
            rows.append(fields | {"condition": args.model, "bitrate": 45., "metric_space": "humanml3d_22_canonical"}
                        | {key: float(metrics[key][0]) for key in ("joint_cm", "accel_ratio")}
                        | dial_fields("source", reference_dials) | dial_fields("generated", generated_dials))
    args.out.mkdir(parents=True, exist_ok=False)
    write_rows(args.out / "motion.csv", rows)
    rng = np.random.default_rng(2026)
    summary = list(summarize(rows, "motion", 1000, rng))
    for dial in ("energy", "travel", "level", "reach", "updown"):
        est, lo, hi, count = grouped_function(rows, (f"source_{dial}", f"generated_{dial}"), "sequence", rho, 1000, rng)
        summary.append(result("motion", "aistpp", args.model, f"rho_{dial}", "sequence", est, lo, hi, count))
    write_rows(args.out / "summary.csv", summary)


if __name__ == "__main__":
    main()
