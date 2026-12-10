"""Evaluate Bailando music conditioning and its AIST++ choreographic memory."""
import argparse
from contextlib import nullcontext
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # experiments/: shared eval modules
from ext_edge import read_plan, score

ARMS = {"bailando_own": "track", "bailando_wrong": "donor_track"}


def load_network(args, music):
    import torch
    import yaml
    from easydict import EasyDict

    sys.path.insert(0, str(args.upstream.resolve()))
    from models import CrossCondGPT2AC, SepVQVAER

    config = EasyDict(yaml.safe_load((args.upstream / "configs/actor_critic.yaml").read_text()))
    section = "sep_vqvae_root/ckpt/epoch_500.pt"
    vqvae = SepVQVAER(config.structure).to(args.device).eval()
    vqvae.load_state_dict(load_weights(args.checkpoints / section))
    if not music:
        return vqvae
    gpt = CrossCondGPT2AC(config.structure_generate).to(args.device).eval()
    gpt.load_state_dict(load_weights(args.checkpoints / "actor_critic/ckpt/epoch_10.pt"))
    return vqvae, gpt


def load_weights(path):
    import torch

    from easydict import EasyDict

    with torch.serialization.safe_globals([EasyDict]):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    return {name.removeprefix("module."): v for name, v in checkpoint["model"].items()}


def acoustic_features(args, plan):
    import librosa

    sys.path.insert(0, str(args.upstream.resolve()))
    from extractor import FeatureExtractor as F

    args.features.mkdir(parents=True, exist_ok=True)
    for track in sorted({row[field] for row in plan for field in ARMS.values()}):
        output = args.features / f"{track}.npy"
        if output.exists():
            continue
        audio, sr = librosa.load(args.audio / f"{track}.wav", sr=3840)
        mel = F.get_melspectrogram(audio, sr)
        mfcc = F.get_mfcc(mel)
        harmonic, percussion = F.get_hpss(audio)
        onset = librosa.onset.onset_strength(y=percussion, aggregate=np.median, sr=sr)
        bpm, beats = librosa.beat.beat_track(onset_envelope=onset, sr=sr)
        del bpm
        one_hot = np.zeros_like(onset)
        one_hot[beats] = 1
        tempogram = F.get_tempogram(onset, sr)
        chroma = F.get_chroma_cqt(harmonic, sr, octave=5)
        arr = np.concatenate([mfcc, F.get_mfcc_delta(mfcc), chroma, onset[None], one_hot[None], tempogram]).T
        if arr.shape[1] != 438 or not np.isfinite(arr).all():
            raise ValueError(f"Invalid Bailando audio features for {track}: {arr.shape}")
        with output.open("xb") as handle:
            np.save(handle, arr, allow_pickle=False)


def relative_input(world, velocity):
    pose = world - world[:, :, :1]
    if velocity:
        root = world[:, :, 0]
        pose[:, :-1, 0] = root.diff(dim=1)
        pose[:, -1, 0] = pose[:, -2, 0]
    return pose.flatten(2)


def world_positions(relative, origin):
    import torch

    pose = relative.reshape(relative.shape[0], relative.shape[1], 24, 3)
    velocity = pose[:, :, 0].clone()
    root = torch.cat([origin[:, None], velocity[:, :-1]], dim=1).cumsum(dim=1)
    pose[:, :, 0] = 0
    return pose + root[:, :, None]


def generate(args, plan):
    import torch

    # The official demo uses these two fixed initial tokens and greedy decoding.
    # Both tracks get the same initial pose without access to source dance.
    vqvae, gpt = load_network(args, True)
    args.motion.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        for row in plan:
            for arm, field in ARMS.items():
                target = args.motion / f"{row['sequence_id']}_{arm}_0.npz"
                if target.exists():
                    continue
                values = np.load(args.features / f"{row[field]}.npy", allow_pickle=False)
                # Align the first acoustic token to the archived motion start.
                indices = row["start"] / 4 + np.arange(row["n_windows"] * 15)
                if indices[-1] > len(values) - 1:
                    raise ValueError("Bailando track is shorter than the evaluation interval")
                cond = np.stack([np.interp(indices, np.arange(len(values)), c) for c in values.T], axis=1)
                cond[:, 53] = values[np.rint(indices).astype(int), 53]
                cond = torch.tensor(cond[None, 1:], dtype=torch.float32, device=args.device)
                tokens = tuple(torch.tensor([[i]], device=args.device) for i in (423, 12))
                relative = vqvae.decode(gpt.sample(tokens, cond=cond))
                joints = world_positions(relative, relative.new_zeros((1, 3)))[0, ::2].cpu().numpy()
                if joints.shape != (row["n_windows"] * 60, 24, 3) or not np.isfinite(joints).all():
                    raise ValueError("Invalid Bailando trajectory")
                joints[..., 1] -= np.percentile(joints[:, (7, 8, 10, 11), 1], 1)
                with target.open("xb") as handle:
                    np.savez_compressed(handle, joints=joints, fps=30, initial_tokens=np.array([423, 12]))


def tokenizer(args):
    import torch
    from ext_tokenizers import packed_windows, resample
    from eval_common import dial_fields, position_metrics, write_rows
    from eval_summary import grouped_function, result, rho, summarize
    from transfer import dials
    import kinematics as kin

    vqvae = load_network(args, False)
    rows = []
    with torch.inference_mode():
        for row, batch, ref in packed_windows(args.data, args.archive):
            world = torch.tensor(resample(ref.numpy(), 30, 60, 120), dtype=torch.float32, device=args.device)[None]
            code = vqvae.encode(relative_input(world, velocity=True))
            if any(bank[0].shape != (1, 15) for bank in code):
                raise ValueError("Expected 15 codes per clip in each bank")
            joints = world_positions(vqvae.decode(code), world[:, 0, 0])[:, ::2].cpu()
            metrics = position_metrics(joints, ref[None], batch)
            pred = dials(joints, batch, args.vocab)[0]
            source = [float(row[f"source_{name}"]) for name in kin.NAMES]
            fields = {key: row[key] for key in ("dataset", "sequence_id", "sequence", "start", "track", "seed")}
            rows.append(fields | {"condition": "bailando_vq", "bitrate": 135., "metric_space": "aistpp_24_packed"}
                        | {key: float(metrics[key][0]) for key in ("joint_cm", "accel_ratio")}
                        | dial_fields("source", source) | dial_fields("generated", pred))
    args.out.mkdir(parents=True, exist_ok=False)
    write_rows(args.out / "motion.csv", rows)
    rng = np.random.default_rng(2026)
    summary = list(summarize(rows, "motion", 1000, rng))
    for dial in kin.NAMES:
        est, lo, hi, count = grouped_function(rows, (f"source_{dial}", f"generated_{dial}"), "sequence", rho, 1000, rng)
        summary.append(result("motion", "aistpp", "bailando_vq", f"rho_{dial}", "sequence", est, lo, hi, count))
    write_rows(args.out / "summary.csv", summary)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("features", "generate", "score", "tokenizer"))
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    for key in ("upstream", "checkpoints", "audio", "features", "motion", "out", "data", "plan", "archive"):
        p.add_argument("--" + key, type=Path)
    args = p.parse_args()
    if args.stage == "features":
        acoustic_features(args, read_plan(args.plan))
    elif args.stage == "score":
        score(args, read_plan(args.plan), arms=ARMS, seeds=(0,), model="Bailando")
    else:
        import torch
        cpu_only = patch.object(torch.Tensor, "cuda", lambda tensor: tensor) if args.device == "cpu" else nullcontext()
        with cpu_only:
            if args.stage == "generate":
                generate(args, read_plan(args.plan))
            else:
                from eval_common import Store
                store = Store(args.data)
                args.vocab = store.vocab
                tokenizer(args)


if __name__ == "__main__":
    main()
