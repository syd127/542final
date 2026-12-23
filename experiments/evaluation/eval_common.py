"""Shared helpers for paired held-out evaluation."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation, Slerp
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from dataset import CLIP, DATASETS, Clips, Store, decode, rotation_6d_to_matrix
from kinematics import NAMES, body_height, descriptors
from model import load
import train


def parser(description):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--data", default="data/processed/unified")
    p.add_argument("--ckpt", default="weights/generator.pt")
    p.add_argument("--split", choices=("val", "test"), default="test")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--steps", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--windows", type=int, default=2)
    p.add_argument("--max-seqs", type=int)
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    return p


def digest(path):
    with open(path, "rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


GAUSSIAN_SAMPLERS = {"condition", "pin", "guide", "dno"}


def check_sampler(bridged, mode, diagnostic=False):
    if mode == "bridge" and not bridged:
        raise ValueError("The bridge sampler requires a bridge checkpoint")
    if bridged and mode in GAUSSIAN_SAMPLERS and not diagnostic:
        raise ValueError("A Gaussian sampler on a bridge checkpoint requires --gaussian-diagnostic")


class Evaluation:
    def __init__(self, args):
        self.args = args
        device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
        if args.out.exists():
            raise FileExistsError(f"Evaluation output directory already exists: {args.out}")
        checkpoint = torch.load(args.ckpt, map_location="cpu", weights_only=False)
        config = checkpoint["args"]
        self.bridged = bool(config.get("bridge", "bridge_curve" in checkpoint))
        if self.bridged != ("bridge_curve" in checkpoint):
            raise ValueError("Checkpoint bridge metadata and curve disagree")
        if "keyframes" in getattr(args, "parts", ()):
            for mode in args.samplers or ():
                check_sampler(self.bridged, mode, args.gaussian_diagnostic)
        if "lafan" in getattr(args, "parts", ()):
            check_sampler(self.bridged, "bridge")
        self.device = torch.device(device)
        self.store = Store(args.data)
        self.stats = {k: torch.as_tensor(v, device=self.device) for k, v in self.store.stats.items()}
        self.clips = Clips(self.store, args.split, train=False, per_dataset=0)
        self.model, step, _ = load(args.ckpt, len(self.store.vocab), self.device)
        self.model.requires_grad_(False)
        self.curve = (torch.as_tensor(checkpoint["bridge_curve"], device=self.device)
                      if self.bridged else None)
        self.metadata = dict(vars(args), device=device, torch_version=torch.__version__,
                             generator_step=step, checkpoint_sha256=digest(args.ckpt),
                             bridge_step=checkpoint.get("bridge_step", checkpoint.get("progress")),
                             excluded=config.get("exclude"))
        args.out.mkdir(parents=True, exist_ok=False)

    def amp(self):
        return torch.autocast("cuda", dtype=torch.float16, enabled=self.device.type == "cuda")

    def batch(self, items):
        self.clips.fixed = items
        clips = [self.clips[i] for i in range(len(items))]
        return {k: torch.stack([clip[k] for clip in clips]).to(self.device) for k in clips[0]}

    def encode(self, batch, x=None):
        with torch.no_grad(), self.amp():
            return self.model.encode(batch["x"] if x is None else x, skeleton(batch))

    def decode(self, x, batch):
        return decode(x, self.stats, batch["offsets"], batch["parents"])

    def row(self, item, condition, seed):
        seq, start = item
        entry = self.store.seqs[seq]
        return dict(dataset=entry["dataset"], sequence_id=seq, sequence=entry["name"],
                    start=start, track=entry["music"], condition=condition, seed=seed)

    def save(self, name, rows):
        if not rows:
            print(f"{name}: no eligible rows", flush=True)
            return
        path = self.args.out / (name + ".csv")
        write_rows(path, rows)
        (self.args.out / "metadata.json").write_text(
            json.dumps(self.metadata, indent=2, default=str) + "\n")
        print(f"{name}: {len(rows)} rows -> {path}", flush=True)


def write_rows(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    pending = path.with_suffix(".tmp")
    with pending.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    pending.replace(path)


def sequence_ids(store, split, max_seqs=None):
    for dataset in DATASETS:
        ids = [i for i, e in enumerate(store.seqs)
               if e["split"] == split and e["dataset"] == dataset and e["length"] >= CLIP]
        yield dataset, ids[:max_seqs]


def windows(store, ids, count, stride=15):
    items = []
    for i in ids:
        last = (store.seqs[i]["length"] - CLIP) // stride
        size = min(count, last + 1)
        starts = np.linspace(0, last, size + 2, dtype=int)[1:-1]
        if size == last + 1:
            starts = np.arange(size)
        items.extend((i, int(s) * stride) for s in starts)
    return items


def batches(items, size):
    for begin in range(0, len(items), size):
        yield items[begin:begin + size]


def skeleton(batch):
    return {key: batch[key] for key in train.SK_KEYS}


def noise_for(batch, items, seed):
    result = []
    for seq, start in items:
        token = f"{seed}/{seq}/{start}".encode()
        state = int.from_bytes(hashlib.blake2s(token, digest_size=8).digest(), "little")
        rng = torch.Generator().manual_seed(state)
        result.append(torch.randn(batch["x"].shape[1:], generator=rng))
    return torch.stack(result).to(batch["x"].device)


@torch.no_grad()
def sample(ev, batch, codes, noise, kf=None, mode=None, guidance=1., steps=None):
    check_sampler(ev.bridged, mode, getattr(ev.args, "gaussian_diagnostic", False))
    x1 = batch["x"]
    kf = x1.new_zeros(x1.shape[:2]) if kf is None else kf
    base, window = train.bridge(x1, kf, ev.curve if mode == "bridge" else None)
    fm = train.feature_mask(batch["jmask"])
    mask = kf[:, :, None, None]
    obs = x1 * mask
    w = window[:, :, None, None]
    start = (base + w * noise) * fm
    x = start
    steps = ev.args.steps if steps is None else steps
    for i in range(steps):
        time = x.new_full((len(x),), i / steps)
        with ev.amp():
            v = ev.model(x, time, skeleton(batch), codes, obs, kf).float()
            if guidance != 1.:
                blind = ev.model(x, time, skeleton(batch), None, obs, kf).float()
                v = blind + guidance * (v - blind)
        x = x + w * v * fm / steps
        if mode == "pin":
            t = (i + 1) / steps
            x = torch.where(mask.bool(), (1 - t) * start + t * x1, x)
    return x


def rotations(ev, x):
    return rotation_6d_to_matrix(x[..., :6] * ev.stats["rot_std"] + ev.stats["rot_mean"])


def resample(ev, batch, source_times, query_times):
    """Root LERP and local quaternion SLERP, on a batch of native skeletons."""
    x = batch["x"]
    result = x.clone()
    mean, std = ev.stats["rot_mean"], ev.stats["rot_std"]
    matrices = rotations(ev, x).cpu().numpy()
    for i, (keys, query) in enumerate(zip(source_times, query_times)):
        n_joints = int(batch["jmask"][i].sum())
        for j in range(n_joints):
            r = Rotation.from_matrix(matrices[i, keys, j])
            values = Slerp(keys, r)(query).as_matrix()[:, :2].reshape(len(query), 6)
            result[i, :, j, :6] = (torch.as_tensor(values, device=x.device) - mean) / std
        root = x[i, keys, 0, 6:].cpu().numpy()
        interp = np.stack([np.interp(query, keys, root[:, k]) for k in range(3)], -1)
        result[i, :, 0, 6:] = torch.as_tensor(interp, device=x.device)
    return result


def interpolate(ev, batch, kf):
    keys = [np.flatnonzero(mask) for mask in kf.cpu().numpy()]
    queries = [np.clip(np.arange(CLIP), k[0], k[-1]) for k in keys]
    result = resample(ev, batch, keys, queries)
    return torch.where(kf[:, :, None, None].bool(), batch["x"], result)


def position_metrics(joints, real, batch, kf=None):
    mask = batch["jmask"][:, None]
    error = (joints - real).norm(dim=-1) * mask
    acc, real_acc = train.accel(joints) * mask, train.accel(real) * mask
    scores = dict(
        joint_cm=100 * error.sum((1, 2)) / (joints.shape[1] * mask.sum((1, 2))),
        accel_ratio=acc.sum((1, 2)) / real_acc.sum((1, 2)).clamp_min(1e-8),
        accel_cm_per_frame2=100 * acc.sum((1, 2)) / (acc.shape[1] * mask.sum((1, 2))),
    )
    feet = batch["feet"][:, None, :, None].expand(-1, joints.shape[1], -1, 3)
    velocity = joints.gather(2, feet).diff(dim=1)[..., [0, 2]].norm(dim=-1)
    contacts = batch["contacts"][:, 1:]
    counts = contacts.sum((1, 2))
    scores["reference_contact_skate_cm_s"] = torch.where(
        counts > 0, 3000 * (velocity * contacts).sum((1, 2)) / counts, torch.nan)
    if kf is not None:
        f = kf[:, :, None]
        seam = train.band_of(kf)[:, 1:-1, None]
        scores["key_cm"] = 100 * (error * f).sum((1, 2)) / (f.sum((1, 2)) * mask.sum((1, 2)))
        scores["seam_accel_cm_per_frame2"] = 100 * (acc * seam).sum((1, 2)) / (
            (seam * mask).sum((1, 2)).clamp_min(1))
        scores["seam_ratio"] = (acc * seam).sum((1, 2)) / (real_acc * seam).sum((1, 2)).clamp_min(1e-8)
    return {k: v.cpu().numpy() for k, v in scores.items()}


def dial_fields(prefix, values):
    return {f"{prefix}_{name}": float(value) for name, value in zip(NAMES, values)}


def dials(joints, batch, vocab):
    """Raw dial vector for every clip of a batch. joints [B,T,J,3] on the batch's skeletons."""
    out = []
    J = joints.cpu().numpy()
    for i in range(len(J)):
        n = int(batch["jmask"][i].sum())
        names = [vocab[k] for k in batch["name_ids"][i, :n].tolist()]
        par = batch["parents"][i, :n].cpu().numpy().copy()
        par[0] = -1
        h, leg = body_height(names, par, batch["offsets"][i, :n].cpu().numpy())
        out.append(descriptors(J[i, :, :n], names, h, leg))
    return np.array(out)
