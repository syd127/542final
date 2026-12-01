"""Keyframe enforcement at sampling time, and a comparison of the ways to do it.

Nothing here needs retraining. Given a trained RhythmFlow and a clip whose first
and last frames are known, four samplers of increasing strength:

    condition   keyframes are only a network input (what training teaches)
    pin         + keyframes are put back on their noise-to-data path every step,
                so they land exactly (MDM / EDGE style imputation)
    guide       + every step, the clean estimate is nudged down the gradient of a
                constraint loss before it is turned back into a velocity
                (GMD / OmniControl style guidance, on the estimate, no backprop
                through the network)
    dno         the initial noise is optimised through the whole sampler so the
                final motion meets the constraints (Diffusion Noise Optimisation).
                Flow matching needs only a few steps, so differentiating the full
                sampler is cheap here.

The constraint loss has two parts, both in joint-position space through forward
kinematics on the clip's own skeleton:

    key    distance to the keyframe poses, on keyframe frames only
    seam   acceleration in a short band around each keyframe, measured on the
           sequence with keyframes set to their targets. This is what a "pop" is:
           the generated neighbours not joining the anchored frame smoothly.

Reported per method: keyframe error, seam acceleration relative to the real
clip's (1.0 = as smooth as real motion, large = a pop), acceleration over the
whole clip relative to real, and distance to the real in-between (not a quality
score, many in-betweens are valid; it shows how much a method moves the result).

    python experiments/keyframes.py --ckpt runs/sf_loo/last.pt --split val

Use a STAGE-1 checkpoint. These four samplers all start from plain noise, which is
what stage 1 was trained on. The shipped generator (weights/generator.pt) has been
fine-tuned to start from the keyframe bridge and gives meaningless numbers here; its
own keyframe numbers are printed by src/train.py's validation.
"""
import argparse, os, sys

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from dataset import CLIP, DATASETS, Clips, Store, decode
from model import load
from train import SK_KEYS, accel, band_of, feature_mask

def constraint_loss(x, batch, stats, kf, j_key, w_key=1.0, w_seam=1.0):
    """j_key holds target joint positions; only its keyframe frames are read."""
    j = decode(x, stats, batch["offsets"], batch["parents"])
    jm = batch["jmask"][:, None, :]
    k = kf[:, :, None]
    key = (((j - j_key) ** 2).sum(-1) * k * jm).sum() / (k * jm).sum().clamp(min=1)
    mixed = torch.where(k[..., None] > 0.5, j_key, j)
    b = band_of(kf)[:, 1:-1, None]
    seam = ((accel(mixed) ** 2) * b * jm).sum() / (b * jm).sum().clamp(min=1)
    # key is in m^2; seam is per-frame^2, so x900 (fps^2) brings it to a comparable scale.
    return w_key * key + w_seam * seam * 900.0


def velocity(model, x, t, sk, codes, obs, kf, amp):
    with torch.autocast("cuda", dtype=torch.float16, enabled=amp and x.is_cuda):
        v = model(x, t, sk, codes, obs, kf)
    return v.float()


def run(model, batch, stats, kf, method, steps, codes=None, amp=True,
        guide_iters=8, guide_lr=0.02, dno_iters=40, dno_lr=0.05, noise=None):
    """Sample one batch with the chosen enforcement method. Returns tokens [B,T,J,9]."""
    x1 = batch["x"]
    sk = {k: batch[k] for k in SK_KEYS}
    B = x1.shape[0]
    fm = feature_mask(batch["jmask"])
    obs = x1 * kf[:, :, None, None]
    pin_mask = kf[:, :, None, None] > 0.5
    with torch.no_grad():
        j_key = decode(x1, stats, batch["offsets"], batch["parents"])
    x0 = (torch.randn_like(x1) if noise is None else noise) * fm

    def integrate(x0, pin, guide, grad_through=False):
        x = x0
        for i in range(steps):
            t = torch.full((B,), i / steps, device=x.device)
            with torch.set_grad_enabled(grad_through):
                v = velocity(model, x, t, sk, codes, obs, kf, amp and not grad_through) * fm
            if guide:
                # Nudge the clean estimate, then turn it back into a velocity.
                est = (x + (1 - i / steps) * v).detach()
                delta = torch.zeros_like(est, requires_grad=True)
                opt = torch.optim.Adam([delta], lr=guide_lr)
                for _ in range(guide_iters):
                    with torch.enable_grad():
                        loss = constraint_loss(est + delta * fm, batch, stats, kf, j_key)
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                v = (est + delta.detach() * fm - x) / (1 - i / steps)
            x = x + v / steps
            if pin:
                tn = (i + 1) / steps
                x = torch.where(pin_mask, (1 - tn) * x0 + tn * x1, x)
        return x

    if method == "condition":
        with torch.no_grad():
            return integrate(x0, pin=False, guide=False)
    if method == "pin":
        with torch.no_grad():
            return integrate(x0, pin=True, guide=False)
    if method == "guide":
        return integrate(x0, pin=True, guide=True).detach()
    if method == "dno":
        z = x0.clone().requires_grad_(True)
        opt = torch.optim.Adam([z], lr=dno_lr)
        for _ in range(dno_iters):
            out = integrate(z * fm, pin=False, guide=False, grad_through=True)
            # Keep the noise looking like noise: unit variance per clip.
            reg = ((z * fm).pow(2).sum((1, 2, 3)) / fm.expand_as(z).sum((1, 2, 3)) - 1).pow(2).mean()
            loss = constraint_loss(out, batch, stats, kf, j_key) + 0.01 * reg
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            return integrate(z.detach() * fm, pin=True, guide=False)
    raise ValueError(method)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", default="data/processed/unified")
    ap.add_argument("--split", default="val")
    ap.add_argument("--per-dataset", type=int, default=16)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--strip", type=int, default=2, help="keyframe frames at each end")
    ap.add_argument("--steps", type=int, default=5)
    ap.add_argument("--methods", nargs="+", default=["condition", "pin", "guide", "dno"])
    ap.add_argument("--codes", choices=["none", "ref"], default="none",
                    help="ref reads latent actions from the real clip; none is the honest setting")
    ap.add_argument("--dno-iters", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gaussian-diagnostic", action="store_true")
    args = ap.parse_args()
    checkpoint = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    if (checkpoint["args"].get("bridge") or "bridge_curve" in checkpoint) and not args.gaussian_diagnostic:
        ap.error("Gaussian samplers on a bridge checkpoint require --gaussian-diagnostic")
    del checkpoint

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    store = Store(args.data)
    stats = {k: torch.tensor(v, device=dev) for k, v in store.stats.items()}
    model, step, targs = load(args.ckpt, len(store.vocab), dev)
    for p in model.parameters():
        p.requires_grad_(False)
    held = targs.get("exclude", [])
    ds = Clips(store, args.split, train=False, per_dataset=args.per_dataset)
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=False)
    print(f"checkpoint step {step} | {len(ds)} {args.split} clips | strip {args.strip} | "
          f"{args.steps} steps | codes {args.codes} | held out of training: {held or 'nothing'}")

    acc = {m: {} for m in args.methods}
    for bi, batch in enumerate(dl):
        batch = {k: v.to(dev) for k, v in batch.items()}
        B = batch["x"].shape[0]
        kf = torch.zeros(B, CLIP, device=dev)
        kf[:, :args.strip] = kf[:, -args.strip:] = 1.0
        with torch.no_grad():
            codes = model.encode(batch["x"], {k: batch[k] for k in SK_KEYS})[0] \
                if args.codes == "ref" else None
            j_gt = decode(batch["x"], stats, batch["offsets"], batch["parents"])
        jm = batch["jmask"][:, None, :]
        nj = jm.sum((1, 2))
        k = kf[:, :, None]
        band = band_of(kf)[:, 1:-1, None]
        a_gt = accel(j_gt)
        for m in args.methods:
            torch.manual_seed(args.seed + bi)        # same starting noise for every method
            x = run(model, batch, stats, kf, m, args.steps, codes, dno_iters=args.dno_iters)
            with torch.no_grad():
                j = decode(x, stats, batch["offsets"], batch["parents"])
                a = accel(j)
                row = dict(
                    key=((j - j_gt).norm(dim=-1) * k * jm).sum((1, 2)) / (k.sum((1, 2)) * nj) * 100,
                    seam=(a * band * jm).sum((1, 2)) / (a_gt * band * jm).sum((1, 2)).clamp(min=1e-8),
                    acc=(a * jm).sum((1, 2)) / (a_gt * jm).sum((1, 2)).clamp(min=1e-8),
                    dist=((j - j_gt).norm(dim=-1) * jm).sum((1, 2)) / (CLIP * nj) * 100)
            for d in batch["dataset"].unique().tolist():
                sel = batch["dataset"] == d
                for name, val in row.items():
                    acc[m].setdefault(d, {}).setdefault(name, []).append(val[sel])

    print(f"\n{'dataset':12s} {'method':10s} {'key cm':>8s} {'seam acc':>9s} {'clip acc':>9s} "
          f"{'to real cm':>11s}")
    for d in sorted({d for m in acc.values() for d in m}):
        tag = "*" if DATASETS[d] in held else ""
        for m in args.methods:
            r = {n: torch.cat(v).mean().item() for n, v in acc[m][d].items()}
            print(f"{DATASETS[d] + tag:12s} {m:10s} {r['key']:8.2f} {r['seam']:8.2f}x "
                  f"{r['acc']:8.2f}x {r['dist']:11.1f}")
    print("\n* held out of training. seam acc / clip acc are relative to the real clip; 1.00x is real.")


if __name__ == "__main__":
    main()
