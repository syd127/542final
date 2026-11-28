"""Is the generator time-shift equivariant?

If a map f commutes with a symmetry g (f(g x) = g f(x)), then any input that g
leaves unchanged gives an output that g leaves unchanged. So a starting noise
that repeats every beat would give a motion that repeats every beat, exactly,
provided the generator commutes with time shifts. This measures how far it is
from that.

For held-out clips: sample from noise x0 with latent actions c, then sample
again from the SAME noise and actions rolled by d frames (circularly, d a
multiple of the 15-frame action chunk so the actions roll cleanly). A perfectly
equivariant generator returns the first result rolled by d.

    error = |f(roll x0, roll c) - roll f(x0, c)| / |f(x0', c) - f(x0, c)|

measured on the joint rotations (root position is clip-relative and is left
out). 0 = perfectly equivariant; 1 = the roll changes the motion as much as a
completely different noise sample would.

    python experiments/equivariance.py --ckpt runs/sf_loo/last.pt
"""
import argparse, os, sys

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))   # shared library modules
import train as st
from music import integrate
from dataset import DATASETS, Clips, Store
from model import load
from model import CHUNK


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", default="data/processed/unified")
    ap.add_argument("--steps", type=int, default=5)
    args = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    store = Store(args.data)
    model, step, targs = load(args.ckpt, len(store.vocab), dev)
    dl = DataLoader(Clips(store, "val", train=False, per_dataset=48), batch_size=48, shuffle=False)
    acc = {}
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=dev.type == "cuda"):
        for b in dl:
            b = {k: v.to(dev) for k, v in b.items()}
            sk = {k: b[k] for k in st.SK_KEYS}
            fm = st.feature_mask(b["jmask"])[..., :6]            # rotations only
            codes, _ = model.encode(b["x"], sk)
            torch.manual_seed(0)
            x0, x0b = torch.randn_like(b["x"]), torch.randn_like(b["x"])
            base = integrate(model, x0, b, codes, args.steps, False)[..., :6]
            other = integrate(model, x0b, b, codes, args.steps, False)[..., :6]
            scale = (((other - base) ** 2) * fm).sum((1, 2, 3)).sqrt()
            for d in (CHUNK, 2 * CHUNK):
                rolled = integrate(model, x0.roll(d, 1), b, codes.roll(d // CHUNK, 1),
                                   args.steps, False)[..., :6]
                err = (((rolled - base.roll(d, 1)) ** 2) * fm).sum((1, 2, 3)).sqrt() / scale
                # reference: same roll of the noise WITHOUT rolling the answer = how much a roll moves things at all
                for ds in b["dataset"].unique().tolist():
                    acc.setdefault((ds, d), []).append(err[b["dataset"] == ds].float().cpu())
    print(f"generator step {step} | equivariance error under a circular time shift "
          "(0 = exact, 1 = as different as a new noise sample)")
    print(f"  {'dataset':11s} {'shift 15 frames':>16s} {'shift 30 frames':>16s}")
    for ds in sorted({k[0] for k in acc}):
        tag = "*" if DATASETS[ds] in targs.get("exclude", []) else ""
        print(f"  {DATASETS[ds] + tag:11s} {torch.cat(acc[(ds, CHUNK)]).mean():16.2f} "
              f"{torch.cat(acc[(ds, 2 * CHUNK)]).mean():16.2f}")
    print("  * held out of training")


if __name__ == "__main__":
    main()
