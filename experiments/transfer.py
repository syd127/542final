"""Do latent actions transfer between bodies?

The claim under test: a latent action means the same move whichever skeleton it
is read from or played on. Read the four actions of a real clip on skeleton A,
generate with them on a DIFFERENT skeleton B (taken from another dataset), and
ask whether the output moves the way the source clip did.

There is no paired ground truth (nobody performed the same move on both
bodies), so agreement is measured with the five kinematic dials, which are
normalised by each body's own size: energy, travel, level, reach, upper/lower.
For each dial, the rank correlation across clips between the SOURCE clip's value
and the OUTPUT's value.

    actions         the real test: source actions, target body
    wrong actions   another clip's actions, target body     -> should be ~0
    no actions      target body only                        -> should be ~0
    same body       source actions, source body             -> the ceiling

Cells cover seen -> seen bodies, seen -> Motorica (the generator on a body it
may never have trained on) and Motorica -> seen (the action encoder reading a
body it may never have trained on). Run it on the model that held Motorica out
and on the model that trained on it; the gap is the cost of zero-shot.

    python experiments/transfer.py --ckpt runs/sf_loo/last.pt
"""
import argparse, os, sys

import numpy as np
import torch
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))   # shared library modules
import train as st
from dataset import CLIP, Clips, Store, decode
from model import load
from kinematics import NAMES, body_height, descriptors

CELLS = [("aistpp", "finedance"), ("finedance", "aistpp"), ("100style", "lafan1"),
         ("aistpp", "motorica"), ("finedance", "motorica"),
         ("motorica", "aistpp"), ("motorica", "finedance"), ("motorica", "motorica")]


def windows(store, dataset, n, rng, splits=("val", "test")):
    """n random held-out windows of one dataset, as (sequence, start) pairs."""
    seqs = [i for i, e in enumerate(store.seqs)
            if e["dataset"] == dataset and e["split"] in splits and e["length"] >= CLIP]
    L = np.array([store.seqs[i]["length"] - CLIP + 1 for i in seqs], np.float64)
    pick = rng.choice(len(seqs), n, p=L / L.sum())
    return [(seqs[k], int(rng.integers(0, store.seqs[seqs[k]]["length"] - CLIP + 1))) for k in pick]


def batch_of(ds, items, dev):
    ds.fixed = items
    its = [ds[i] for i in range(len(items))]
    return {k: torch.stack([it[k] for it in its]).to(dev) for k in its[0]}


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", default="data/processed/unified")
    ap.add_argument("--pairs", type=int, default=192)
    ap.add_argument("--batch-size", type=int, default=48)
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    store = Store(args.data)
    stats = {k: torch.tensor(v, device=dev) for k, v in store.stats.items()}
    model, step, targs = load(args.ckpt, len(store.vocab), dev)
    held = targs.get("exclude", [])
    ds = Clips(store, "val", train=False, per_dataset=0)
    rng = np.random.default_rng(args.seed)
    print(f"checkpoint step {step} | held out of training: {held or 'nothing'} | "
          f"{args.pairs} clip pairs per cell, {args.steps} sampler steps")
    print("rank correlation between the SOURCE clip's dial and the OUTPUT's dial; mean over the 5 dials,")
    print("then each dial for the 'actions' condition\n")
    print(f"{'actions from':>12s} -> {'body of':10s} | {'actions':>7s} {'wrong':>6s} {'none':>6s} "
          f"{'same body':>9s} | " + " ".join(f"{n:>6s}" for n in NAMES))

    for src, tgt in CELLS:
        S_items, T_items = windows(store, src, args.pairs, rng), windows(store, tgt, args.pairs, rng)
        acc = {k: [] for k in ("source", "actions", "wrong", "none", "same")}
        for a in range(0, args.pairs, args.batch_size):
            S = batch_of(ds, S_items[a:a + args.batch_size], dev)
            T = batch_of(ds, T_items[a:a + args.batch_size], dev)
            with torch.no_grad():
                codes, _ = model.encode(S["x"], {k: S[k] for k in st.SK_KEYS})
                gen = lambda body, c: decode(st.sample(model, body, c, args.steps), stats,
                                             body["offsets"], body["parents"])
                acc["source"].append(dials(decode(S["x"], stats, S["offsets"], S["parents"]), S, store.vocab))
                acc["actions"].append(dials(gen(T, codes), T, store.vocab))
                acc["wrong"].append(dials(gen(T, codes.roll(1, 0)), T, store.vocab))
                acc["none"].append(dials(gen(T, None), T, store.vocab))
                acc["same"].append(dials(gen(S, codes), S, store.vocab))
        acc = {k: np.concatenate(v) for k, v in acc.items()}
        rho = {k: np.array([spearmanr(acc["source"][:, d], acc[k][:, d])[0] for d in range(len(NAMES))])
               for k in ("actions", "wrong", "none", "same")}
        tag = lambda n: n + ("*" if n in held else "")
        print(f"{tag(src):>12s} -> {tag(tgt):10s} | {rho['actions'].mean():7.2f} {rho['wrong'].mean():6.2f} "
              f"{rho['none'].mean():6.2f} {rho['same'].mean():9.2f} | "
              + " ".join(f"{v:6.2f}" for v in rho["actions"]), flush=True)
    print("\n* held out of training")


if __name__ == "__main__":
    main()
