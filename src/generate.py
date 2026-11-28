"""Prompt to motion: the whole RhythmFlow chain in one command.

    prompt --(planner, optional)--> one caption per 2 seconds
           --(fine-tuned language model)--> four latent actions per 2 seconds
           --(generator on a chosen skeleton)--> motion

    python src/generate.py "krump dance, very fast, low" --seconds 8
    python src/generate.py "a tired robot warming up, then dancing hard" --plan --skeleton motorica
    python src/generate.py --reference aistpp:5 --skeleton lafan1        # play a real clip's actions on another body
    python src/generate.py "house dance, fast" --music aistpp:mHO0 --beat-mix 0.2
    python src/generate.py --no-actions --between aistpp:1:60 --seed 3          # in-between two real poses

--between does in-betweening instead: the first and last frames of one 2-second
window are taken from a real clip, and the generator fills the middle. The
keyframes land exactly, by construction. Different --seed values give different
in-betweens for the same two poses.

Where the latent actions come from (exactly one):
    a prompt       written by the language-model prior (src/lm.py). With
                   --plan, a frozen copy of the language model first rewrites a
                   free-form instruction into the caption vocabulary.
    --reference    read from a real clip by the action encoder, then played on
                   whatever skeleton is asked for: motion transfer between bodies.
    --no-actions   none: the generator moves freely.

Clips longer than 2 seconds are generated window by window. The last OVERLAP
frames of one window are the first frames of the next, given as keyframes; the
keyframe bridge (src/bridge.py) makes them exact, so the windows join
without a seam and nothing is blended. Each window is generated in its own
coordinates (start at the origin, facing +z) and placed in the world afterwards.

--music shapes the starting noise with the track's beat phase (see
experiments/sound_noise.py): no training, one knob (--beat-mix) for how strongly
the motion follows the beat. About 0.2 matched real dance in the experiment.

Writes an .npz with world-space joints [N,J,3] at 30 fps, the skeleton, the
captions and the latent actions, and prints for each window the manner words
that were asked for next to the ones measured on the result.
"""
import argparse, json, os, sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kinematics as kin
import train as st
from dataset import CLIP, Clips, Store, decode, rotation_6d_to_matrix
from kinematics import body_height, descriptors, percentile
from model import load
from train import bridge

OVERLAP = 4
PHASE = [37, 38]                 # sin and cos of the beat phase in the 39-d audio features


def skeleton_of(store, ds, dataset, dev):
    """A one-clip batch carrying the skeleton of the first sequence of `dataset`."""
    i = next(k for k, e in enumerate(store.seqs) if e["dataset"] == dataset and e["length"] >= CLIP)
    ds.fixed = [(i, 0)]
    b = {k: v[None].to(dev) for k, v in ds[0].items()}
    b["hips"] = torch.tensor(store.sk["hips"][i], device=dev)
    return b


def ids_to_codes(fsq, ids):
    """Latent-action ids [B,C] -> the quantised vectors the generator takes [B,C,K]."""
    digits = torch.div(ids[..., None], fsq.basis.long(), rounding_mode="floor") % fsq.L.long()
    half = torch.div(fsq.L, 2, rounding_mode="floor")
    return (digits.float() - half) / half


def recentre(x, frame, body, stats):
    """Re-express a window relative to one of its frames, as training clips are.

    Returns the window's tokens in coordinates where `frame` is at the xz origin
    facing +z, plus (Ry, t) such that  old = new @ Ry + t  for positions.
    """
    R = rotation_6d_to_matrix(x[0, :, 0, :6] * stats["rot_std"] + stats["rot_mean"])        # [T,3,3]
    p = x[0, :, 0, 6:] * stats["trans_std"] + stats["trans_mean"]                           # [T,3]
    lh, rh = body["hips"]
    across = R[frame] @ (body["offsets"][0, lh] - body["offsets"][0, rh])
    fwd = torch.linalg.cross(across, torch.tensor([0.0, 1.0, 0.0], device=x.device))
    yaw = torch.atan2(fwd[0], fwd[2])
    c, s = torch.cos(-yaw), torch.sin(-yaw)
    Ry = torch.stack([torch.stack([c, 0 * c, s]), torch.tensor([0.0, 1.0, 0.0], device=x.device),
                      torch.stack([-s, 0 * c, c])])
    t = torch.stack([p[frame, 0], 0 * p[frame, 0], p[frame, 2]])
    out = x.clone()
    out[0, :, 0, :6] = ((Ry @ R)[:, :2, :].reshape(-1, 6) - stats["rot_mean"]) / stats["rot_std"]
    out[0, :, 0, 6:] = ((p - t) @ Ry.T - stats["trans_mean"]) / stats["trans_std"]
    return out, Ry, t


@torch.no_grad()
def sample_window(model, body, codes, start, curve, steps, sound=None, mix=0.0, guidance=1.0, end=None):
    """One 2-second window. `start` / `end` [1,K,J,9] pin its first / last frames, or are None.

    guidance > 1 extrapolates from the generator's action-free prediction towards
    its prediction with the actions, so the actions shape the motion more strongly.
    """
    T = CLIP
    sk = {k: body[k] for k in st.SK_KEYS}
    fm = st.feature_mask(body["jmask"])
    known = torch.zeros(1, T, *fm.shape[2:], device=fm.device)
    kf = torch.zeros(1, T, device=fm.device)
    if start is not None:
        known[:, :start.shape[1]], kf[:, :start.shape[1]] = start, 1.0
    if end is not None:
        known[:, -end.shape[1]:], kf[:, -end.shape[1]:] = end, 1.0
    obs = known * kf[:, :, None, None]
    b, w = bridge(known, kf, curve)
    w4 = w[:, :, None, None]
    eps = torch.randn_like(known)
    if sound is not None and mix > 0:
        eps = (1 - mix * mix) ** 0.5 * eps + mix * sound
    x = (b + w4 * eps) * fm
    for i in range(steps):
        t = torch.full((1,), i / steps, device=x.device)
        with torch.autocast("cuda", dtype=torch.float16, enabled=x.is_cuda):
            net = model(x, t, sk, codes, obs, kf)
            if codes is not None and guidance != 1.0:
                free = model(x, t, sk, None, obs, kf)
                net = free + guidance * (net - free)
        x = x + w4 * net.float() * fm / steps
    return x


def beat_noise(args, store, n_frames, fm, dev):
    """Noise-shaped tensor [n_frames,J,9] that oscillates with the track's beat phase."""
    from language import MUSIC, beat_features
    ds, track = args.music.split(":")
    a = beat_features(np.load(f"{MUSIC[ds]}/{track}.npy"))[:n_frames]
    assert len(a) == n_frames, f"track {track} is shorter than the requested clip"
    gen = torch.Generator().manual_seed(0)
    proj = torch.randn(len(PHASE), fm.shape[2] * fm.shape[3], generator=gen).to(dev)
    g = (torch.tensor(a[:, PHASE], device=dev) @ proj).view(n_frames, *fm.shape[2:])
    return (g - g.mean(0)) / (g.std(0) + 1e-6)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("prompt", nargs="?", default=None)
    ap.add_argument("--seconds", type=float, default=8.0)
    ap.add_argument("--plan", action="store_true", help="rewrite a free-form prompt with the planner first")
    ap.add_argument("--reference", default=None, help="dataset:sequence_index, a real clip to read actions from")
    ap.add_argument("--no-actions", action="store_true")
    ap.add_argument("--between", default=None,
                    help="dataset:sequence_index:start_frame. In-between: one 2-second window whose first "
                         "and last frames are taken from this real clip, on that clip's own skeleton")
    ap.add_argument("--skeleton", default="aistpp", help="dataset whose skeleton to generate on")
    ap.add_argument("--music", default=None, help="dataset:track, e.g. aistpp:mHO0")
    ap.add_argument("--beat-mix", type=float, default=0.2)
    ap.add_argument("--generator", default="weights/generator.pt")
    ap.add_argument("--prior", default="weights/prior.pt")
    ap.add_argument("--data", default="data/processed/unified")
    ap.add_argument("--steps", type=int, default=5)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--text-guidance", type=float, default=1.0,
                    help=">1 makes the language model follow the prompt more strongly")
    ap.add_argument("--action-guidance", type=float, default=1.0,
                    help=">1 makes the generator follow the latent actions more strongly")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/generated.npz")
    args = ap.parse_args()
    assert sum(x is not None and x is not False for x in (args.prompt, args.reference, args.no_actions or None)) == 1, \
        "give exactly one of: a prompt, --reference, --no-actions"

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    store = Store(args.data)
    stats = {k: torch.tensor(v, device=dev) for k, v in store.stats.items()}
    ds = Clips(store, "val", train=False, per_dataset=0)
    W = 1 if args.between else max(1, int(np.ceil((args.seconds * 30 - OVERLAP) / (CLIP - OVERLAP))))
    if args.between:
        args.seconds = CLIP / 30
    n_frames = W * CLIP - (W - 1) * OVERLAP

    # ---- 1. captions -> latent actions (before the generator is loaded: the
    #         language model needs most of a 16 GB card to itself)
    lines, ids = [None] * W, None
    if args.prompt:
        lines = [args.prompt] * W
        if args.plan:
            from language import Planner
            planner = Planner()
            lines, _ = planner.plan(args.prompt, W)
            del planner
            torch.cuda.empty_cache()
        from language import ActionLM, AUDIO_DIM, N_CHUNK
        lm = ActionLM(half=dev.type == "cuda").to(dev).eval()
        lm.load_state_dict(torch.load(args.prior, map_location=dev, weights_only=False)["model"], strict=False)
        ids, prev = [], torch.zeros(1, N_CHUNK, dtype=torch.long, device=dev)
        for k, line in enumerate(lines):
            b = dict(audio=torch.zeros(1, CLIP, AUDIO_DIM, device=dev),
                     has_audio=torch.tensor([False], device=dev), prev=prev,
                     has_prev=torch.tensor([k > 0], device=dev))
            use = torch.tensor([[True, False, k > 0]], device=dev)
            with torch.autocast("cuda", dtype=torch.float16, enabled=dev.type == "cuda"):
                prev = lm.sample([line], b, use, args.temperature, args.text_guidance)
            ids.append(prev)
        ids = torch.cat(ids)
        del lm
        torch.cuda.empty_cache()

    # ---- 2. generator, skeleton, and actions read from a reference clip if asked
    model, step, gargs = load(args.generator, len(store.vocab), dev)
    assert gargs.get("bridge"), "generation needs the bridge-fine-tuned generator"
    curve = torch.load(args.generator, map_location=dev, weights_only=False)["bridge_curve"]
    curve = torch.as_tensor(curve, device=dev)
    body, start, goal = skeleton_of(store, ds, args.skeleton, dev), None, None
    if args.between:                                   # keyframes and skeleton from a real clip
        bds, bi, bs = args.between.split(":")
        i = [k for k, e in enumerate(store.seqs) if e["dataset"] == bds][int(bi)]
        ds.fixed = [(i, int(bs))]
        body = {k: v[None].to(dev) for k, v in ds[0].items()}
        body["hips"] = torch.tensor(store.sk["hips"][i], device=dev)
        start, goal = body["x"][:, :OVERLAP], body["x"][:, -OVERLAP:]
    if args.reference:
        rds, ri = args.reference.split(":")
        i = [k for k, e in enumerate(store.seqs) if e["dataset"] == rds][int(ri)]
        assert store.seqs[i]["length"] >= W * CLIP, "reference clip is shorter than the requested length"
        ds.fixed = [(i, k * CLIP) for k in range(W)]
        ref = [ds[k] for k in range(W)]
        rb = {k: torch.stack([r[k] for r in ref]).to(dev) for k in ref[0]}
        with torch.no_grad():
            ids = model.encode(rb["x"], {k: rb[k] for k in st.SK_KEYS})[1]
        lines = [f"(actions read from {rds} sequence {store.seqs[i]['name']})"] * W
    codes = None if ids is None else ids_to_codes(model.encoder.fsq, ids)

    # ---- 3. window by window
    fm = st.feature_mask(body["jmask"])
    sound = beat_noise(args, store, n_frames, fm, dev) if args.music else None
    A, off = torch.eye(3, device=dev), torch.zeros(3, device=dev)        # window coordinates -> world
    world, J = [], int(body["jmask"].sum())
    names = [store.vocab[k] for k in body["name_ids"][0, :J].tolist()]
    parents = body["parents"][0, :J].cpu().numpy().copy()
    parents[0] = -1
    height, leg = body_height(names, parents, body["offsets"][0, :J].cpu().numpy())
    quant = np.load(f"{args.data}/packed/dials.npz")["quantiles"]
    print(f"generator step {step} + bridge | skeleton {args.skeleton} ({J} joints) | {W} windows, "
          f"{n_frames / 30:.1f} s | {args.steps} sampler steps"
          + (f" | beat-shaped noise {args.beat_mix} from {args.music}" if args.music else ""))
    for k in range(W):
        s0 = k * (CLIP - OVERLAP)
        x = sample_window(model, body, None if codes is None else codes[k:k + 1], start, curve, args.steps,
                          None if sound is None else sound[None, s0:s0 + CLIP], args.beat_mix,
                          args.action_guidance, goal)
        local = decode(x, stats, body["offsets"], body["parents"])[0, :, :J]             # [T,J,3]
        world.append((local @ A + off)[0 if k == 0 else OVERLAP:])
        pct = percentile(descriptors(local.cpu().numpy(), names, height, leg), quant)
        got = ", ".join(p for _, p in kin.manner_phrases(pct)) or "(all dials mid-range)"
        acts = "-" if ids is None else " ".join(f"{v:2d}" for v in ids[k].tolist())
        print(f"  {2 * k:>2d}-{2 * k + 2:<2d}s  asked: {lines[k] or '(nothing)'}\n"
              f"         actions [{acts}]  measured: {got}")
        if k + 1 < W:                              # hand the last frames to the next window
            nxt, Ry, t = recentre(x, CLIP - OVERLAP, body, stats)
            start = nxt[:, CLIP - OVERLAP:]
            A, off = Ry @ A, t @ A + off

    joints = torch.cat(world).cpu().numpy()[:int(round(args.seconds * 30))]       # trim to the length asked for
    seam = [np.linalg.norm(joints[k * (CLIP - OVERLAP) + OVERLAP] - joints[k * (CLIP - OVERLAP) + OVERLAP - 1],
                           axis=-1).mean() for k in range(1, W) if k * (CLIP - OVERLAP) + OVERLAP < len(joints)]
    step_size = np.linalg.norm(np.diff(joints, axis=0), axis=-1).mean()
    if seam:
        print(f"  joins: mean joint step across window joins {np.mean(seam) * 100:.2f} cm, "
              f"against {step_size * 100:.2f} cm between ordinary frames")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    extra = {}
    if args.between:                                   # the real clip the two ends came from
        extra["real_joints"] = decode(body["x"], stats, body["offsets"], body["parents"])[0, :, :J].cpu().numpy()
    np.savez(args.out, joints=joints.astype(np.float32), names=np.array(names), parents=parents, fps=30, **extra,
             captions=np.array([l or "" for l in lines]),
             actions=np.zeros((0, 4), np.int64) if ids is None else ids.cpu().numpy())
    print(f"wrote {args.out}: joints {joints.shape}")


if __name__ == "__main__":
    main()
