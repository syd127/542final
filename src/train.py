"""Train the generator: flow matching over per-joint tokens, in two stages.

STAGE 1, the generator with latent actions.
Linear path x_t = (1-t) x_0 + t x_1 with target velocity x_1 - x_0. The action
encoder sees the clean clip and its codes condition the velocity field, so the
flow loss is the only signal shaping the codes. Auxiliary kinematic losses act
on the clean estimate x1_hat = x_t + (1-t) v, through forward kinematics on each
clip's own skeleton. Keyframes are given as an input with a mask.

    python src/train.py --out-dir runs/sf_loo --exclude motorica

STAGE 2, the keyframe bridge (--bridge-from <stage-1 checkpoint>).
Stage 1 starts every frame from pure noise, keyframes included, and forcing the
keyframes afterwards leaves a pop next to them. The bridge makes the starting
point itself respect the keyframes:

    base    b(t)   the known poses, linearly interpolated between keyframes and
                   held beyond the last one
    window  w(t)   0 on a keyframe, growing with distance from the nearest ones
    start   x0 = b + w * noise,      velocity = w * network(...)

On a keyframe w = 0, so the start already equals the answer and the velocity is
exactly zero: a keyframe never moves during sampling, nothing is overwritten,
and sampling costs the same few steps. One frame away the noise is small, so
that frame can only differ slightly from the keyframe.

The window is measured, not chosen: make_dataset.py records s(d), how far a real
pose has drifted d frames after a known one. One-sided, w = s(d)/s(far). Between
two keyframes the information adds as precisions,
    w = 1 / sqrt(1 + q(d_prev) + q(d_next)),   q(d) = (s(far)/s(d))^2 - 1.
With no keyframes w = 1 and b = 0: exactly stage 1, so free generation is
untouched and stage 2 starts from stage-1 weights.

    python src/train.py --out-dir runs/bridge_loo --bridge-from runs/sf_loo/last.pt --steps 100000

Both stages are resumable: they checkpoint regularly, exit cleanly at --deadline,
and rerunning the same command continues. --exclude drops whole datasets from
training while still reporting on them, which is how a dataset is held out.
"""
import argparse, os, shutil, sys, time

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataset import CLIP, DATASETS, Clips, Store, decode
from model import CHUNK, RhythmFlow

SK_KEYS = ("jmask", "offsets", "parents", "name_ids", "dist", "rel")
BAND = 3   # frames either side of a keyframe that count as the seam


def feature_mask(jmask):
    """[B,1,J,9]: rotations for real joints, translation for the root only."""
    fm = jmask[:, None, :, None].repeat(1, 1, 1, 9)
    fm[:, :, 1:, 6:] = 0.0
    return fm


def keyframes(B, T, dev):
    """Random observed-frame masks.

        35%  nothing observed            free generation
        25%  a strip at both ends        in-betweening
        15%  a strip at the start        continuing forwards from a pose
        15%  a strip at the end          growing backwards from a goal
        10%  1-4 scattered frames        keyframes anywhere

    A strip is 1-4 consecutive frames. More than one frame carries velocity as
    well as pose, which is what lets windows be chained without a pop.
    """
    kf = torch.zeros(B, T, device=dev)
    u = torch.rand(B).tolist()
    k = torch.randint(1, 5, (B, 2)).tolist()
    for b in range(B):
        if u[b] < 0.35:
            continue
        if u[b] < 0.90:
            if u[b] < 0.75:                         # both ends, or start only
                kf[b, :k[b][0]] = 1.0
            if u[b] < 0.60 or u[b] >= 0.75:         # both ends, or end only
                kf[b, T - k[b][1]:] = 1.0
        else:
            kf[b, torch.randperm(T)[:k[b][0]]] = 1.0
    return kf


def bridge(x1, kf, curve):
    """Base trajectory b [B,T,J,F] and noise window w [B,T] for a keyframe mask.

    Only the keyframe frames of x1 are read. curve[d] = s(d)/s(far). With
    curve=None this is stage 1: b = 0 and w = 1 everywhere.
    """
    B, T = kf.shape
    if curve is None:
        return torch.zeros_like(x1), torch.ones(B, T, device=kf.device)
    idx = torch.arange(T, device=kf.device)[None].expand(B, T)
    on = kf > 0.5
    prev = torch.where(on, idx, torch.full_like(idx, -1)).cummax(1).values
    nxt = torch.where(on, idx, torch.full_like(idx, 10 * T)).flip(1).cummin(1).values.flip(1)
    has_p, has_n = prev >= 0, nxt < T

    def extra_precision(dist, has):
        s = curve[dist.clamp(0, len(curve) - 1)].clamp(min=1e-4)
        return torch.where(has, 1.0 / s ** 2 - 1.0, torch.zeros_like(s)).clamp(min=0)

    w = (1.0 + extra_precision(idx - prev, has_p) + extra_precision(nxt - idx, has_n)).rsqrt()
    w = torch.where(on, torch.zeros_like(w), w)

    take = lambda i: torch.gather(x1, 1, i.clamp(0, T - 1)[:, :, None, None].expand_as(x1))
    xp, xn = take(prev), take(nxt)
    a = ((idx - prev).float() / (nxt - prev).clamp(min=1).float())[:, :, None, None]
    both = (has_p & has_n)[:, :, None, None]
    b = torch.where(both, (1 - a) * xp + a * xn,
                    torch.where(has_p[:, :, None, None], xp,
                                torch.where(has_n[:, :, None, None], xn, torch.zeros_like(x1))))
    return b, w


def losses(model, batch, args, stats, curve=None, train=True):
    x1, jmask = batch["x"], batch["jmask"]
    sk = {k: batch[k] for k in SK_KEYS}
    B, T, J, _ = x1.shape
    dev = x1.device
    fm = feature_mask(jmask)
    kf = keyframes(B, T, dev) if train else torch.zeros(B, T, device=dev)
    obs = x1 * kf[:, :, None, None]
    drop = (torch.rand(B, device=dev) < args.act_drop) if train else None

    b, w = bridge(x1, kf, curve)
    w4 = w[:, :, None, None]
    x0 = (b + w4 * torch.randn_like(x1)) * fm
    t = torch.rand(B, device=dev)
    tb = t[:, None, None, None]
    xt = (1 - tb) * x0 + tb * x1
    target = x1 - x0

    with torch.autocast("cuda", dtype=torch.float16, enabled=dev.type == "cuda"):
        codes, ids = model.encode(x1, sk)
        net = model(xt, t, sk, codes, obs, kf, drop)
    v = w4 * net.float() * fm

    # Near a keyframe both velocity and target shrink with w. Dividing the error by
    # w keeps those frames, where a pop would show, from being ignored by the loss.
    out = {"v": ((((v - target) / w4.clamp(min=0.15)) ** 2) * fm).sum() / (fm.sum() * T)}
    x1_hat = xt + (1 - tb) * v
    j_hat = decode(x1_hat, stats, batch["offsets"], batch["parents"])
    j_gt = decode(x1, stats, batch["offsets"], batch["parents"])
    jm = jmask[:, None, :]
    out["pos"] = (((j_hat - j_gt) ** 2).sum(-1) * jm).sum() / (jm.sum() * T)
    dv = (j_hat[:, 1:] - j_hat[:, :-1]) - (j_gt[:, 1:] - j_gt[:, :-1])
    out["vel"] = ((dv ** 2).sum(-1) * jm).sum() / (jm.sum() * (T - 1))
    feet = batch["feet"][:, None, :, None].expand(B, T, 4, 3)
    fv = torch.gather(j_hat, 2, feet)
    out["skate"] = ((fv[:, 1:] - fv[:, :-1]).norm(dim=-1) * batch["contacts"][:, 1:]).mean()
    out["total"] = (out["v"] + args.w_pos * out["pos"] + args.w_vel * out["vel"]
                    + args.w_skate * out["skate"])
    out["ids"] = ids
    return out


@torch.no_grad()
def sample(model, batch, codes, steps, kf=None, curve=None, pin=False):
    """Euler integration to motion. codes=None generates without latent actions.

    With a bridge curve the keyframes are exact by construction. Without one,
    pin=True overwrites them on their noise-to-data path after every step (lands
    them exactly, but leaves a pop); pin=False leaves them as an input only.
    """
    x1 = batch["x"]
    sk = {k: batch[k] for k in SK_KEYS}
    B, T = x1.shape[:2]
    fm = feature_mask(batch["jmask"])
    kf = torch.zeros(B, T, device=x1.device) if kf is None else kf
    obs = x1 * kf[:, :, None, None]
    b, w = bridge(x1, kf, curve)
    w4 = w[:, :, None, None]
    x0 = (b + w4 * torch.randn_like(x1)) * fm
    x, hold = x0, (kf[:, :, None, None] > 0.5) & pin
    for i in range(steps):
        t = torch.full((B,), i / steps, device=x.device)
        with torch.autocast("cuda", dtype=torch.float16, enabled=x.is_cuda):
            net = model(x, t, sk, codes, obs, kf)
        x = x + w4 * net.float() * fm / steps
        tn = (i + 1) / steps
        x = torch.where(hold, (1 - tn) * x0 + tn * x1, x)
    return x


def band_of(kf):
    """Frames within BAND of a keyframe, keyframes included. [B,T] in {0,1}."""
    return torch.nn.functional.max_pool1d(kf[:, None], 2 * BAND + 1, 1, BAND)[:, 0]


def accel(j):
    """Second difference of joint positions, [B,T-2,J] magnitudes."""
    return (j[:, 2:] - 2 * j[:, 1:-1] + j[:, :-2]).norm(dim=-1)


@torch.no_grad()
def validate(model, loader, args, stats, curve, dev):
    """Per dataset, on held-out clips (excluded datasets are still reported):

        free     joint error of sampled clips with and without latent actions.
                 The gap is what the actions carry.
        between  2-frame strips at both ends: how far the keyframes are missed,
                 and roughness at the seam and over the clip relative to the
                 real motion (1.0 = as smooth as real).
    """
    model.eval()
    acc = {}
    for vb in loader:
        vb = {k: v.to(dev) for k, v in vb.items()}
        B, T = vb["x"].shape[:2]
        codes, ids = model.encode(vb["x"], {k: vb[k] for k in SK_KEYS})
        dec = lambda x: decode(x, stats, vb["offsets"], vb["parents"])
        j_gt = dec(vb["x"])
        jm = vb["jmask"][:, None, :]
        nj = jm.sum((1, 2))
        err = lambda c: ((dec(sample(model, vb, c, args.sample_steps)) - j_gt).norm(dim=-1) * jm
                         ).sum((1, 2)) / (nj * T) * 100
        kf = torch.zeros(B, T, device=dev)
        kf[:, :2] = kf[:, -2:] = 1.0
        j = dec(sample(model, vb, None, args.sample_steps, kf, curve))
        k3, band, a, a_gt = kf[:, :, None], band_of(kf)[:, 1:-1, None], accel(j), accel(j_gt)
        row = dict(code=err(codes), none=err(None),
                   key=((j - j_gt).norm(dim=-1) * k3 * jm).sum((1, 2)) / (k3.sum((1, 2)) * nj) * 100,
                   seam=(a * band * jm).sum((1, 2)) / (a_gt * band * jm).sum((1, 2)).clamp(min=1e-8),
                   clip=(a * jm).sum((1, 2)) / (a_gt * jm).sum((1, 2)).clamp(min=1e-8))
        for d in vb["dataset"].unique().tolist():
            m = vb["dataset"] == d
            for name, v in row.items():
                acc.setdefault(d, {}).setdefault(name, []).append(v[m])
            acc[d].setdefault("ids", []).append(ids[m].flatten())
    model.train()
    print(f"  val | free generation error cm, with actions / without (codes used) | in-between: "
          f"keyframe error cm, seam and clip roughness vs real", flush=True)
    for d in sorted(acc):
        m = lambda k: torch.cat(acc[d][k]).mean().item()
        tag = " [held out]" if DATASETS[d] in args.exclude else ""
        print(f"        {DATASETS[d]:10s} {m('code'):5.1f} / {m('none'):5.1f}  "
              f"({torch.cat(acc[d]['ids']).unique().numel():2d}) | {m('key'):4.2f} cm  "
              f"seam x{m('seam'):.2f}  clip x{m('clip'):.2f}{tag}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out-dir", required=True)
    p.add_argument("--data", default="data/processed/unified")
    p.add_argument("--bridge-from", default=None, help="stage-1 checkpoint: fine-tune it with the keyframe bridge")
    p.add_argument("--exclude", nargs="*", default=[], help="datasets left out of training (stage 1)")
    p.add_argument("--steps", type=int, default=None, help="default 400000, or 100000 for the bridge")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=None, help="default 2e-4, or 1e-4 for the bridge")
    p.add_argument("--warmup", type=int, default=None, help="default 2000, or 500 for the bridge")
    p.add_argument("--d-model", type=int, default=384)
    p.add_argument("--heads", type=int, default=6)
    p.add_argument("--layers", type=int, default=8)
    p.add_argument("--levels", type=int, nargs="+", default=[4, 4, 4])
    p.add_argument("--act-drop", type=float, default=0.15)
    p.add_argument("--frozen-encoder", default=None,
                   help="tokenizer checkpoint (src/tokenizer.py): use its action encoder, frozen, "
                        "instead of learning the encoder through the flow loss")
    p.add_argument("--w-pos", type=float, default=5.0)
    p.add_argument("--w-vel", type=float, default=10.0)
    p.add_argument("--w-skate", type=float, default=2.0)
    p.add_argument("--ema", type=float, default=0.999)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--ckpt-every", type=int, default=1000)
    p.add_argument("--val-every", type=int, default=2500)
    p.add_argument("--sample-steps", type=int, default=5)
    p.add_argument("--deadline", type=float, default=0.0, help="absolute epoch seconds to stop by")
    args = p.parse_args()
    assert CLIP % CHUNK == 0
    os.makedirs(args.out_dir, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = os.path.join(args.out_dir, "last.pt")

    # Stage 2 inherits the architecture, loss weights and held-out sets of the
    # checkpoint it starts from. Its first job copies that checkpoint next to its
    # own, so the chain does not depend on the run it came from.
    init = None
    if args.bridge_from:
        init = os.path.join(args.out_dir, "init.pt")
        if not os.path.exists(init):
            shutil.copy(args.bridge_from, init)
    src = torch.load(ckpt if os.path.exists(ckpt) else init, map_location=dev, weights_only=False) \
        if (os.path.exists(ckpt) or init) else None
    if init:
        for k in ("d_model", "heads", "layers", "levels", "act_drop", "w_pos", "w_vel", "w_skate", "exclude"):
            setattr(args, k, src["args"][k])
    bridged = bool(init)
    args.steps = args.steps or (100000 if bridged else 400000)
    args.lr = args.lr or (1e-4 if bridged else 2e-4)
    args.warmup = args.warmup or (500 if bridged else 2000)

    store = Store(args.data)
    stats = {k: torch.tensor(v, device=dev) for k, v in store.stats.items()}
    curve = None
    if bridged:
        s = np.load(os.path.join(args.data, "packed", "bridge_curve.npy"))
        curve = torch.tensor(s / s[-1], dtype=torch.float32, device=dev).clamp(max=1.0)
    train_ds = Clips(store, "train", exclude=args.exclude, train=True)
    tl = DataLoader(train_ds, batch_size=args.batch_size, num_workers=args.workers, pin_memory=True,
                    drop_last=True, persistent_workers=args.workers > 0,
                    worker_init_fn=lambda w: np.random.seed((torch.initial_seed() + w) % 2**32))
    vl = DataLoader(Clips(store, "val", train=False), batch_size=args.batch_size, shuffle=False)

    model = RhythmFlow(len(store.vocab), d=args.d_model, heads=args.heads, layers=args.layers,
                       max_len=CLIP, levels=tuple(args.levels)).to(dev)
    if args.frozen_encoder:
        tok = torch.load(args.frozen_encoder, map_location=dev, weights_only=False)
        assert list(tok["args"]["levels"]) == list(args.levels), "tokenizer and generator FSQ levels differ"
        model.encoder.load_state_dict(tok["encoder"])
        model.encoder.requires_grad_(False)
        print(f"action encoder frozen from {args.frozen_encoder} (tokenizer step {tok['step']})", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scaler = torch.amp.GradScaler(enabled=dev.type == "cuda")
    step, base_step = 0, 0                 # steps in this run, and generator steps before it
    if src is not None:
        model.load_state_dict(src["model"])
        base_step = src["step"]
        if os.path.exists(ckpt):
            opt.load_state_dict(src["opt"]); scaler.load_state_dict(src["scaler"])
            step = src.get("progress", src.get("bridge_step", src["step"]))
            base_step = src["step"] - (0 if bridged else step)
    ema = ({k: v.to(dev) for k, v in src["ema"].items()} if src is not None
           else {k: v.detach().clone() for k, v in model.state_dict().items()})
    print(f"device {dev} | {'keyframe bridge from step ' + str(base_step) if bridged else 'stage 1'} | "
          f"{sum(q.numel() for q in model.parameters()) / 1e6:.1f} M params | train on {train_ds.ds_names} | "
          f"held out {args.exclude or 'nothing'} | resuming at {step}" , flush=True)

    def save():
        if args.frozen_encoder:            # keep the frozen encoder exact in the EMA (no rounding drift)
            for k, v in model.encoder.state_dict().items():
                ema["encoder." + k] = v.detach().clone()
        saved = {**vars(args), "bridge": bridged}
        out = {"model": model.state_dict(), "opt": opt.state_dict(), "ema": ema, "scaler": scaler.state_dict(),
               "step": base_step + (0 if bridged else step), "progress": step, "args": saved}
        if bridged:
            out["bridge_curve"] = curve.cpu().numpy()
        torch.save(out, ckpt + ".tmp")
        os.replace(ckpt + ".tmp", ckpt)

    n_codes = model.encoder.fsq.n_codes
    t0, run, usage = time.time(), True, torch.zeros(n_codes, device=dev)
    model.train()
    while run and step < args.steps:
        for batch in tl:
            if step >= args.steps or not run:
                break
            batch = {k: v.to(dev, non_blocking=True) for k, v in batch.items()}
            L = losses(model, batch, args, stats, curve)
            for g in opt.param_groups:
                g["lr"] = args.lr * min(1.0, (step + 1) / args.warmup)
            opt.zero_grad(set_to_none=True)
            scaler.scale(L["total"]).backward()
            scaler.unscale_(opt)
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update()
            with torch.no_grad():
                for k, v in model.state_dict().items():
                    ema[k].mul_(args.ema).add_(v.detach(), alpha=1 - args.ema) \
                        if v.dtype.is_floating_point else ema[k].copy_(v)
                usage += torch.bincount(L["ids"].flatten(), minlength=n_codes)
            step += 1
            if step % args.log_every == 0:
                pr = usage / usage.sum()
                perplexity = torch.exp(-(pr * torch.log(pr.clamp(min=1e-9))).sum()).item()
                usage.zero_()
                print(f"step {step:7d} | total {L['total']:.4f} v {L['v']:.4f} pos {L['pos']:.5f} "
                      f"vel {L['vel']:.6f} skate {L['skate']:.4f} | codes {perplexity:4.1f} | gn {gn:.2f} | "
                      f"{(time.time() - t0) / 3600:.2f}h", flush=True)
            if step % args.val_every == 0:
                validate(model, vl, args, stats, curve, dev)
            if step % args.ckpt_every == 0:
                save()
            if args.deadline > 0 and time.time() > args.deadline:
                print("time budget reached; checkpointing and exiting", flush=True)
                run = False
    save()
    peak = torch.cuda.max_memory_allocated() / 2**30 if dev.type == "cuda" else 0.0
    print(f"stopped at step {step} | peak GPU memory {peak:.1f} GiB", flush=True)


if __name__ == "__main__":
    main()
