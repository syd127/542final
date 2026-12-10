"""A standard motion tokenizer: the latent-action encoder trained with its own decoder.

Baseline for the claim that RhythmFlow's latent actions need no reconstruction
decoder of their own: they are learned end to end through the generator's loss.
The encoder is the generator's ActionEncoder, unchanged: same
size, same joint pooling, same FSQ levels (64 codes, one per half second, so
12 bits/s). Here it is trained the usual two-stage way, as an autoencoder: a
skeleton-conditioned decoder must rebuild the clip from the codes and the
skeleton alone. The decoder gets nothing else (no noise, no keyframes), so all
motion information has to pass through the codes.

Losses mirror the generator's: feature reconstruction, plus joint positions and
velocities through forward kinematics on each clip's own skeleton.

Stage two is then src/train.py --frozen-encoder <this checkpoint>: the same
generator recipe, but with this encoder frozen.

    python src/tokenizer.py --out-dir runs/tok_recon --exclude motorica --steps 15000
"""
import argparse, os, sys, time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataset import CLIP, DATASETS, Clips, Store, decode
from model import CHUNK, ActionEncoder, Block, SkeletonEmbed
from train import SK_KEYS, feature_mask


class Decoder(nn.Module):
    """Codes + skeleton -> clip tokens [B,T,J,9]. Per-joint tokens, as in the generator."""

    def __init__(self, vocab, n_levels, d=256, heads=4, layers=6, max_len=CLIP, feat=9):
        super().__init__()
        self.skel = SkeletonEmbed(d, vocab, max_len)
        self.act = nn.Sequential(nn.Linear(n_levels, d), nn.SiLU(), nn.Linear(d, d))
        self.blocks = nn.ModuleList(Block(d, heads) for _ in range(layers))
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, feat))

    def forward(self, codes, sk, T):
        B, J = sk["name_ids"].shape
        h = self.skel(sk["name_ids"], sk["offsets"], T).expand(B, T, J, -1)
        cond = self.act(codes).repeat_interleave(CHUNK, dim=1)[:, :, None]   # [B,T,1,d]
        for b in self.blocks:
            h = b(h, cond, sk["dist"], sk["rel"], sk["jmask"])
        return self.out(h) * sk["jmask"][:, None, :, None]


class Tokenizer(nn.Module):
    def __init__(self, vocab, levels=(4, 4, 4), enc_d=256, enc_heads=4, enc_layers=4,
                 dec_d=256, dec_heads=4, dec_layers=6):
        super().__init__()
        # identical to RhythmFlow.encoder
        self.encoder = ActionEncoder(9, enc_d, enc_heads, enc_layers, vocab, CLIP, levels)
        self.decoder = Decoder(vocab, len(levels), dec_d, dec_heads, dec_layers)

    def forward(self, x, sk):
        codes, ids = self.encoder(x, sk)
        return self.decoder(codes, sk, x.shape[1]), ids


def losses(model, batch, args, stats):
    x = batch["x"]
    sk = {k: batch[k] for k in SK_KEYS}
    B, T = x.shape[:2]
    fm = feature_mask(batch["jmask"])
    with torch.autocast("cuda", dtype=torch.float16, enabled=x.is_cuda):
        xh, ids = model(x, sk)
    xh = xh.float() * fm
    out = {"rec": (((xh - x) ** 2) * fm).sum() / (fm.sum() * T)}
    jh = decode(xh, stats, batch["offsets"], batch["parents"])
    jg = decode(x, stats, batch["offsets"], batch["parents"])
    jm = batch["jmask"][:, None, :]
    out["pos"] = (((jh - jg) ** 2).sum(-1) * jm).sum() / (jm.sum() * T)
    dv = (jh[:, 1:] - jh[:, :-1]) - (jg[:, 1:] - jg[:, :-1])
    out["vel"] = ((dv ** 2).sum(-1) * jm).sum() / (jm.sum() * (T - 1))
    out["total"] = out["rec"] + args.w_pos * out["pos"] + args.w_vel * out["vel"]
    out["ids"], out["jh"], out["jg"] = ids, jh, jg
    return out


@torch.no_grad()
def validate(model, loader, args, stats, dev):
    model.eval()
    acc = {}
    for vb in loader:
        vb = {k: v.to(dev) for k, v in vb.items()}
        L = losses(model, vb, args, stats)
        jm = vb["jmask"][:, None, :]
        err = ((L["jh"] - L["jg"]).norm(dim=-1) * jm).sum((1, 2)) / (jm.sum((1, 2)) * vb["x"].shape[1]) * 100
        for d in vb["dataset"].unique().tolist():
            m = vb["dataset"] == d
            acc.setdefault(d, {"err": [], "ids": []})
            acc[d]["err"].append(err[m]); acc[d]["ids"].append(L["ids"][m].flatten())
    model.train()
    print("  val | reconstruction joint error cm (codes used of 64)", flush=True)
    for d in sorted(acc):
        tag = " [held out]" if DATASETS[d] in args.exclude else ""
        print(f"        {DATASETS[d]:10s} {torch.cat(acc[d]['err']).mean().item():5.1f}  "
              f"({torch.cat(acc[d]['ids']).unique().numel():2d}){tag}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out-dir", required=True)
    p.add_argument("--data", default="data/processed/unified")
    p.add_argument("--exclude", nargs="*", default=[])
    p.add_argument("--steps", type=int, default=15000)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--warmup", type=int, default=1000)
    p.add_argument("--levels", type=int, nargs="+", default=[4, 4, 4])
    p.add_argument("--w-pos", type=float, default=5.0)
    p.add_argument("--w-vel", type=float, default=10.0)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--val-every", type=int, default=2500)
    p.add_argument("--ckpt-every", type=int, default=1000)
    p.add_argument("--deadline", type=float, default=0.0)
    args = p.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = os.path.join(args.out_dir, "last.pt")

    store = Store(args.data)
    stats = {k: torch.tensor(v, device=dev) for k, v in store.stats.items()}
    train_ds = Clips(store, "train", exclude=args.exclude, train=True)
    tl = DataLoader(train_ds, batch_size=args.batch_size, num_workers=args.workers, pin_memory=True,
                    drop_last=True, persistent_workers=args.workers > 0,
                    worker_init_fn=lambda w: np.random.seed((torch.initial_seed() + w) % 2**32))
    vl = DataLoader(Clips(store, "val", train=False), batch_size=args.batch_size, shuffle=False)

    model = Tokenizer(len(store.vocab), tuple(args.levels)).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scaler = torch.amp.GradScaler(enabled=dev.type == "cuda")
    step = 0
    if os.path.exists(ckpt):
        s = torch.load(ckpt, map_location=dev, weights_only=False)
        model.load_state_dict(s["model"]); opt.load_state_dict(s["opt"]); scaler.load_state_dict(s["scaler"])
        step = s["step"]
    print(f"device {dev} | tokenizer | encoder {sum(q.numel() for q in model.encoder.parameters()) / 1e6:.2f} M, "
          f"decoder {sum(q.numel() for q in model.decoder.parameters()) / 1e6:.2f} M params | "
          f"train on {train_ds.ds_names} | held out {args.exclude or 'nothing'} | resuming at {step}", flush=True)

    def save():
        out = {"model": model.state_dict(), "encoder": model.encoder.state_dict(), "opt": opt.state_dict(),
               "scaler": scaler.state_dict(), "step": step, "progress": step, "args": vars(args)}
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
            L = losses(model, batch, args, stats)
            for g in opt.param_groups:
                g["lr"] = args.lr * min(1.0, (step + 1) / args.warmup)
            opt.zero_grad(set_to_none=True)
            scaler.scale(L["total"]).backward()
            scaler.unscale_(opt)
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update()
            usage += torch.bincount(L["ids"].flatten(), minlength=n_codes)
            step += 1
            if step % args.log_every == 0:
                pr = usage / usage.sum()
                perplexity = torch.exp(-(pr * torch.log(pr.clamp(min=1e-9))).sum()).item()
                usage.zero_()
                print(f"step {step:7d} | total {L['total']:.4f} rec {L['rec']:.4f} pos {L['pos']:.5f} "
                      f"vel {L['vel']:.6f} | codes {perplexity:4.1f} | gn {gn:.2f} | "
                      f"{(time.time() - t0) / 3600:.2f}h", flush=True)
            if step % args.val_every == 0:
                validate(model, vl, args, stats, dev)
            if step % args.ckpt_every == 0:
                save()
            if args.deadline > 0 and time.time() > args.deadline:
                print("time budget reached; checkpointing and exiting", flush=True)
                run = False
    save()
    validate(model, vl, args, stats, dev)
    print(f"stopped at step {step}", flush=True)


if __name__ == "__main__":
    main()
