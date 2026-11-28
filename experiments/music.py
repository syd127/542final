"""Three ways of making generated motion follow music, and how each was measured.

    python experiments/music.py noise   --ckpt weights/generator.pt     # sound-shaped noise: works
    python experiments/music.py steer   --ckpt weights/generator.pt     # noise optimisation / phase alignment: does not hold up
    python experiments/music.py adapter --ckpt runs/sf_loo/last.pt --out runs/music   # trained audio input: no effect

All three hold the latent actions fixed (read from a real clip) and change only
the music, then ask whether the motion locks to the track it was given and not
to another one. "Lock" is measured on the bounce (pelvis vertical velocity)
averaged around each music beat, which separates right from wrong music 2.4-4.5x
on real dance; the standard beat alignment score separates them by 0.01-0.02
and is not used.

NOISE (the one that works). The starting noise is partly computed from the
audio: features through a fixed random projection, mixed with ordinary noise.
Nothing is trained or optimised. Smooth beat-phase channels at about 20% of the
noise bring bounce and foot locking to real-dance levels for whichever track
shaped the noise, at the cost of rougher motion; all audio features at 30% make
the motion's self-similarity follow the music's.

STEER. Optimises the starting noise (or delays each window) to raise the
beat-synchronous amplitude of the bounce. The score rises, but a control shows
real motion delayed to fit the WRONG track scores as high, the feet and body do
not follow, and the motion moves by under a centimetre: the score is being
gamed, not the dance retimed.

ADAPTER. A zero-initialised per-frame audio input trained on top of the
generator, frozen or unfrozen. Music has no measurable effect on timing.
"""
import argparse, os, sys, time
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import train as st
from dataset import CLIP, DATASETS, WEIGHTS, Clips, Store, decode
from kinematics import lowpass
from language import MUSIC, beat_features
from model import CHUNK, load, sinusoidal



# ======================================================================
# shared: music clips, bounce, locking; the trained adapter
# ======================================================================
BEAT, AUDIO_DIM = 34, 39
LAGS = np.arange(-10, 11)


class MusicClips(Clips):
    """Clips from sequences that have music, with their audio.

    Evaluation mode walks each sequence in consecutive, non-overlapping windows
    and also returns a different track's audio for the same frames.
    """

    def __init__(self, store, split, exclude=(), train=True, windows=8, max_seqs=30, seed=0):
        splits = (split,) if isinstance(split, str) else tuple(split)
        super().__init__(store, splits[0], train=False, per_dataset=0)
        self.music_train, self.audio, self.items = train, {}, []
        for i, e in enumerate(store.seqs):
            ds = e["dataset"]
            if ds not in MUSIC or not e["music"]:
                continue
            p = f"{MUSIC[ds]}/{e['music']}.npy"
            if not os.path.exists(p):
                continue
            key = (ds, e["music"])
            if key not in self.audio:        # every track is loaded: any can serve as "another track"
                self.audio[key] = beat_features(np.load(p))
            if e["split"] not in splits or (train and ds in exclude):
                continue
            L = min(e["length"], len(self.audio[key]))
            if L >= CLIP:
                self.items.append((i, L, key))
        a = np.concatenate([v[::10, :35] for v in self.audio.values()])
        self.a_mean, self.a_std = a.mean(0), a.std(0).clip(1e-3)
        ds = np.array([k[0] for _, _, k in self.items])
        L = np.array([l - CLIP + 1 for _, l, _ in self.items], np.float64)
        w = np.zeros(len(L))
        for name in np.unique(ds):
            w[ds == name] = WEIGHTS[name] * L[ds == name] / L[ds == name].sum()
        self.p = w / w.sum()
        rng = np.random.default_rng(seed)
        self.plan = []
        if not train:
            by = {}
            for k, (i, L_, key) in enumerate(self.items):
                by.setdefault(key[0], []).append(k)
            for name, ks in by.items():
                for k in rng.permutation(ks)[:max_seqs]:
                    i, L_, key = self.items[k]
                    others = [o for o in self.audio if o[0] == name and o != key
                              and len(self.audio[o]) >= L_]
                    wrong = others[int(rng.integers(len(others)))] if others else key
                    n = min(windows, L_ // CLIP)
                    s0 = int(rng.integers(0, L_ - n * CLIP + 1))
                    self.plan += [(k, s0 + j * CLIP, wrong) for j in range(n)]

    def __len__(self):
        return self.n if self.music_train else len(self.plan)

    def feats(self, key, start):
        a = self.audio[key][start:start + CLIP].copy()
        a[:, :35] = (a[:, :35] - self.a_mean) / self.a_std
        return torch.from_numpy(a)

    def __getitem__(self, idx):
        if self.music_train:
            k = np.random.choice(len(self.items), p=self.p)
            i, L, key = self.items[k]
            start, wrong = np.random.randint(0, L - CLIP + 1), key
        else:
            k, start, wrong = self.plan[idx]
            i, L, key = self.items[k]
        self.fixed = [(i, start)]                    # the base class reads its window from here
        out = Clips.__getitem__(self, 0)
        out["audio"] = self.feats(key, start)
        out["wrong_audio"] = self.feats(wrong, start)
        out["beats"] = torch.from_numpy(self.audio[key][start:start + CLIP, BEAT].copy())
        out["wrong_beats"] = torch.from_numpy(self.audio[wrong][start:start + CLIP, BEAT].copy())
        out["seq"] = torch.tensor(k)
        return out


class MusicFlow(nn.Module):
    """A RhythmFlow with a per-frame audio input. Same call signature as RhythmFlow;
    the audio for the next call is set with `set_audio`."""

    def __init__(self, base, d_audio=256):
        super().__init__()
        self.base, self.encoder = base, base.encoder
        self.enc = nn.Sequential(nn.Conv1d(AUDIO_DIM, d_audio, 9, padding=4), nn.GELU(),
                                 nn.Conv1d(d_audio, d_audio, 9, padding=4), nn.GELU())
        self.null = nn.Parameter(torch.zeros(d_audio))
        self.gates = nn.ModuleList(nn.Linear(d_audio, base.d) for _ in base.blocks)
        for g in self.gates:
            nn.init.zeros_(g.weight); nn.init.zeros_(g.bias)
        self._audio = self._drop = None

    def set_audio(self, audio, drop=None):
        """audio [B,T,39] or None for no music; drop [B] bool marks clips given no music."""
        self._audio, self._drop = audio, drop

    def encode(self, x1, sk):
        return self.base.encode(x1, sk)

    def forward(self, x_t, t, sk, codes, obs, kf, drop_act=None):
        b = self.base
        B, T, J, _ = x_t.shape
        m = kf[:, :, None, None].expand(B, T, J, 1)
        h = b.inp(torch.cat([x_t, obs, m], -1)) + b.skel(sk["name_ids"], sk["offsets"], T)
        if codes is None:
            act = b.null_act.expand(B, T, b.d)
        else:
            act = b.act_mlp(codes).repeat_interleave(CHUNK, dim=1)
            if drop_act is not None:
                act = torch.where(drop_act[:, None, None], b.null_act.expand_as(act), act)
        cond = (b.t_mlp(sinusoidal(t, b.d))[:, None] + act)[:, :, None]

        if self._audio is None:
            a = self.null.expand(B, T, -1)
        else:
            a = self.enc(self._audio.transpose(1, 2)).transpose(1, 2)
            if self._drop is not None:
                a = torch.where(self._drop[:, None, None], self.null.expand_as(a), a)
        for blk, gate in zip(b.blocks, self.gates):
            h = h + gate(a)[:, :, None]
            h = blk(h, cond, sk["dist"], sk["rel"], sk["jmask"])
        return b.out(h) * sk["jmask"][:, None, :, None]


def bounce(joints):
    """Pelvis vertical velocity per frame, z-scored over the clip. joints [T,J,3]."""
    y = lowpass(joints[:, 0, 1])
    v = np.gradient(y)
    return (v - v.mean()) / (v.std() + 1e-9)


def lock_depth(signals, beats):
    """Beat-triggered average depth, pooled over one sequence's windows.

    signals, beats: lists of [T] arrays (one per window). Returns max-min of the
    mean signal across lags around each beat; larger means more tightly locked.
    """
    acc = []
    for s, b in zip(signals, beats):
        for t in np.flatnonzero(b):
            if 10 <= t < len(s) - 10:
                acc.append(s[t + LAGS])
    return float(np.ptp(np.mean(acc, 0))) if len(acc) >= 6 else np.nan


@torch.no_grad()
def evaluate(model, dl, stats, dev, steps=10, amp=True):
    """Fixed latent actions, three musics. Returns per-dataset median lock depths."""
    model.eval()
    rows = {}        # seq -> dict of lists
    for b in dl:
        b = {k: v.to(dev) for k, v in b.items()}
        sk = {k: b[k] for k in st.SK_KEYS}
        codes, _ = model.encode(b["x"], sk)
        gen = {}
        torch.manual_seed(0)
        for name, audio in [("own", b["audio"]), ("wrong", b["wrong_audio"]), ("none", None)]:
            model.set_audio(audio)
            torch.manual_seed(1234)                       # same noise for all three
            x = st.sample(model, b, codes, steps)
            gen[name] = decode(x, stats, b["offsets"], b["parents"]).cpu().numpy()
        gen["real"] = decode(b["x"], stats, b["offsets"], b["parents"]).cpu().numpy()
        for i in range(len(b["seq"])):
            r = rows.setdefault(int(b["seq"][i]), dict(ds=int(b["dataset"][i]), ob=[], wb=[],
                                                       real=[], own=[], wrong=[], none=[]))
            r["ob"].append(b["beats"][i].cpu().numpy()); r["wb"].append(b["wrong_beats"][i].cpu().numpy())
            for k in ("real", "own", "wrong", "none"):
                r[k].append(bounce(gen[k][i]))
    model.set_audio(None)
    model.train()
    out = {}
    for r in rows.values():
        d = out.setdefault(r["ds"], {k: [] for k in ("real/A", "real/B", "own/A", "own/B",
                                                     "wrong/B", "wrong/A", "none/A")})
        d["real/A"].append(lock_depth(r["real"], r["ob"])); d["real/B"].append(lock_depth(r["real"], r["wb"]))
        d["own/A"].append(lock_depth(r["own"], r["ob"])); d["own/B"].append(lock_depth(r["own"], r["wb"]))
        d["wrong/B"].append(lock_depth(r["wrong"], r["wb"])); d["wrong/A"].append(lock_depth(r["wrong"], r["ob"]))
        d["none/A"].append(lock_depth(r["none"], r["ob"]))
    return {ds: {k: float(np.nanmedian(v)) for k, v in d.items()} | {"n": len(d["real/A"])}
            for ds, d in out.items()}


def show(res, held):
    print("    bounce locking (A = the clip's own track, B = another track); higher = tighter")
    print(f"    {'dataset':11s} {'n':>3s} | {'real motion':>13s} | {'music A given':>13s} | "
          f"{'music B given':>13s} | {'no music':>8s}")
    print(f"    {'':11s} {'':>3s} | {'to A':>6s} {'to B':>6s} | {'to A':>6s} {'to B':>6s} | "
          f"{'to B':>6s} {'to A':>6s} | {'to A':>8s}")
    for ds in sorted(res):
        r = res[ds]
        tag = "*" if DATASETS[ds] in held else ""
        print(f"    {DATASETS[ds] + tag:11s} {r['n']:3d} | {r['real/A']:6.2f} {r['real/B']:6.2f} | "
              f"{r['own/A']:6.2f} {r['own/B']:6.2f} | {r['wrong/B']:6.2f} {r['wrong/A']:6.2f} | "
              f"{r['none/A']:8.2f}", flush=True)


def adapter_main():
    """Music as a timing signal, added to a trained RhythmFlow by a small adapter."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--data", default="data/processed/unified")
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--audio-drop", type=float, default=0.3)
    ap.add_argument("--unfreeze", action="store_true", help="also train the generator, at lr/10")
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--eval-splits", nargs="+", default=["val", "test"],
                    help="val alone has too few music sequences to measure locking")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    store = Store(args.data)
    stats = {k: torch.tensor(v, device=dev) for k, v in store.stats.items()}
    base, step0, targs = load(args.ckpt, len(store.vocab), dev)
    held = targs.get("exclude", [])
    model = MusicFlow(base).to(dev)
    for p in base.parameters():
        p.requires_grad_(args.unfreeze)
    adapter = [p for n, p in model.named_parameters() if not n.startswith(("base.", "encoder."))]
    groups = [{"params": adapter, "lr": args.lr}]
    if args.unfreeze:
        groups.append({"params": [p for p in base.parameters()], "lr": args.lr / 10})
    opt = torch.optim.AdamW(groups, weight_decay=0.01)
    scaler = torch.amp.GradScaler(enabled=dev.type == "cuda")

    tr = MusicClips(store, "train", exclude=held, train=True)
    va = MusicClips(store, tuple(args.eval_splits), train=False)
    va.a_mean, va.a_std = tr.a_mean, tr.a_std
    tl = DataLoader(tr, batch_size=args.batch_size, num_workers=args.workers, drop_last=True,
                    persistent_workers=args.workers > 0,
                    worker_init_fn=lambda w: np.random.seed((torch.initial_seed() + w) % 2**32))
    vl = DataLoader(va, batch_size=48, shuffle=False, num_workers=0)
    hours = sum(l for _, l, _ in tr.items) / 108000
    print(f"generator step {step0}, held out {held or 'nothing'} | adapter "
          f"{sum(p.numel() for p in adapter) / 1e6:.2f} M params, generator "
          f"{'trainable' if args.unfreeze else 'frozen'} | {len(tr.items)} music sequences "
          f"({hours:.1f} h) for training, {len(va)} eval windows", flush=True)

    largs = SimpleNamespace(keyframes=1, act_drop=targs["act_drop"], amp=1, w_pos=targs["w_pos"],
                            w_vel=targs["w_vel"], w_skate=targs["w_skate"])
    print("  before any training (adapter is zero, so all three musics are the same model):")
    show(evaluate(model, vl, stats, dev), held)

    step, t0 = 0, time.time()
    model.train()
    while step < args.steps:
        for batch in tl:
            batch = {k: v.to(dev, non_blocking=True) for k, v in batch.items()}
            drop = torch.rand(len(batch["x"]), device=dev) < args.audio_drop
            model.set_audio(batch["audio"], drop)
            L = st.losses(model, batch, largs, stats, train=True)
            for g, base_lr in zip(opt.param_groups, [args.lr, args.lr / 10]):
                g["lr"] = base_lr * min(1.0, (step + 1) / 300)
            opt.zero_grad(set_to_none=True)
            scaler.scale(L["total"]).backward()
            scaler.unscale_(opt)
            gn = torch.nn.utils.clip_grad_norm_([q for g in opt.param_groups for q in g["params"]], 1.0)
            scaler.step(opt); scaler.update()
            step += 1
            if step % 200 == 0:
                print(f"step {step:6d} | total {L['total']:.4f} v {L['v']:.4f} vel {L['vel']:.6f} "
                      f"| gn {gn:.3f} | {(time.time() - t0) / 60:.1f} min", flush=True)
            if step % args.eval_every == 0 or step == args.steps:
                show(evaluate(model, vl, stats, dev), held)
                torch.save({"adapter": {k: v for k, v in model.state_dict().items()
                                        if not k.startswith(("base.", "encoder."))},
                            "base": base.state_dict() if args.unfreeze else None,
                            "a_mean": tr.a_mean, "a_std": tr.a_std, "step": step,
                            "generator_step": step0, "args": vars(args)}, f"{args.out}/music.pt")
            if step >= args.steps:
                break
    print(f"saved {args.out}/music.pt")


# ======================================================================
# steering by noise optimisation and by phase alignment
# ======================================================================
SIN, COS = 37, 38          # beat-phase channels of the audio features


def pooled_amplitude(joints, audio):
    """Beat-synchronous amplitude of the bounce over all windows of one sequence.

    joints [W,T,J,3], audio [W,T,39] -> scalar. Differentiable. The magnitude is
    taken after pooling, so the windows must share one phase lag to score.
    """
    y = joints[:, :, 0, 1]
    y = F.avg_pool1d(y[:, None], 5, 1, 2, count_include_pad=False)[:, 0]   # ~6 Hz low-pass
    v = y[:, 2:] - y[:, :-2]
    v = (v - v.mean(1, keepdim=True)) / (v.std(1, keepdim=True) + 1e-6)
    s, c = audio[:, 1:-1, SIN], audio[:, 1:-1, COS]
    return torch.sqrt((v * (c - c.mean())).mean() ** 2 + (v * (s - s.mean())).mean() ** 2 + 1e-8)


def integrate(model, x0, batch, codes, steps, grad):
    sk = {k: batch[k] for k in st.SK_KEYS}
    B, T = x0.shape[:2]
    fm = st.feature_mask(batch["jmask"])
    kf = torch.zeros(B, T, device=x0.device)
    obs = torch.zeros_like(x0)
    x = x0 * fm
    for i in range(steps):
        t = torch.full((B,), i / steps, device=x.device)
        with torch.set_grad_enabled(grad):
            v = model(x, t, sk, codes, obs, kf).float() * fm
        x = x + v / steps
    return x


def guide(model, x0, batch, codes, stats, audio, steps, iters, lr, target, anchor):
    """Optimise one sequence's starting noise so its motion locks to `audio`."""
    z = x0.clone().requires_grad_(True)
    opt = torch.optim.Adam([z], lr=lr)
    for _ in range(iters):
        x = integrate(model, z, batch, codes, steps, grad=True)
        amp = pooled_amplitude(decode(x, stats, batch["offsets"], batch["parents"]), audio)
        if amp.item() >= target:
            break
        loss = (target - amp) ** 2 + anchor * ((z - x0) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        return integrate(model, z.detach(), batch, codes, steps, grad=False)


def speed_signal(j, idx=None):
    """z-scored, low-passed mean joint speed for a clip. j [T,J,3] numpy."""
    p = lowpass(j if idx is None else j[:, idx])
    v = np.linalg.norm(np.gradient(p, axis=0), axis=-1).mean(1)
    return (v - v.mean()) / (v.std() + 1e-9)


def bounce_signal(joints):
    """z-scored, low-passed pelvis vertical velocity per window. [W,T,J,3] -> [W,T-2]."""
    y = joints[:, :, 0, 1]
    y = F.avg_pool1d(y[:, None], 5, 1, 2, count_include_pad=False)[:, 0]
    v = y[:, 2:] - y[:, :-2]
    return (v - v.mean(1, keepdim=True)) / (v.std(1, keepdim=True) + 1e-6)


def shift_frames(x, delta):
    """Delay each window by its own whole number of frames, holding the edge frame."""
    T = x.shape[1]
    idx = (torch.arange(T, device=x.device)[None] + delta[:, None]).clamp(0, T - 1)
    return torch.gather(x, 1, idx.view(*idx.shape, *([1] * (x.dim() - 2))).expand_as(x))


@torch.no_grad()
def phase_align(x, batch, stats, audio, max_shift=8):
    """Signal-processing alternative to optimisation: a discrete phase-locked loop.

    Each window already bounces; what generated motion lacks is a COMMON phase
    across windows. By the shift theorem a delay of d frames turns the phase of a
    component at the beat frequency by 2*pi*d/period. So: measure each window's
    phase against the beat, and delay each window by the few frames (at most
    half a beat) that bring it to the sequence's common phase. No network passes,
    no gradients, and the poses themselves are untouched, only their timing.
    """
    v = bounce_signal(decode(x, stats, batch["offsets"], batch["parents"]))
    s, c = audio[:, 1:-1, SIN], audio[:, 1:-1, COS]
    ph = torch.complex(c - c.mean(), -(s - s.mean()))               # exp(-i*theta), centred
    deltas = torch.arange(-max_shift, max_shift + 1, device=x.device)
    # a[w, d]: projection of window w, delayed by d, onto the beat phasor
    a = torch.stack([(shift_frames(v, torch.full((len(v),), int(d), device=x.device)) * ph).mean(1)
                     for d in deltas], 1)
    choice = torch.full((len(v),), max_shift, device=x.device)      # start from zero delay
    for _ in range(3):
        cur = a[torch.arange(len(v)), choice]
        u = cur.sum() / cur.sum().abs().clamp(min=1e-8)             # the common phase
        score = (a * u.conj()).real - 0.002 * deltas.abs()[None]
        choice = score.argmax(1)
    return shift_frames(x, deltas[choice]), deltas[choice]


def tempo_band(signals, beats, lo=0.85, hi=1.15, nfft=256):
    """Share of the bounce's power near a track's beat frequency.

    signals: list of [T] windows; beats: list of [T] beat one-hots for the track.
    """
    gaps = np.concatenate([np.diff(np.flatnonzero(b)) for b in beats if b.sum() >= 2] or [[]])
    if len(gaps) < 2:
        return np.nan, np.nan
    f = 1.0 / np.median(gaps)                                       # cycles per frame
    P = np.mean([np.abs(np.fft.rfft(s * np.hanning(len(s)), nfft)) ** 2 for s in signals], 0)
    fr = np.fft.rfftfreq(nfft)
    band = (fr >= lo * f) & (fr <= hi * f)
    total = (fr >= 0.5 / 30) & (fr <= 6.0 / 30)
    return float(P[band].sum() / P[total].sum()), f * 30 * 60


def steer_main():
    """Training-free music timing: steer sampling toward the beat in the frequency domain."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", default="data/processed/unified")
    ap.add_argument("--splits", nargs="+", default=["val", "test"])
    ap.add_argument("--max-seqs", type=int, default=12)
    ap.add_argument("--windows", type=int, default=5)
    ap.add_argument("--steps", type=int, default=5)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--lr", type=float, default=0.02)
    ap.add_argument("--anchor", type=float, default=0.5,
                    help="weight tying the optimised noise to its starting point")
    ap.add_argument("--target", type=float, default=0.0,
                    help="amplitude to reach; 0 = the median of real dance on its own track")
    args = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    store = Store(args.data)
    stats = {k: torch.tensor(v, device=dev) for k, v in store.stats.items()}
    model, step, targs = load(args.ckpt, len(store.vocab), dev)
    for p in model.parameters():
        p.requires_grad_(False)
    held = targs.get("exclude", [])
    ds = MusicClips(store, tuple(args.splits), train=False, windows=args.windows,
                       max_seqs=args.max_seqs)
    groups = {}
    for i, (k, _, _) in enumerate(ds.plan):                # one batch = one sequence
        groups.setdefault(k, []).append(i)
    groups = [g for g in groups.values() if len(g) >= 2]
    dl = DataLoader(ds, batch_sampler=groups)

    # The level real dance reaches on its own music, and on someone else's.
    real = {"own": [], "wrong": []}
    with torch.no_grad():
        for b in dl:
            j = decode(b["x"].to(dev), stats, b["offsets"].to(dev), b["parents"].to(dev))
            real["own"].append(pooled_amplitude(j, b["audio"].to(dev)).item())
            real["wrong"].append(pooled_amplitude(j, b["wrong_audio"].to(dev)).item())
    target = args.target or float(np.median(real["own"]))
    print(f"generator step {step} (never trained on music) | {len(groups)} sequences, "
          f"{sum(len(g) for g in groups)} windows | held out of training: {held or 'nothing'}")
    print(f"real dance, pooled beat amplitude per sequence: own track "
          f"{np.median(real['own']):.3f}, another track {np.median(real['wrong']):.3f} "
          f"(own > other in {np.mean(np.array(real['own']) > np.array(real['wrong'])) * 100:.0f}%)")
    print(f"target {target:.3f} | anchor {args.anchor} | lr {args.lr} | up to {args.iters} iterations "
          f"x {args.steps} sampler steps", flush=True)

    rows, amps, keep, qual, shifts = [], {}, {}, {}, []
    for bi, b in enumerate(dl):
        b = {k: v.to(dev) for k, v in b.items()}
        sk = {k: b[k] for k in st.SK_KEYS}
        with torch.no_grad():
            codes, ids_in = model.encode(b["x"], sk)
            j_real = decode(b["x"], stats, b["offsets"], b["parents"])
        torch.manual_seed(100 + bi)
        x0 = torch.randn_like(b["x"])
        with torch.no_grad():
            out = {"plain": integrate(model, x0, b, codes, args.steps, grad=False)}
        for name, audio in [("toA", b["audio"]), ("toB", b["wrong_audio"])]:
            out[name] = guide(model, x0, b, codes, stats, audio, args.steps, args.iters, args.lr,
                              target, args.anchor)
        out["alignA"], dA = phase_align(out["plain"], b, stats, b["audio"])
        out["alignB"], dB = phase_align(out["plain"], b, stats, b["wrong_audio"])
        # control: can delays alone make REAL motion look locked to a track it was not danced to?
        out["realB"], _ = phase_align(b["x"], b, stats, b["wrong_audio"])
        shifts.append(torch.cat([dA, dB]).abs().float().cpu())
        with torch.no_grad():
            J = {k: decode(v, stats, b["offsets"], b["parents"]) for k, v in out.items()}
            J["real"] = j_real
            jm = b["jmask"][:, None, :]
            acc = lambda j: ((j[:, 2:] - 2 * j[:, 1:-1] + j[:, :-2]).norm(dim=-1) * jm).sum((1, 2))
            vy = lambda j: (j[:, 1:, 0, 1] - j[:, :-1, 0, 1]).std(1)
            for k, j in J.items():
                amps.setdefault(k + "/A", []).append(pooled_amplitude(j, b["audio"]).item())
                amps.setdefault(k + "/B", []).append(pooled_amplitude(j, b["wrong_audio"]).item())
                qual.setdefault(k, []).append(torch.stack(
                    [acc(j) / acc(j_real).clamp(min=1e-8), vy(j) / vy(j_real).clamp(min=1e-8)], 1).cpu())
            for k, v in out.items():        # did the move survive? read the actions back
                keep.setdefault(k, []).append((model.encode(v, sk)[1] == ids_in).float().mean(1).cpu())
            keep.setdefault("real", []).append(torch.ones(len(b["x"])))
            moved = np.mean([(((J[k] - J["plain"]).norm(dim=-1) * jm).sum((1, 2))
                              / (jm.sum((1, 2)) * J[k].shape[1]) * 100).mean().item()
                             for k in ("toA", "toB")])
        Jn = {k: v.cpu().numpy() for k, v in J.items()}
        feet = b["feet"].cpu().numpy()
        r = dict(ds=int(b["dataset"][0]), moved=moved, ob=list(b["beats"].cpu().numpy()),
                 wb=list(b["wrong_beats"].cpu().numpy()))
        for k, j in Jn.items():
            r[k + ":bounce"] = [bounce(x) for x in j]
            r[k + ":feet"] = [speed_signal(x, f) for x, f in zip(j, feet)]
            r[k + ":body"] = [speed_signal(x) for x in j]
        rows.append(r)
        if bi % 6 == 0:
            print(f"  sequence {bi + 1}/{len(groups)}", flush=True)

    METHODS = [("real", "real motion", "ob", "wb"), ("plain", "unguided", "ob", "wb"),
               ("toA", "optimised to A", "ob", "wb"), ("toB", "optimised to B", "wb", "ob"),
               ("alignA", "phase-aligned to A", "ob", "wb"), ("alignB", "phase-aligned to B", "wb", "ob"),
               ("realB", "REAL aligned to B (control)", "wb", "ob")]
    med = lambda k: float(np.median(amps[k]))
    print("\npooled beat amplitude per sequence, median (given track / the other track):")
    for k, name, tgt, _ in METHODS:
        g, o = ("A", "B") if tgt == "ob" else ("B", "A")
        wins = np.mean(np.array(amps[f"{k}/{g}"]) > np.array(amps[f"{k}/{o}"])) * 100
        print(f"  {name:28s} {med(f'{k}/{g}'):6.3f} / {med(f'{k}/{o}'):6.3f}   given track wins in {wins:3.0f}%")

    print("\nper-sequence locking by beat-triggered average: to the given track / to the other track")
    dss = sorted({r["ds"] for r in rows})
    for sig, note in [("bounce", "used by both methods"), ("feet", "NOT used"), ("body", "NOT used")]:
        print(f"\n  {sig} ({note})")
        print(f"  {'':28s} " + " ".join(f"{DATASETS[d] + ('*' if DATASETS[d] in held else ''):>13s}" for d in dss))
        for k, name, tgt, oth in METHODS:
            cells = []
            for d in dss:
                rs = [r for r in rows if r["ds"] == d]
                m = lambda beats: np.nanmedian([lock_depth(r[f"{k}:{sig}"], r[beats]) for r in rs])
                cells.append(f"{m(tgt):5.2f} / {m(oth):4.2f}")
            print(f"  {name:28s} " + " ".join(f"{c:>13s}" for c in cells))

    print("\ndoes the bounce run at the music's tempo? share of bounce power within 15% of a track's beat rate")
    print("  (only sequences whose two tracks differ in tempo by more than 12%)")
    for k, name in [("real", "real motion"), ("plain", "unguided")]:
        own, oth = [], []
        for r in rows:
            a, fa = tempo_band(r[f"{k}:bounce"], r["ob"])
            b_, fb = tempo_band(r[f"{k}:bounce"], r["wb"])
            if np.isfinite(a) and np.isfinite(b_) and abs(fa - fb) / fa > 0.12:
                own.append(a); oth.append(b_)
        print(f"  {name:16s} own tempo {np.mean(own) * 100:4.1f}%   other tempo {np.mean(oth) * 100:4.1f}%   "
              f"({len(own)} sequences)")

    print("\nis it still the same move, and still natural? (all windows)")
    print(f"  {'':28s} {'actions kept':>12s} {'acceleration':>12s} {'bounce size':>11s}")
    for k, name, _, _ in METHODS:
        q = torch.cat(qual[k])
        print(f"  {name:28s} {torch.cat(keep[k]).mean() * 100:11.0f}% {q[:, 0].median():11.2f}x "
              f"{q[:, 1].median():10.2f}x")
    print("  actions kept: share of the four input actions recovered when the result is re-encoded.")
    print("  acceleration and bounce size are relative to the real clip.")
    print(f"  optimisation moved the motion {np.mean([r['moved'] for r in rows]):.1f} cm per joint from the "
          f"unguided sample; phase alignment delayed windows by {torch.cat(shifts).mean():.1f} frames on average.")
    print("\n* held out of training")


# ======================================================================
# sound-shaped noise
# ======================================================================
BEAT_CHANNELS = [35, 36, 37, 38]        # time since / until a beat, sin and cos of beat phase
RAMP_CHANNELS = [35, 36]                # sawtooth ramps: they jump at every beat
PHASE_CHANNELS = [37, 38]               # smooth sinusoids at the beat rate


def sound_noise(audio, proj, fm):
    """Audio [W,T,C] -> a noise-shaped tensor [W,T,J,9] with unit variance per channel.

    Standardised over the WHOLE sequence, not per window, so the same sound gives
    the same value wherever it occurs.
    """
    g = (audio @ proj).view(*audio.shape[:2], *fm.shape[2:])
    g = (g - g.mean((0, 1), keepdim=True)) / (g.std((0, 1), keepdim=True) + 1e-6)
    return g * fm


def self_similarity(x):
    """Cosine self-similarity of a [N,D] sequence, features standardised over time."""
    x = (x - x.mean(0)) / (x.std(0) + 1e-6)
    x = x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-9)
    return x @ x.T


def symmetry(motion, audio, gap=15):
    """Correlation between the motion's and the music's self-similarity, ignoring
    frames closer than `gap` (neighbouring frames are similar in both trivially)."""
    A, M = self_similarity(audio), self_similarity(motion)
    i, j = np.triu_indices(len(A), gap)
    return float(np.corrcoef(A[i, j], M[i, j])[0, 1])


def noise_main():
    """Sound-shaped noise: let the starting noise be a function of the audio."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", default="data/processed/unified")
    ap.add_argument("--splits", nargs="+", default=["val", "test"])
    ap.add_argument("--max-seqs", type=int, default=30)
    ap.add_argument("--windows", type=int, default=5)
    ap.add_argument("--steps", type=int, default=5)
    ap.add_argument("--mix", type=float, nargs="+", default=[0.3],
                    help="share of the noise taken from the sound (as an amplitude), all features")
    ap.add_argument("--beat-mix", type=float, nargs="+", default=[0.1, 0.2, 0.3, 0.5],
                    help="the same, for beat-only variants")
    args = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    store = Store(args.data)
    stats = {k: torch.tensor(v, device=dev) for k, v in store.stats.items()}
    model, step, targs = load(args.ckpt, len(store.vocab), dev)
    held = targs.get("exclude", [])
    ds = MusicClips(store, tuple(args.splits), train=False, windows=args.windows,
                       max_seqs=args.max_seqs)
    groups = {}
    for i, (k, _, _) in enumerate(ds.plan):
        groups.setdefault(k, []).append(i)
    groups = [g for g in groups.values() if len(g) >= 3]
    dl = DataLoader(ds, batch_sampler=groups)

    gen = torch.Generator(device="cpu").manual_seed(0)
    n_tok = store.maxj * 9
    proj_all = (torch.randn(AUDIO_DIM, n_tok, generator=gen) / AUDIO_DIM ** 0.5).to(dev)
    def only(channels):
        p = torch.zeros_like(proj_all)
        p[channels] = proj_all[channels]
        return p

    proj_beat, proj_phase, proj_ramp = only(BEAT_CHANNELS), only(PHASE_CHANNELS), only(RAMP_CHANNELS)

    variants = [("plain", "ordinary noise", None, 0.0, "A")]
    for a in args.mix:
        variants += [(f"all{a}A", f"all features, {a:.1f}, track A", proj_all, a, "A"),
                     (f"all{a}B", f"all features, {a:.1f}, track B", proj_all, a, "B")]
    # The ramps jump at every beat, so locking from them could be a twitch on the beat
    # and not a rhythm. The smooth phase channels alone separate the two.
    for a in args.beat_mix:
        variants += [(f"phase{a}A", f"smooth beat phase, {a:.2f}, track A", proj_phase, a, "A"),
                     (f"phase{a}B", f"smooth beat phase, {a:.2f}, track B", proj_phase, a, "B")]
    mid = args.beat_mix[len(args.beat_mix) // 2]
    variants += [(f"ramp{mid}A", f"beat ramps (jumpy), {mid:.2f}, track A", proj_ramp, mid, "A"),
                 (f"beat{mid}A", f"all four beat channels, {mid:.2f}, track A", proj_beat, mid, "A")]
    print(f"generator step {step} (never trained on music) | {len(groups)} sequences, "
          f"{sum(len(g) for g in groups)} windows, {args.steps} sampler steps | "
          f"held out of training: {held or 'nothing'}", flush=True)

    rows = []
    for bi, b in enumerate(dl):
        b = {k: v.to(dev) for k, v in b.items()}
        sk = {k: b[k] for k in st.SK_KEYS}
        fm = st.feature_mask(b["jmask"])
        with torch.no_grad():
            codes, ids_in = model.encode(b["x"], sk)
            torch.manual_seed(100 + bi)
            eps = torch.randn_like(b["x"]) * fm
            out = {}
            for key, _, proj, a, track in variants:
                x0 = eps
                if proj is not None:
                    audio = b["audio"] if track == "A" else b["wrong_audio"]
                    x0 = (1 - a * a) ** 0.5 * eps + a * sound_noise(audio, proj, fm)
                out[key] = integrate(model, x0, b, codes, args.steps, grad=False)
            J = {k: decode(v, stats, b["offsets"], b["parents"]) for k, v in out.items()}
            J["real"] = decode(b["x"], stats, b["offsets"], b["parents"])
            jm = b["jmask"][:, None, :]
            acc = lambda j: ((j[:, 2:] - 2 * j[:, 1:-1] + j[:, :-2]).norm(dim=-1) * jm).sum((1, 2))
            vy = lambda j: (j[:, 1:, 0, 1] - j[:, :-1, 0, 1]).std(1)
            r = dict(ds=int(b["dataset"][0]), ob=list(b["beats"].cpu().numpy()),
                     wb=list(b["wrong_beats"].cpu().numpy()))
            aA = b["audio"][..., :35].flatten(0, 1).cpu().numpy()
            aB = b["wrong_audio"][..., :35].flatten(0, 1).cpu().numpy()
            n = int(b["jmask"][0].sum())
            feet = b["feet"].cpu().numpy()
            for k, j in J.items():
                jn = j.cpu().numpy()
                pose = (jn[:, :, :n] - jn[:, :, :1]).reshape(-1, n * 3)       # root-relative pose
                r[k] = dict(
                    bounce=[bounce(x) for x in jn],
                    feet=[speed_signal(x, f) for x, f in zip(jn, feet)],
                    body=[speed_signal(x) for x in jn],
                    symA=symmetry(pose, aA), symB=symmetry(pose, aB),
                    acc=(acc(j) / acc(J["real"]).clamp(min=1e-8)).median().item(),
                    vy=(vy(j) / vy(J["real"]).clamp(min=1e-8)).median().item(),
                    keep=1.0 if k == "real" else
                    (model.encode(out[k], sk)[1] == ids_in).float().mean().item())
        rows.append(r)
        if bi % 15 == 0:
            print(f"  sequence {bi + 1}/{len(groups)}", flush=True)

    def line(key, name, track):
        tgt, oth = ("ob", "wb") if track == "A" else ("wb", "ob")
        sym_t, sym_o = ("symA", "symB") if track == "A" else ("symB", "symA")
        cells = []
        for sig in ("bounce", "feet", "body"):
            a = np.nanmedian([lock_depth(r[key][sig], r[tgt]) for r in rows])
            o = np.nanmedian([lock_depth(r[key][sig], r[oth]) for r in rows])
            cells.append(f"{a:4.2f}/{o:4.2f}")
        tb = [(tempo_band(r[key]["bounce"], r[tgt]), tempo_band(r[key]["bounce"], r[oth])) for r in rows]
        tb = [(x[0], y[0]) for x, y in tb
              if np.isfinite(x[0]) and np.isfinite(y[0]) and abs(x[1] - y[1]) / x[1] > 0.12]
        tempo = f"{np.mean([t[0] for t in tb]) * 100:4.1f}/{np.mean([t[1] for t in tb]) * 100:4.1f}"
        sym = f"{np.mean([r[key][sym_t] for r in rows]):+.3f}/{np.mean([r[key][sym_o] for r in rows]):+.3f}"
        m = lambda f: np.mean([r[key][f] for r in rows])
        return (f"  {name:34s} {cells[0]:>10s} {cells[1]:>10s} {cells[2]:>10s} {tempo:>10s} {sym:>14s} "
                f"{m('keep') * 100:5.0f}% {m('acc'):5.2f}x {m('vy'):5.2f}x")

    print("\nevery pair is: for the track that shaped the noise / for the other track")
    print(f"  {'':34s} {'bounce':>10s} {'feet':>10s} {'body':>10s} {'tempo %':>10s} {'symmetry':>14s} "
          f"{'kept':>6s} {'accel':>6s} {'bounce':>6s}")
    print(f"  {'':34s} {'lock':>10s} {'lock':>10s} {'lock':>10s} {'of power':>10s} {'with music':>14s} "
          f"{'':>6s} {'':>6s} {'size':>6s}")
    print(line("real", "real motion (its own track is A)", "A"))
    for key, name, _, _, track in variants:
        print(line(key, name, track))
    print("\n  lock: beat-triggered depth, higher = tighter.  tempo: share of bounce power within 15% of")
    print("  the track's beat rate (pairs whose tempos differ by >12%).  symmetry: correlation between the")
    print("  music's self-similarity and the motion's.  kept: input actions recovered on re-encoding.")
    print("  accel and bounce size are relative to the real clip.")
    for d in sorted({r["ds"] for r in rows}):
        print(f"  {DATASETS[d]}{'*' if DATASETS[d] in held else ''}: {sum(r['ds'] == d for r in rows)} sequences")
    print("  * held out of training")


if __name__ == "__main__":
    commands = {"noise": noise_main, "steer": steer_main, "adapter": adapter_main}
    if len(sys.argv) < 2 or sys.argv[1] not in commands:
        sys.exit("usage: python experiments/music.py {noise|steer|adapter} [options]")
    commands[sys.argv.pop(1)]()
