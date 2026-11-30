"""Language: from a prompt to latent actions.

The generator (model.py) turns latent actions into motion, but at use time there
is no real clip to read actions from. This module supplies them from text, in
three parts that share one vocabulary (the captions of kinematics.py):

  codes     read the generator's latent actions for every measured 2-second
            window of the training data. They are what the prior is trained on,
            and they belong to the checkpoint they were read from.

  finetune  the prior. Phi-4-mini is fine-tuned to WRITE the four actions of a
            window, given its caption and optionally the preceding window's
            actions and the music, the way MotionGPT writes motion tokens and
            LAPA writes latent actions. All 3.8 B weights stay frozen in half
            precision; what trains is low-rank adapters on every attention
            projection, a 65-row action embedding, a 64-way action head and a
            small audio encoder. The model's own vocabulary is untouched.
            Each input is dropped at random in training (text 15%, music 30%,
            preceding actions 50%), so any subset works at use time and the
            text can be amplified by guidance.

  plan      the planner. A frozen copy of the same language model rewrites a
            free-form instruction ("a tired robot warming up, then dancing
            hard") into one caption per 2 seconds, using only phrases the prior
            was trained on. Every line it writes is snapped to a known phrase.

    python src/language.py codes --ckpt runs/bridge_loo/last.pt --tag bridge_loo
    python src/language.py finetune --codes bridge_loo --out runs/lm_bridge_loo --exclude motorica
    python src/language.py plan "sneak across the room like a cat, then jump" --seconds 8
"""
import argparse, difflib, json, math, os, re, sys, time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kinematics as kin
from kinematics import NAMES, percentile

N_CODES, N_CHUNK, AUDIO_DIM, WIN, STRIDE = 64, 4, 35, 60, 15
MUSIC = {"aistpp": "data/processed/audio_30fps", "finedance": "data/processed/unified/audio/finedance",
         "motorica": "data/processed/unified/audio/motorica"}
BEAT = 34                # beat one-hot channel of the 35-d audio features
MODEL = "weights/Phi-4-mini-instruct"
SYSTEM = ("You are a choreographer. Read the description of a two-second movement "
          "and respond with its four motion action codes.")
DROP = (0.15, 0.30, 0.50)       # text, music, preceding actions


# ==================================================================== data
def beat_features(a):
    """[T,35] audio features -> [T,39]: adds time since / until a beat and beat phase."""
    T = len(a)
    b, t = np.flatnonzero(a[:, BEAT]), np.arange(T)
    extra = np.zeros((T, 4), np.float32)
    if len(b) >= 2:
        prev = b[np.clip(np.searchsorted(b, t, "right") - 1, 0, len(b) - 1)]
        nxt = b[np.clip(np.searchsorted(b, t, "left"), 0, len(b) - 1)]
        phase = np.clip((t - prev) / np.maximum(nxt - prev, 1), 0, 1)
        extra = np.stack([np.clip(t - prev, 0, 30) / 15, np.clip(nxt - t, 0, 30) / 15,
                          np.sin(2 * np.pi * phase), np.cos(2 * np.pi * phase)], 1)
    return np.concatenate([a, extra.astype(np.float32)], 1)


class Windows(Dataset):
    """One row per measured 2-second window: its caption, audio, latent actions, and the
    actions of the window before it."""

    def __init__(self, root, tag, split, exclude=(), train=True, seed=0,
                 holdout_tail=False, audio_pad=0.0):
        """split 'seen' = the last 15% of each TRAINING sequence: music the model has
        heard, motion it has not. With holdout_tail, training stops short of that
        tail (no overlapping windows), so 'seen' against 'val' separates "the codes
        do not depend on the music" from "it does not transfer to new songs".

        audio_pad: seconds of music given either side of the 2-second window.
        """
        meta = json.load(open(f"{root}/packed/index.json"))
        self.seqs = meta["sequences"]
        d = np.load(f"{root}/packed/dials.npz")
        codes = np.load(f"{root}/packed/codes_{tag}.npy").astype(np.int64)
        seq, start = d["seq"], d["start"]
        pct = percentile(d["raw"], d["quantiles"])
        ds = np.array([self.seqs[i]["dataset"] for i in seq])
        sp = np.array([self.seqs[i]["split"] for i in seq])
        # `level` is ranked inside its own dataset (see kinematics.py)
        k = NAMES.index("level")
        for name in np.unique(ds):
            m, ref = ds == name, (ds == name) & (sp == "train")
            ref = ref if ref.any() else m
            pct[m, k] = np.searchsorted(np.sort(d["raw"][ref, k]), d["raw"][m, k]) / ref.sum()

        L = np.array([self.seqs[i]["length"] for i in seq])
        cut = np.floor(0.85 * (L - WIN)).astype(int)
        if split == "seen":
            keep = (sp == "train") & (start >= cut) & ~np.isin(ds, list(exclude))
        else:
            keep = (sp == split) & ~np.isin(ds, list(exclude) if train else [])
            if holdout_tail and split == "train":
                keep &= start + WIN <= cut
        self.pad = int(round(audio_pad * 30))
        self.rows = np.flatnonzero(keep)
        self.seq, self.start, self.pct, self.codes, self.ds = seq, start, pct, codes, ds
        # previous window = same sequence, 60 frames earlier = 4 rows back
        back = WIN // STRIDE
        prev = np.arange(len(seq)) - back
        ok = (prev >= 0) & (seq[np.clip(prev, 0, None)] == seq) & \
             (start[np.clip(prev, 0, None)] == start - WIN)
        self.prev = np.where(ok, prev, -1)
        self.train, self.rng = train, np.random.default_rng(seed)
        self._audio, self.root = {}, root
        self.audio_stats = None

    def audio(self, e, start):
        d = MUSIC.get(e["dataset"])
        if d is None or not e["music"]:
            return None
        key = (e["dataset"], e["music"])
        if key not in self._audio:
            p = f"{d}/{e['music']}.npy"
            self._audio[key] = np.load(p) if os.path.exists(p) else None
        a = self._audio[key]
        if a is None or start + WIN > len(a):
            return None
        lo, hi = start - self.pad, start + WIN + self.pad
        out = np.zeros((hi - lo, a.shape[1]), np.float32)     # silence beyond the track
        s0, s1 = max(lo, 0), min(hi, len(a))
        out[s0 - lo:s1 - lo] = a[s0:s1]
        return out

    def text(self, r):
        e = self.seqs[self.seq[r]]
        return kin.caption(e["dataset"], e["label"], e["name"], self.pct[r],
                           self.rng if self.train else None)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        e = self.seqs[self.seq[r]]
        a = self.audio(e, int(self.start[r]))
        au = np.zeros((WIN + 2 * self.pad, AUDIO_DIM), np.float32)
        if a is not None:
            m, s = self.audio_stats
            au = ((a - m) / s).astype(np.float32)
        has_prev = bool(self.prev[r] >= 0)
        prev = self.codes[self.prev[r]] if has_prev else np.zeros(N_CHUNK, np.int64)
        return dict(text=self.text(r), audio=torch.from_numpy(au),
                    has_audio=torch.tensor(a is not None), prev=torch.from_numpy(prev),
                    has_prev=torch.tensor(has_prev), codes=torch.from_numpy(self.codes[r]))

    def fit_audio_stats(self, n=3000):
        acc = []
        for r in self.rng.choice(self.rows, min(n, len(self.rows)), replace=False):
            a = self.audio(self.seqs[self.seq[r]], int(self.start[r]))
            if a is not None:
                acc.append(a[::6])
        a = np.concatenate(acc) if acc else np.zeros((2, AUDIO_DIM), np.float32)
        self.audio_stats = (a.mean(0), a.std(0).clip(1e-3))
        return self.audio_stats


# =================================================================== codes
def extract_codes(args):
    """Latent actions for every measured window, saved as packed/codes_<tag>.npy [W,4]."""
    from dataset import Clips, Store
    from model import load
    from train import SK_KEYS

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    store = Store(args.data)
    model, step, _ = load(args.ckpt, len(store.vocab), dev)
    measured = np.load(f"{args.data}/packed/dials.npz")

    ds = Clips(store, "train", train=False, per_dataset=0)   # only used for its window reader
    ds.fixed = list(zip(measured["seq"].tolist(), measured["start"].tolist()))
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers)
    out = []
    with torch.no_grad():
        for i, b in enumerate(dl):
            b = {k: v.to(dev) for k, v in b.items()}
            with torch.autocast("cuda", dtype=torch.float16, enabled=dev.type == "cuda"):
                _, ids = model.encode(b["x"], {k: b[k] for k in SK_KEYS})
            out.append(ids.cpu().numpy().astype(np.int16))
            if i % 200 == 0:
                print(f"  {i * args.batch_size} / {len(ds)}", flush=True)
    codes = np.concatenate(out)
    path = f"{args.data}/packed/codes_{args.tag}.npy"
    np.save(path, codes)
    n = model.encoder.fsq.n_codes
    p = np.bincount(codes.ravel(), minlength=n) / codes.size
    print(f"checkpoint step {step}: {codes.shape} -> {path}")
    print(f"codes used {(p > 0).sum()} of {n}, perplexity "
          f"{np.exp(-(p[p > 0] * np.log(p[p > 0])).sum()):.1f}, "
          f"entropy {-(p[p > 0] * np.log2(p[p > 0])).sum():.2f} bits")


# =================================================================== prior
class LoRA(nn.Module):
    """A frozen linear layer plus a trainable low-rank update."""

    def __init__(self, base, r, alpha):
        super().__init__()
        self.base, self.scale = base, alpha / r
        self.A = nn.Linear(base.in_features, r, bias=False)
        self.B = nn.Linear(r, base.out_features, bias=False)
        nn.init.kaiming_uniform_(self.A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.B.weight)

    def forward(self, x):
        return self.base(x) + self.scale * self.B(self.A(x)).to(x.dtype)


class ActionLM(nn.Module):
    def __init__(self, model_dir=MODEL, r=16, alpha=32, half=True):
        super().__init__()
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(model_dir)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.unk_token or self.tok.eos_token
        lm = AutoModelForCausalLM.from_pretrained(
            model_dir, dtype=torch.float16 if half else torch.float32)
        self.backbone = getattr(lm, lm.base_model_prefix)      # decoder without the vocab head
        for p in self.backbone.parameters():
            p.requires_grad_(False)
        n = 0
        for mod in list(self.backbone.modules()):
            for name, child in list(mod.named_children()):
                if name in ("qkv_proj", "o_proj") and isinstance(child, nn.Linear):
                    setattr(mod, name, LoRA(child, r, alpha))
                    n += 1
        assert n > 0, "no attention projections found to adapt"
        H = self.backbone.config.hidden_size
        scale = self.backbone.get_input_embeddings().weight.float().std().item()
        self.code_emb = nn.Embedding(N_CODES + 1, H)            # last row is the start token
        nn.init.normal_(self.code_emb.weight, std=scale)
        self.audio = nn.Sequential(nn.Conv1d(AUDIO_DIM, 512, 5, 5), nn.GELU(), nn.Conv1d(512, H, 1))
        self.null_audio = nn.Parameter(torch.randn(H) * scale)
        self.null_prev = nn.Parameter(torch.randn(H) * scale)
        self.embed_scale = scale
        self.head = nn.Sequential(nn.LayerNorm(H), nn.Linear(H, N_CODES))
        self.n_lora = n

    def trainable(self):
        return {k: v for k, v in self.state_dict().items()
                if not (k.startswith("backbone.") and ".A." not in k and ".B." not in k)}

    def prefix(self, texts):
        chat = [self.tok.apply_chat_template(
            [{"role": "system", "content": SYSTEM}, {"role": "user", "content": t}],
            tokenize=False, add_generation_prompt=True).removesuffix("<|assistant|>")
            for t in texts]
        return self.tok(chat, return_tensors="pt", padding=True, add_special_tokens=False)

    def forward(self, texts, b, use, codes_in):
        """Logits [B,4,64]. codes_in [B,4] are the actions fed in (start, a1, a2, a3)."""
        dev = self.code_emb.weight.device
        B = len(texts)
        texts = [t if u else "" for t, u in zip(texts, use[:, 0].tolist())]
        enc = self.prefix(texts).to(dev)
        emb = self.backbone.get_input_embeddings()
        E = emb(enc["input_ids"])
        A = self.audio(b["audio"].transpose(1, 2)).transpose(1, 2)
        A = A / A.detach().std().clamp(min=1e-6) * self.embed_scale
        on = (use[:, 1] & b["has_audio"])[:, None, None]
        A = torch.where(on, A, self.null_audio.expand_as(A))
        P = self.code_emb(b["prev"])
        on = (use[:, 2] & b["has_prev"])[:, None, None]
        P = torch.where(on, P, self.null_prev.expand_as(P))
        tail_ids = self.tok("<|assistant|>", add_special_tokens=False, return_tensors="pt")["input_ids"]
        T = emb(tail_ids.to(dev)).expand(B, -1, -1)
        C = self.code_emb(codes_in)
        x = torch.cat([E, A.to(E.dtype), P.to(E.dtype), T, C.to(E.dtype)], 1)
        extra = x.shape[1] - E.shape[1]
        mask = torch.cat([enc["attention_mask"],
                          torch.ones(B, extra, dtype=enc["attention_mask"].dtype, device=dev)], 1)
        h = self.backbone(inputs_embeds=x, attention_mask=mask,
                          use_cache=False).last_hidden_state[:, -N_CHUNK:]
        return self.head(h.float())

    def loss(self, texts, b, use):
        start = torch.full_like(b["codes"][:, :1], N_CODES)
        logits = self.forward(texts, b, use, torch.cat([start, b["codes"][:, :-1]], 1))
        return F.cross_entropy(logits.flatten(0, 1), b["codes"].flatten(), reduction="sum")

    @torch.no_grad()
    def sample(self, texts, b, use, temperature=1.0, guidance=1.0):
        """Draw the four actions. guidance > 1 pushes away from what the model would
        choose WITHOUT the text (it was trained with the text dropped 15% of the time),
        which strengthens the prompt's hold on the actions at no training cost."""
        B = len(texts)
        codes = torch.full((B, N_CHUNK), N_CODES, dtype=torch.long, device=b["prev"].device)
        out = torch.zeros(B, N_CHUNK, dtype=torch.long, device=b["prev"].device)
        for i in range(N_CHUNK):
            logits = self.forward(texts, b, use, codes)[:, i]
            if guidance != 1.0:
                blind = use.clone()
                blind[:, 0] = False
                base = self.forward(texts, b, blind, codes)[:, i]
                logits = base + guidance * (logits - base)
            out[:, i] = torch.multinomial(F.softmax(logits / temperature, -1), 1)[:, 0]
            if i + 1 < N_CHUNK:
                codes[:, i + 1] = out[:, i]
        return out


def collate(items):
    out = {k: torch.stack([it[k] for it in items]) for k in items[0] if k != "text"}
    out["text"] = [it["text"] for it in items]
    return out


def to_dev(b, dev):
    return {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in b.items()}


def bits(model, dl, dev, use_row, max_batches):
    tot, n = 0.0, 0
    model.eval()
    with torch.no_grad():
        for i, b in enumerate(dl):
            if i >= max_batches:
                break
            b = to_dev(b, dev)
            use = torch.tensor(use_row, device=dev).expand(len(b["text"]), 3)
            with torch.autocast("cuda", dtype=torch.float16, enabled=dev.type == "cuda"):
                tot += model.loss(b["text"], b, use).item()
            n += b["codes"].numel()
    model.train()
    return tot / n / math.log(2)


def finetune(args):
    os.makedirs(args.out, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tr = Windows(args.data, args.codes, "train", exclude=args.exclude, train=True)
    stats = tr.fit_audio_stats()
    va = Windows(args.data, args.codes, "val", train=False)
    va.audio_stats = stats

    def reseed(w):                      # otherwise every worker draws the same captions
        torch.utils.data.get_worker_info().dataset.rng = np.random.default_rng(1000 + w)

    tl = DataLoader(tr, batch_size=args.batch_size, shuffle=True, num_workers=args.workers,
                    drop_last=True, collate_fn=collate, worker_init_fn=reseed,
                    persistent_workers=args.workers > 0)
    vl = DataLoader(va, batch_size=64, shuffle=True, num_workers=0, collate_fn=collate,
                    generator=torch.Generator().manual_seed(0))

    model = ActionLM(args.model, r=args.rank, alpha=2 * args.rank, half=dev.type == "cuda").to(dev)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    scaler = torch.amp.GradScaler(enabled=dev.type == "cuda")
    print(f"device {dev} | {len(tr)} train / {len(va)} val windows | adapters on {model.n_lora} "
          f"projections | trainable {sum(p.numel() for p in params) / 1e6:.1f} M of "
          f"{sum(p.numel() for p in model.parameters()) / 1e9:.2f} B", flush=True)

    step, ckpt = 0, os.path.join(args.out, "last.pt")
    if os.path.exists(ckpt):
        s = torch.load(ckpt, map_location=dev, weights_only=False)
        model.load_state_dict(s["model"], strict=False)
        opt.load_state_dict(s["opt"]); scaler.load_state_dict(s["scaler"]); step = s["step"]
        print(f"resumed from step {step}", flush=True)

    def save():
        torch.save({"model": model.trainable(), "opt": opt.state_dict(),
                    "scaler": scaler.state_dict(), "step": step, "audio_stats": stats,
                    "args": vars(args)}, ckpt + ".tmp")
        os.replace(ckpt + ".tmp", ckpt)

    drop = torch.tensor(DROP, device=dev)
    t0, run, micro = time.time(), True, 0
    model.train()
    opt.zero_grad(set_to_none=True)
    while run and step < args.steps:
        for b in tl:
            if step >= args.steps or not run:
                break
            b = to_dev(b, dev)
            B = len(b["text"])
            use = torch.rand(B, 3, device=dev) > drop
            for g in opt.param_groups:
                g["lr"] = args.lr * min(1.0, (step + 1) / 300) * \
                    (0.5 * (1 + math.cos(math.pi * step / args.steps)))
            with torch.autocast("cuda", dtype=torch.float16, enabled=dev.type == "cuda"):
                loss = model.loss(b["text"], b, use) / (B * N_CHUNK)
            scaler.scale(loss / args.accum).backward()
            micro += 1
            if micro % args.accum:
                continue
            scaler.unscale_(opt)
            gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt); scaler.update()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % 50 == 0:
                print(f"step {step:6d} | {loss.item() / math.log(2):.2f} bits | gn {gn:.2f} | "
                      f"{(time.time() - t0) / 60:.1f} min", flush=True)
            if step % args.val_every == 0 or step == args.steps:
                r = {n: bits(model, vl, dev, u, args.val_batches) for n, u in
                     [("all", [True] * 3), ("text", [True, False, False]),
                      ("music", [False, True, False]), ("before", [False, False, True]),
                      ("nothing", [False] * 3)]}
                print("  val bits/code: " + "  ".join(f"{k} {v:.2f}" for k, v in r.items()), flush=True)
            if step % args.ckpt_every == 0:
                save()
            if args.deadline > 0 and time.time() > args.deadline:
                print("time budget reached; checkpointing and exiting", flush=True)
                run = False
    save()
    peak = torch.cuda.max_memory_allocated() / 2**30 if dev.type == "cuda" else 0.0
    print(f"stopped at step {step} | peak GPU memory {peak:.1f} GiB", flush=True)


# ================================================================= planner
ACTIONS = sorted(kin.LAFAN.values())
MOVES = sorted(set(kin.STYLE_MOVE.values()))


def vocabulary(index_path="data/processed/unified/packed/index.json"):
    """Every 'what' phrase in the data, plus the walking style names."""
    seqs = json.load(open(index_path))["sequences"]
    whats = sorted({kin.label_phrase(e["dataset"], e["label"], e["name"]) for e in seqs})
    styles = sorted({kin._words(e["label"]) for e in seqs if e["dataset"] == "100style"})
    dances = [w for w in whats if "," not in w and w not in ACTIONS]
    return whats, styles, dances


def system_prompt(styles, dances):
    manner = "\n".join(f"  {k}: " + " | ".join(v) for k, v in kin.MANNER.items())
    return f"""You turn a movement instruction into a timeline for a motion generator.

Write exactly one line per 2-second window. Each line is:
  <what>, <manner>, <manner>, ...

<what> is ONE of three kinds, copied exactly. Pick the kind first.
(a) A dance. Just its name, nothing after it:
    {'; '.join(dances)}
(b) An action. Just its name, nothing after it:
    {'; '.join(ACTIONS)}
(c) Locomotion, the ONLY kind that takes a style: "<movement>, <style> style"
    <movement>: {'; '.join(MOVES)}
    <style>: {', '.join(styles)}
Never write "dancing" or "<dance>, <style> style": a dance is always one name from list (a).

<manner> phrases are optional. Use at most one per row below, copied exactly:
{manner}

Rules: choose the closest <what> for the intent. Use manner phrases to express pace, \
height, openness and which body part leads. Let the lines change over time when the \
instruction describes a progression. Output only the lines, numbered, nothing else."""


EXAMPLES = [
    ("3 windows. Instruction: an old man shuffles forward, then breaks into a run",
     "1. walking forwards, old style, very slowly, barely travelling\n"
     "2. walking forwards, old style, slowly, travelling\n"
     "3. running forwards, neutral style, fast, covering a lot of ground"),
    ("2 windows. Instruction: explosive hip-hop, arms flying, stay on the spot",
     "1. hip-hop dance, very fast, staying in one spot, limbs stretched wide, arms leading\n"
     "2. hip-hop dance, very fast, staying in one spot, limbs stretched wide, almost all upper body"),
    ("3 windows. Instruction: creep up quietly, leap, then celebrate by dancing",
     "1. walking forwards, tiptoe style, very slowly, low\n"
     "2. jumping, very fast, tall and upright\n"
     "3. house dance, fast, open, arms leading"),
]


def _stems(text):
    return {re.sub(r"(ing|e|s)$", "", w) for w in re.findall(r"[a-z]+", text.lower())} - {"styl"}


def closest(guess, options):
    """Best option by shared word stems, ties broken by character similarity."""
    g = _stems(guess)
    return max(options, key=lambda o: (len(g & _stems(o)) / max(len(g | _stems(o)), 1),
                                       difflib.SequenceMatcher(None, guess, o).ratio()))


def snap_what(parts, dances, styles):
    """The model's 'what' fragments -> one phrase the prior was trained on."""
    guess = ", ".join(parts)
    move = difflib.get_close_matches(parts[0], MOVES, n=1, cutoff=0.75)
    if move:                                    # locomotion: movement plus a walking style
        style = closest(" ".join(parts[1:]) or "neutral", styles)
        return f"{move[0]}, {style} style"
    return closest(guess, dances + ACTIONS)


class Planner:
    def __init__(self, model_dir=MODEL, device=None,
                 index_path="data/processed/unified/packed/index.json"):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(model_dir)
        self.lm = AutoModelForCausalLM.from_pretrained(
            model_dir, dtype=torch.float16 if self.dev == "cuda" else torch.float32
        ).to(self.dev).eval()
        self.whats, self.styles, self.dances = vocabulary(index_path)
        dances = self.dances
        self.manner = {p: k for k, v in kin.MANNER.items() for p in v}
        self.system = system_prompt(self.styles, dances)

    def snap(self, line):
        """One model line -> a caption the prior has the vocabulary for, or None."""
        line = re.sub(r"^\s*\d+[.)]\s*", "", line).strip().lower()
        parts = [p.strip() for p in line.split(",") if p.strip()]
        if not parts:
            return None
        manner, what, used = [], [], set()
        for p in parts:
            p = re.sub(r"^[a-z]+:\s*", "", p)            # the model sometimes writes "energy: ..."
            m = difflib.get_close_matches(p, list(self.manner), n=1, cutoff=0.8)
            if m:                                       # "very slow" -> "very slowly"
                if self.manner[m[0]] not in used:       # one phrase per dial, first one wins
                    used.add(self.manner[m[0]]); manner.append(m[0])
            else:
                what.append(p)
        if not what:
            return None
        return ", ".join([snap_what(what, self.dances, self.styles)] + manner)

    @torch.no_grad()
    def plan(self, instruction, windows):
        msgs = [{"role": "system", "content": self.system}]
        for u, a in EXAMPLES:
            msgs += [{"role": "user", "content": u}, {"role": "assistant", "content": a}]
        msgs.append({"role": "user", "content": f"{windows} windows. Instruction: {instruction}"})
        ids = self.tok.apply_chat_template(msgs, add_generation_prompt=True,
                                           return_tensors="pt", return_dict=True).to(self.dev)
        out = self.lm.generate(**ids, max_new_tokens=40 * windows, do_sample=False)
        raw = self.tok.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True)
        lines = [l for l in raw.splitlines() if l.strip()]
        caps = [c for c in (self.snap(l) for l in lines) if c][:windows]
        while caps and len(caps) < windows:                 # too few lines: hold the last
            caps.append(caps[-1])
        return caps, raw


def plan(args):
    planner = Planner(args.model)
    n_tok = len(planner.tok(planner.system)["input_ids"])
    print(f"model on {planner.dev} | system prompt {n_tok} tokens | "
          f"{len(planner.whats)} 'what' phrases, {len(planner.manner)} manner phrases")
    for ins in args.instruction:
        caps, raw = planner.plan(ins, max(1, round(args.seconds / 2)))
        print(f"\n>>> {ins}")
        for i, (c, r) in enumerate(zip(caps, raw.splitlines() + [""] * len(caps))):
            mark = "" if c == re.sub(r"^\s*\d+[.)]\s*", "", r).strip().lower() else f"   [model wrote: {r.strip()}]"
            print(f"  {2 * i:>2d}-{2 * i + 2:<2d}s  {c}{mark}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)

    c = sub.add_parser("codes", help="read latent actions from a generator checkpoint")
    c.add_argument("--ckpt", required=True)
    c.add_argument("--tag", required=True)
    c.add_argument("--data", default="data/processed/unified")
    c.add_argument("--batch-size", type=int, default=256)
    c.add_argument("--workers", type=int, default=4)

    f = sub.add_parser("finetune", help="fine-tune the language model to write latent actions")
    f.add_argument("--data", default="data/processed/unified")
    f.add_argument("--codes", required=True, help="tag of packed/codes_<tag>.npy")
    f.add_argument("--out", required=True)
    f.add_argument("--model", default=MODEL)
    f.add_argument("--exclude", nargs="*", default=[])
    f.add_argument("--steps", type=int, default=10000)
    f.add_argument("--batch-size", type=int, default=8)
    f.add_argument("--accum", type=int, default=4, help="batches per optimiser step; 8 x 4 fits a 16 GB card")
    f.add_argument("--lr", type=float, default=2e-4)
    f.add_argument("--rank", type=int, default=16)
    f.add_argument("--workers", type=int, default=4)
    f.add_argument("--val-every", type=int, default=1000)
    f.add_argument("--val-batches", type=int, default=20)
    f.add_argument("--ckpt-every", type=int, default=500)
    f.add_argument("--deadline", type=float, default=0.0)

    p = sub.add_parser("plan", help="rewrite free-form instructions into the caption vocabulary")
    p.add_argument("instruction", nargs="+")
    p.add_argument("--seconds", type=float, default=8.0)
    p.add_argument("--model", default=MODEL)

    args = ap.parse_args()
    {"codes": extract_codes, "finetune": finetune, "plan": plan}[args.command](args)


if __name__ == "__main__":
    main()
