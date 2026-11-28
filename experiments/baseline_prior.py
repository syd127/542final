"""Baseline for the language-model prior: a small transformer with its own word embeddings.

It predicts a window's four latent actions from the same inputs as the
fine-tuned language model (src/language.py): the caption, the music and the
preceding window's actions, each dropped at random in training. It learns its
text encoder from the 214-word caption vocabulary alone, so comparing the two
shows what the pretrained language model adds. It also carries the music
diagnostic: on windows that have music, what does the track add on top of text,
and does swapping in a wrong track cost anything.

    python experiments/baseline_prior.py --codes bridge_loo --out runs/prior_bridge_loo --exclude motorica
"""
import argparse, math, os, re, sys, time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import kinematics as kin
from language import AUDIO_DIM, N_CHUNK, N_CODES, WIN, Windows


def tokenize(text):
    return re.findall(r"[a-z]+", text.lower())


class TokenWindows(Windows):
    """The prior's windows, with the caption as word ids for the learned text encoder."""

    def __init__(self, *args, vocab=None, **kw):
        super().__init__(*args, **kw)
        self.vocab = vocab or self._build_vocab()

    def _build_vocab(self):
        words = set()
        for e in self.seqs:
            words.update(tokenize(kin.label_phrase(e["dataset"], e["label"], e["name"])))
        for phrases in kin.MANNER.values():
            for p in phrases:
                words.update(tokenize(p))
        return {w: i + 2 for i, w in enumerate(sorted(words))}      # 0 pad, 1 unknown

    def __getitem__(self, i):
        r = self.rows[i]
        e = self.seqs[self.seq[r]]
        ids = [self.vocab.get(w, 1) for w in tokenize(self.text(r))][:24]
        tok = np.zeros(24, np.int64)
        tok[:len(ids)] = ids
        a = self.audio(e, int(self.start[r]))
        au = np.zeros((WIN + 2 * self.pad, AUDIO_DIM), np.float32)
        if a is not None:
            m, s = self.audio_stats
            au = ((a - m) / s).astype(np.float32)
        prev = self.codes[self.prev[r]] if self.prev[r] >= 0 else np.full(N_CHUNK, N_CODES)
        return dict(tok=torch.from_numpy(tok), audio=torch.from_numpy(au),
                    has_audio=torch.tensor(a is not None), prev=torch.from_numpy(prev),
                    has_prev=torch.tensor(bool(self.prev[r] >= 0)),
                    codes=torch.from_numpy(self.codes[r]), row=torch.tensor(int(r)))


class WordEncoder(nn.Module):
    """Closed-vocabulary text encoder: learned word embeddings, 2 transformer layers."""

    def __init__(self, vocab_size, d):
        super().__init__()
        self.emb = nn.Embedding(vocab_size + 2, d, padding_idx=0)
        self.pos = nn.Parameter(torch.randn(1, 24, d) * 0.02)
        layer = nn.TransformerEncoderLayer(d, 4, 4 * d, 0.1, "gelu", batch_first=True, norm_first=True)
        self.net = nn.TransformerEncoder(layer, 2)

    def forward(self, tok):
        pad = tok == 0
        pad[:, 0] = False                                   # never an all-padding row
        return self.net(self.emb(tok) + self.pos, src_key_padding_mask=pad), pad


class Prior(nn.Module):
    def __init__(self, text_encoder, d=256, layers=4, heads=4, audio_len=WIN):
        super().__init__()
        self.text = text_encoder
        self.audio = nn.Sequential(nn.Conv1d(AUDIO_DIM, d, 5, 5), nn.GELU(), nn.Conv1d(d, d, 1))
        self.audio_pos = nn.Parameter(torch.randn(1, audio_len // 5, d) * 0.02)
        self.prev = nn.Embedding(N_CODES + 1, d)
        self.prev_pos = nn.Parameter(torch.randn(1, N_CHUNK, d) * 0.02)
        self.kind = nn.Parameter(torch.randn(3, d) * 0.02)           # text / audio / before
        self.null = nn.Parameter(torch.randn(3, d) * 0.02)           # stands in for a dropped input
        self.tok = nn.Embedding(N_CODES + 1, d)                      # +1 start token
        self.pos = nn.Parameter(torch.randn(1, N_CHUNK, d) * 0.02)
        layer = nn.TransformerDecoderLayer(d, heads, 4 * d, 0.1, "gelu", batch_first=True, norm_first=True)
        self.dec = nn.TransformerDecoder(layer, layers)
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, N_CODES))

    def context(self, b, use):
        """use: [B,3] bool, which of text / audio / before each row may see."""
        B = b["tok"].shape[0]
        t, tpad = self.text(b["tok"])
        a = self.audio(b["audio"].transpose(1, 2)).transpose(1, 2) + self.audio_pos
        p = self.prev(b["prev"]) + self.prev_pos
        parts, pads = [], []
        for k, (x, pad) in enumerate([(t, tpad), (a, None), (p, None)]):
            on = use[:, k]
            if k == 1:
                on = on & b["has_audio"]
            if k == 2:
                on = on & b["has_prev"]
            null = self.null[k].expand(B, 1, -1)
            parts.append(torch.where(on[:, None, None], x + self.kind[k], torch.zeros_like(x)))
            pad = torch.zeros(x.shape[:2], dtype=torch.bool, device=x.device) if pad is None else pad
            pads.append(pad | ~on[:, None])
            parts.append(null + self.kind[k])                         # always visible
            pads.append(on[:, None])                                  # ...only when the input is off
        return torch.cat(parts, 1), torch.cat(pads, 1)

    def forward(self, b, use):
        mem, pad = self.context(b, use)
        start = torch.full_like(b["codes"][:, :1], N_CODES)
        x = self.tok(torch.cat([start, b["codes"][:, :-1]], 1)) + self.pos
        causal = torch.triu(torch.ones(N_CHUNK, N_CHUNK, dtype=torch.bool, device=x.device), 1)
        return self.out(self.dec(x, mem, tgt_mask=causal, memory_key_padding_mask=pad))

    @torch.no_grad()
    def sample(self, b, use, temperature=1.0, guidance=1.0):
        """Draw 4 codes. guidance > 1 pushes away from the no-input distribution."""
        B = b["tok"].shape[0]
        b = dict(b)
        b["codes"] = torch.zeros(B, N_CHUNK, dtype=torch.long, device=b["tok"].device)
        none = torch.zeros_like(use)
        for i in range(N_CHUNK):
            logits = self.forward(b, use)[:, i]
            if guidance != 1.0:
                base = self.forward(b, none)[:, i]
                logits = base + guidance * (logits - base)
            b["codes"][:, i] = torch.multinomial(F.softmax(logits / temperature, -1), 1)[:, 0]
        return b["codes"]


def row_bits(model, dl, dev, use_row, wrong_music=False):
    """Bits per code for every row, plus which rows have music.

    wrong_music swaps each clip's audio for another clip's in the batch. If the
    model really reads the music, that must cost bits.
    """
    out, has = [], []
    model.eval()
    with torch.no_grad():
        for b in dl:
            b = {k: v.to(dev) for k, v in b.items()}
            if wrong_music:
                idx = torch.nonzero(b["has_audio"])[:, 0]
                if len(idx) > 1:
                    b["audio"] = b["audio"].clone()
                    b["audio"][idx] = b["audio"][idx.roll(1)]
            use = torch.tensor(use_row, device=dev).expand(len(b["tok"]), 3)
            ce = F.cross_entropy(model(b, use).flatten(0, 1), b["codes"].flatten(), reduction="none")
            out.append(ce.view(-1, N_CHUNK).mean(1).cpu()); has.append(b["has_audio"].cpu())
    model.train()
    return torch.cat(out) / math.log(2), torch.cat(has)


def bits(model, dl, dev, use_row):
    """Mean bits per code on a loader, with a fixed choice of visible inputs."""
    return row_bits(model, dl, dev, use_row)[0].mean().item()


def music_report(name, model, dl, dev):
    """On windows that have music only: what does the music add, and is it read?"""
    r = {k: row_bits(model, dl, dev, u, w) for k, (u, w) in {
        "text+before+music": ([True, True, True], False),
        "text+before": ([True, False, True], False),
        "wrong music": ([True, True, True], True),
        "music only": ([False, True, False], False),
        "nothing": ([False, False, False], False)}.items()}
    # Each pass has its own mask: the loader reshuffles between passes, so one
    # pass's mask does not line up with another pass's rows.
    v = {k: x[0][x[1]].mean().item() for k, x in r.items()}
    m = r["nothing"][1]
    print(f"  {name:22s} {int(m.sum()):6d} music windows | " +
          "  ".join(f"{k} {x:.2f}" for k, x in v.items()) +
          f" | music adds {v['text+before'] - v['text+before+music']:+.2f} on top of text, "
          f"{v['nothing'] - v['music only']:+.2f} alone", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed/unified")
    ap.add_argument("--codes", required=True, help="tag of packed/codes_<tag>.npy")
    ap.add_argument("--out", required=True)
    ap.add_argument("--exclude", nargs="*", default=[])
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--holdout-tail", action="store_true",
                    help="keep the last 15%% of every training sequence out, to test seen songs")
    ap.add_argument("--audio-pad", type=float, default=0.0,
                    help="seconds of music given either side of the window")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    kw = dict(holdout_tail=args.holdout_tail, audio_pad=args.audio_pad)
    tr = TokenWindows(args.data, args.codes, "train", exclude=args.exclude, train=True, **kw)
    stats = tr.fit_audio_stats()
    va = TokenWindows(args.data, args.codes, "val", train=False, vocab=tr.vocab, **kw)
    va.audio_stats = stats
    tl = DataLoader(tr, batch_size=args.batch_size, shuffle=True, num_workers=args.workers,
                    drop_last=True, persistent_workers=args.workers > 0)
    vl = DataLoader(va, batch_size=512, shuffle=False, num_workers=0)
    model = Prior(WordEncoder(len(tr.vocab), 256), audio_len=WIN + 2 * tr.pad).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    p = np.bincount(tr.codes[tr.rows].ravel(), minlength=N_CODES) / (len(tr.rows) * N_CHUNK)
    print(f"{len(tr)} train / {len(va)} val windows | vocabulary {len(tr.vocab)} words | "
          f"params {sum(q.numel() for q in model.parameters()) / 1e6:.1f} M | "
          f"code entropy {-(p[p > 0] * np.log2(p[p > 0])).sum():.2f} bits", flush=True)
    for i in tr.rng.choice(len(tr), 5):
        print("   e.g.", tr.text(tr.rows[i]))

    step, t0 = 0, time.time()
    while step < args.steps:
        for b in tl:
            b = {k: v.to(dev) for k, v in b.items()}
            B = len(b["tok"])
            # drop text 15%, music 30%, the preceding window 50%
            use = torch.rand(B, 3, device=dev) > torch.tensor([0.15, 0.30, 0.50], device=dev)
            for g in opt.param_groups:
                g["lr"] = args.lr * min(1.0, (step + 1) / 500) * \
                    (0.5 * (1 + math.cos(math.pi * step / args.steps)))
            loss = F.cross_entropy(model(b, use).flatten(0, 1), b["codes"].flatten())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            step += 1
            if step % 2000 == 0 or step == args.steps:
                r = {n: bits(model, vl, dev, u) for n, u in
                     [("all", [True] * 3), ("text", [True, False, False]),
                      ("music", [False, True, False]), ("before", [False, False, True]),
                      ("nothing", [False] * 3)]}
                print(f"step {step:6d} | train {loss.item() / math.log(2):.2f} bits | val bits/code: "
                      + "  ".join(f"{k} {v:.2f}" for k, v in r.items())
                      + f" | {(time.time() - t0) / 60:.1f} min", flush=True)
            if step >= args.steps:
                break
    print("music windows only, bits per code:")
    mix = lambda d: DataLoader(d, batch_size=512, shuffle=True, num_workers=0,
                               generator=torch.Generator().manual_seed(0))
    music_report("new songs (val)", model, mix(va), dev)
    if args.holdout_tail:
        se = TokenWindows(args.data, args.codes, "seen", exclude=args.exclude, train=False,
                     vocab=tr.vocab, **kw)
        se.audio_stats = stats
        music_report("heard songs, new motion", model, mix(se), dev)
    torch.save({"model": model.state_dict(), "vocab": tr.vocab, "audio_stats": stats,
                "args": vars(args)}, f"{args.out}/prior.pt")
    print(f"saved {args.out}/prior.pt")



if __name__ == "__main__":
    main()
