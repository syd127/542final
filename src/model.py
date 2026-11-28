"""RhythmFlow: a skeleton-conditioned velocity field driven by learned latent actions.

Tokens are (frame, joint) pairs, as in AnyTop. Every block attends across the
joints of one frame, then along time for one joint, so cost grows as
T*J^2 + J*T^2 and not (T*J)^2.

The skeleton enters three ways:
    rest offsets     an MLP of each joint's offset from its parent
    joint names      an embedding from a vocabulary shared by all datasets
    topology         a learned attention bias per graph distance and relation

Latent actions (Genie-style, but for joints): an encoder reads the clean clip on
its own skeleton, pools over joints, and emits one discrete code per CHUNK
frames through finite scalar quantisation. Pooling over joints is what makes a
code independent of the body it was read from. The generator receives the codes
in every block; they are dropped for a fraction of clips so the generator also
works without them and guidance has an unconditional branch.

Keyframes: observed frames are concatenated to the input with a mask, the
CondMDI mechanism. The mask is per frame, so any set of frames can be pinned.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

CHUNK = 15            # frames per latent action: half a second at 30 fps
N_DIST, N_REL = 9, 6  # see pack_unified.graph


def sinusoidal(values, dim):
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, device=values.device) / half)
    ang = values[:, None].float() * freqs[None] * 1000.0
    return torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)


class FSQ(nn.Module):
    """Finite scalar quantisation: round each latent dimension to a few levels.

    No codebook, so no codebook collapse and no commitment loss. With levels
    (4,4,4) there are 64 codes, and each dimension is an ordered 4-step axis.
    """

    def __init__(self, levels):
        super().__init__()
        L = torch.tensor(levels, dtype=torch.float32)
        self.register_buffer("L", L)
        self.register_buffer("basis", torch.cumprod(torch.cat([torch.ones(1), L[:-1]]), 0))
        self.n_codes = int(L.prod())

    def forward(self, z):
        L = self.L
        half = (L - 1) * (1 - 1e-3) / 2
        offset = torch.where(L % 2 == 0, 0.5, 0.0)
        zb = torch.tanh(z + torch.atanh(offset / half)) * half - offset
        zq = zb + (zb.round() - zb).detach()                  # straight-through
        half_w = torch.div(L, 2, rounding_mode="floor")
        idx = ((zq.detach() + half_w) * self.basis).sum(-1).round().long()
        return zq / half_w, idx


class Attention(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.h = heads
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)

    def forward(self, x, bias=None):
        N, L, d = x.shape
        q, k, v = self.qkv(x).view(N, L, 3, self.h, d // self.h).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        return self.out(y.transpose(1, 2).reshape(N, L, d))


class Block(nn.Module):
    def __init__(self, d, heads, cond=True):
        super().__init__()
        self.heads = heads
        self.n1, self.n2, self.n3 = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.joint_attn, self.time_attn = Attention(d, heads), Attention(d, heads)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.dist_bias = nn.Embedding(N_DIST, heads)
        self.rel_bias = nn.Embedding(N_REL, heads)
        nn.init.zeros_(self.dist_bias.weight)
        nn.init.zeros_(self.rel_bias.weight)
        self.cond = nn.Linear(d, d) if cond else None

    def forward(self, h, cond, dist, rel, jmask):
        B, T, J, d = h.shape
        if self.cond is not None:
            h = h + self.cond(cond)                           # [B,T,1,d] broadcast over joints
        # joints of one frame attend to each other, biased by the skeleton graph
        bias = (self.dist_bias(dist) + self.rel_bias(rel)).permute(0, 3, 1, 2)   # [B,H,J,J]
        bias = bias.masked_fill(jmask[:, None, None, :] < 0.5, float("-inf"))
        bias = bias[:, None].expand(B, T, self.heads, J, J).reshape(B * T, self.heads, J, J)
        x = self.n1(h).reshape(B * T, J, d)
        h = h + self.joint_attn(x, bias.to(x.dtype)).view(B, T, J, d)
        # each joint attends to itself across time
        x = self.n2(h).transpose(1, 2).reshape(B * J, T, d)
        h = h + self.time_attn(x).view(B, J, T, d).transpose(1, 2)
        return h + self.mlp(self.n3(h))


class SkeletonEmbed(nn.Module):
    """What a token is: which joint, on what bone, at which frame."""

    def __init__(self, d, vocab, max_len):
        super().__init__()
        self.name = nn.Embedding(vocab, d)
        self.offset = nn.Sequential(nn.Linear(3, d), nn.SiLU(), nn.Linear(d, d))
        self.frame = nn.Parameter(torch.randn(1, max_len, 1, d) * 0.02)

    def forward(self, name_ids, offsets, T):
        return (self.name(name_ids) + self.offset(offsets))[:, None] + self.frame[:, :T]


class ActionEncoder(nn.Module):
    """Clean clip on its own skeleton -> one discrete code per CHUNK frames."""

    def __init__(self, feat, d, heads, layers, vocab, max_len, levels):
        super().__init__()
        self.inp = nn.Linear(feat, d)
        self.skel = SkeletonEmbed(d, vocab, max_len)
        self.blocks = nn.ModuleList(Block(d, heads, cond=False) for _ in range(layers))
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, len(levels))
        self.fsq = FSQ(levels)

    def forward(self, x1, sk):
        B, T, J, _ = x1.shape
        h = self.inp(x1) + self.skel(sk["name_ids"], sk["offsets"], T)
        for b in self.blocks:
            h = b(h, None, sk["dist"], sk["rel"], sk["jmask"])
        m = sk["jmask"][:, None, :, None]
        pooled = (self.norm(h) * m).sum(2) / m.sum(2)                   # over joints  [B,T,d]
        pooled = pooled.view(B, T // CHUNK, CHUNK, -1).mean(2)          # over a chunk [B,C,d]
        return self.fsq(self.head(pooled))                              # codes [B,C,K], ids [B,C]


class RhythmFlow(nn.Module):
    def __init__(self, vocab, feat=9, d=384, heads=6, layers=8, max_len=60,
                 enc_d=256, enc_heads=4, enc_layers=4, levels=(4, 4, 4)):
        super().__init__()
        self.d, self.feat = d, feat
        self.inp = nn.Linear(2 * feat + 1, d)                 # x_t | observed values | mask
        self.skel = SkeletonEmbed(d, vocab, max_len)
        self.t_mlp = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, d))
        self.act_mlp = nn.Sequential(nn.Linear(len(levels), d), nn.SiLU(), nn.Linear(d, d))
        self.null_act = nn.Parameter(torch.randn(d) * 0.02)
        self.blocks = nn.ModuleList(Block(d, heads) for _ in range(layers))
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, feat))
        nn.init.zeros_(self.out[1].weight)
        nn.init.zeros_(self.out[1].bias)
        self.encoder = ActionEncoder(feat, enc_d, enc_heads, enc_layers, vocab, max_len, levels)

    def encode(self, x1, sk):
        return self.encoder(x1, sk)

    def forward(self, x_t, t, sk, codes, obs, kf, drop_act=None):
        """Velocity for tokens x_t [B,T,J,feat].

        codes  [B,C,K] quantised latent actions, or None for the null action
        obs    [B,T,J,feat] observed values, zero where not observed
        kf     [B,T] 1 on observed (keyframe) frames
        """
        B, T, J, _ = x_t.shape
        m = kf[:, :, None, None].expand(B, T, J, 1)
        h = self.inp(torch.cat([x_t, obs, m], -1)) + self.skel(sk["name_ids"], sk["offsets"], T)

        if codes is None:
            act = self.null_act.expand(B, T, self.d)
        else:
            act = self.act_mlp(codes).repeat_interleave(CHUNK, dim=1)   # [B,T,d]
            if drop_act is not None:
                act = torch.where(drop_act[:, None, None], self.null_act.expand_as(act), act)
        cond = (self.t_mlp(sinusoidal(t, self.d))[:, None] + act)[:, :, None]   # [B,T,1,d]

        for b in self.blocks:
            h = b(h, cond, sk["dist"], sk["rel"], sk["jmask"])
        return self.out(h) * sk["jmask"][:, None, :, None]


def load(ckpt, vocab, dev, weights="ema", max_len=60):
    """Build the generator from a checkpoint. Returns (model in eval mode, step, training args).

    `weights` picks the exponential moving average (default) or the raw weights.
    Works on full training checkpoints and on the slim files in weights/.
    """
    s = torch.load(ckpt, map_location=dev, weights_only=False)
    a = s["args"]
    model = RhythmFlow(vocab, d=a["d_model"], heads=a["heads"], layers=a["layers"],
                       max_len=max_len, levels=tuple(a["levels"])).to(dev)
    model.load_state_dict(s[weights] if weights == "ema" else s["model"])
    return model.eval(), s["step"], a
