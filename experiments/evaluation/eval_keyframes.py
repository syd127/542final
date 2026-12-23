"""Keyframe enforcement at sampling time, for checkpoints that start from plain noise.

    condition   keyframes are only a network input
    pin         + keyframes are put back on their noise-to-data path every step
    guide       + the clean estimate is nudged down the constraint loss every step
    dno         the starting noise is optimised through the whole sampler
"""
import torch

from dataset import decode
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
    # x900 (fps^2) brings the per-frame seam term to a scale comparable with key.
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
