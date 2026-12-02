"""Generate HumanML3D joints with the official T2M-GPT checkpoints."""
import argparse
import csv
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("upstream", "pretrained", "normalization", "clip_cache", "plan", "out"):
        parser.add_argument("--" + field.replace("_", "-"), type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    sys.path.insert(0, str(args.upstream.resolve()))
    import clip
    import torch
    from models.t2m_trans import Text2Motion_Transformer
    from models.vqvae import HumanVQVAE
    # The upstream quaternion module uses the NumPy alias removed in 1.24.
    if not hasattr(np, "float"):
        np.float = float
    from utils.motion_process import recover_from_ric

    # The released codebook replaces the upstream CUDA-only initial buffer.
    with patch.object(torch.Tensor, "cuda", lambda tensor: tensor):
        vq = HumanVQVAE(SimpleNamespace(dataname="t2m", quantizer="ema_reset", mu=.99),
                        nb_code=512, down_t=2)
    vq_state = torch.load(args.pretrained / "VQVAE/net_last.pth", map_location="cpu", weights_only=True)
    vq.load_state_dict(vq_state["net"])
    with torch.device("meta"):
        gpt = Text2Motion_Transformer(num_vq=512, embed_dim=1024, clip_dim=512, block_size=51,
                                  num_layers=9, n_head=16, drop_out_rate=.1, fc_rate=4)
    gpt_state = torch.load(args.pretrained / "VQTransformer_corruption05/net_best_fid.pth",
                           map_location="cpu", weights_only=True, mmap=True)
    gpt.load_state_dict(gpt_state["trans"], assign=True)
    del vq_state, gpt_state
    vq.to(args.device).eval()
    gpt.to(args.device).eval()
    text_model, _ = clip.load("ViT-B/32", device=args.device, jit=False, download_root=str(args.clip_cache))
    mean = torch.tensor(np.load(args.normalization / "Mean.npy"), device=args.device).float()
    std = torch.tensor(np.load(args.normalization / "Std.npy"), device=args.device).float()
    assert mean.shape == std.shape == (263,)

    with args.plan.open(newline="") as h:
        rows = list(csv.DictReader(h))
    rows = rows[:args.limit]
    args.out.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        for row in rows:
            dest = args.out / (row["sample_id"] + ".npz")
            if dest.exists():
                continue
            try:
                tokens = clip.tokenize([row["prompt"]], truncate=False).to(args.device)
            except RuntimeError as exc:
                if "too long" not in str(exc):
                    raise
                with dest.open("xb") as handle:
                    np.savez_compressed(handle, status="text_too_long")
                continue
            features = text_model.encode_text(tokens).float()
            torch.manual_seed(int(row["seed"]))
            try:
                ids = gpt.sample(features, if_categorial=True)
            except UnboundLocalError:
                # The upstream sampler leaves its output unbound on immediate EOS.
                with dest.open("xb") as handle:
                    np.savez_compressed(handle, status="immediate_eos")
                continue
            decoded = recover_from_ric(vq.forward_decoder(ids) * std + mean, 22)
            with dest.open("xb") as handle:
                np.savez_compressed(handle, joints=decoded[0].cpu().numpy(), fps=20, status="generated")
    print(json.dumps({"requested": len(rows), "exports": len(list(args.out.glob("*.npz")))}))


if __name__ == "__main__":
    main()
