"""Generate native HumanML3D joints with the released MotionGPT checkpoint."""
import argparse
import csv
from pathlib import Path
import sys

import numpy as np


def load_tokenizer(weights):
    from mGPT.archs.mgpt_vq import VQVae

    model = VQVae(nfeats=263, code_num=512, down_t=2)
    model.load_state_dict({name[4:]: parameter for name, parameter in weights.items() if name.startswith("vae.")})
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("upstream", "checkpoint", "text_model", "normalization", "mdm_source", "plan", "out"):
        parser.add_argument("--" + field.replace("_", "-"), type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    sys.path[:0] = [str(args.upstream.resolve()), str(args.mdm_source.resolve())]
    import torch
    from data_loaders.humanml.scripts.motion_process import recover_from_ric
    from mGPT.archs.mgpt_lm import MLM

    weights = torch.load(args.checkpoint, map_location="cpu", weights_only=False, mmap=True)["state_dict"]
    vq = load_tokenizer(weights).to(args.device).eval()
    lm = MLM(str(args.text_model), stage="lm_instruct", motion_codebook_size=512)
    lm.load_state_dict({name[3:]: parameter for name, parameter in weights.items() if name.startswith("lm.")},
                       assign=True)
    lm.to(args.device).eval()
    del weights
    mean, std = (torch.as_tensor(np.load(args.normalization / (key + ".npy")),
                                device=args.device, dtype=torch.float32) for key in ("mean", "std"))
    if mean.shape != (263,) or std.shape != (263,) or not torch.all(std > 0):
        raise ValueError("Unexpected MotionGPT feature normalization")
    with args.plan.open(newline="") as handle:
        rows = list(csv.DictReader(handle))[:args.limit]
    args.out.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        for row in rows:
            target = args.out / (row["sample_id"] + ".npz")
            if target.exists():
                continue
            torch.manual_seed(int(row["seed"]))
            tokens, _ = lm.generate_direct([row["prompt"]], do_sample=True)
            joints = recover_from_ric(vq.decode(tokens[0]) * std + mean, 22)
            with target.open("xb") as handle:
                np.savez_compressed(handle, joints=joints[0].cpu().numpy(), fps=20, status="generated")
    print(f"Requested {len(rows)} rows; export directory contains {len(list(args.out.glob('*.npz')))} rows.")


if __name__ == "__main__":
    main()
