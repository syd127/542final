"""Sample the released HumanML3D MDM directly into native joint exports."""
import argparse
import csv
from itertools import islice
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("upstream", "checkpoint", "plan", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--limit", type=int)
    args = p.parse_args()
    sys.path.insert(0, str(args.upstream.resolve()))
    import torch
    from data_loaders.humanml.scripts.motion_process import recover_from_ric
    from data_loaders.tensors import collate
    from model import mdm
    from utils.model_util import create_model_and_diffusion, load_saved_model
    from utils.sampler_util import ClassifierFreeSampleModel

    class XYZOnly:
        """Supply the unused visualization handle for hml_vec sampling."""
        def __init__(self, device, dataset):
            if dataset != "humanml":
                raise ValueError("XYZ-only inference requires HumanML3D")
            self.smpl_model = torch.nn.Identity()

        def __call__(self, *, x, pose_rep, **kwargs):
            if pose_rep != "xyz":
                raise ValueError("Rotation conversion requires the upstream SMPL body model")
            return x

    config = SimpleNamespace(**json.loads((args.checkpoint.parent / "args.json").read_text()))
    if config.dataset != "humanml" or config.context_len or config.pred_len:
        raise ValueError("Expected a standalone HumanML3D text checkpoint")
    mdm.Rotation2xyz = XYZOnly
    model, diffusion = create_model_and_diffusion(config, SimpleNamespace(dataset=None))
    load_saved_model(model, str(args.checkpoint), use_avg=config.use_ema)
    model = ClassifierFreeSampleModel(model).to(args.device).eval()
    stats = args.upstream / "dataset"
    mean, std = (torch.as_tensor(np.load(stats / f"t2m_{k}.npy"), dtype=torch.float32) for k in ("mean","std"))
    with args.plan.open(newline="") as handle:
        plan = list(csv.DictReader(handle))[:args.limit]
    args.out.mkdir(parents=True, exist_ok=True)
    # One extra source sample covers frame 59 at 30 Hz without extrapolation.
    frames = 41
    with torch.inference_mode():
        for form in ("verbatim", "rephrased"):
            for seed in ("0", "1", "2"):
                selected = iter(row for row in plan if row["form"] == form and row["seed"] == seed)
                for batch_idx in range(len(plan)):
                    batch = list(islice(selected, args.batch_size))
                    if not batch:
                        break
                    targets = [args.out / (row["sample_id"] + ".npz") for row in batch]
                    if all(path.exists() for path in targets):
                        continue
                    torch.manual_seed(int(seed) + 10000 * batch_idx)
                    texts = [r["prompt"] for r in batch]
                    _, kw = collate([{"inp": torch.zeros(frames), "tokens": None, "lengths": frames, "text": t}
                                     for t in texts])
                    y = kw["y"]
                    y.update({key: val.to(args.device) for key, val in y.items() if torch.is_tensor(val)})
                    y["scale"] = torch.full((len(batch),), config.gen_guidance_param, device=args.device)
                    y["text_embed"] = model.encode_text(texts)
                    output = diffusion.p_sample_loop(model, (len(batch), 263, 1, frames),
                                                     clip_denoised=False, model_kwargs=kw,
                                                     device=args.device, progress=False)
                    joints = recover_from_ric(output[:, :, 0, :].transpose(1, 2).cpu() * std + mean, 22)
                    for target, pose in zip(targets, joints):
                        if not target.exists():
                            with target.open("xb") as handle:
                                np.savez_compressed(handle, joints=pose.numpy(), fps=20, status="generated")
    print(json.dumps({"requested": len(plan), "exports": len(list(args.out.glob("*.npz")))}))


if __name__ == "__main__":
    main()
