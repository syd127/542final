"""CPU integration audit of canonical transforms and stitching on stored skeletons."""
import argparse
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "experiments"), str(ROOT / "src")]
import contribution_prompt_seams as study
from dataset import Store, Clips, decode
from generate import recentre


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    store = Store(args.data)
    clips = Clips(store, "test", train=False, per_dataset=0)
    stats = {k: torch.as_tensor(v) for k, v in store.stats.items()}
    rows = []
    for dataset in study.DATASETS:
        seq = next(i for i, e in enumerate(store.seqs)
                   if e["dataset"] == dataset and e["split"] == "test" and e["length"] >= 60)
        clips.fixed = [(seq, 0)]
        body = {k: v[None] for k, v in clips[0].items()}
        body["hips"] = torch.tensor(store.sk["hips"][seq])
        n = int(body["jmask"].sum())
        original = decode(body["x"], stats, body["offsets"], body["parents"])
        x, ry, offset = recentre(body["x"], 56, body, stats)
        reconstructed = decode(x, stats, body["offsets"], body["parents"]) @ ry + offset
        error = float((original[:, :, :n] - reconstructed[:, :, :n]).abs().max())
        if error > 1e-5:
            raise AssertionError(f"{dataset} world-transform roundtrip failed: {error}")
        proposals = [body["x"].clone() for _ in range(5)]
        for stage, x in enumerate(proposals):
            x[:, :, 0, 6] += torch.linspace(0, .1 * (stage + 1), 60)

        def synthetic_bridge(model, body, codes, start, curve, steps):
            x = body["x"].clone()
            if start is not None:
                x[:, :start.shape[1]] = start
            return x

        trajectories = {}
        for method in study.METHODS:
            with patch.object(study, "sample_window", synthetic_bridge):
                trajectory, _, anchors = study.build_motion(
                    method, None, torch.zeros(5, 4, 3), body, stats, None,
                    (None, None, None, None, n), "synthetic", 0, 5, proposals)
            if trajectory.shape != (284, n, 3) or not torch.isfinite(trajectory).all():
                raise AssertionError(f"Invalid trajectory for {dataset}/{method}")
            if method != "rotation_crossfade" and max(anchors) > .001:
                raise AssertionError(f"Overlap constraint failed for {dataset}/{method}")
            parents = body["parents"][0, :n].long()
            lengths = (trajectory[:, 1:] - trajectory[:, parents[1:]]).norm(dim=-1)
            desired = body["offsets"][0, 1:n].norm(dim=-1)
            bone_error = float((lengths - desired[None]).abs().max())
            if bone_error > 1e-5:
                raise AssertionError(f"Bone lengths changed for {dataset}/{method}: {bone_error}")
            trajectories[method] = trajectory
            rows.append(dict(dataset=dataset, sequence_id=seq, method=method,
                             output_frames=len(trajectory), world_roundtrip_max_m=error, bone_length_max_error_m=bone_error,
                             overlap_max_cm=max(anchors), test_scope="synthetic sampler, actual skeleton"))
        if torch.equal(trajectories["rotation_crossfade"], trajectories["keyframe_overwrite"]):
            raise AssertionError(f"Crossfade did not change output for {dataset}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(dict(status="passed", checks=rows), indent=2) + "\n")
    print(f"Passed CPU stitching integration audit: {len(rows)} skeleton/method checks")


if __name__ == "__main__":
    main()
