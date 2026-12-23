"""Prepare the archived caption suite and score external HumanML3D joints."""
import argparse
import csv
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evaluation"))  # shared eval modules
from eval_common import digest, dial_fields, write_rows
from eval_prompt import Captions
from eval_summary import summarize
import kinematics as kin

# Published HumanML3D joint order, expressed in the project's canonical joint names.
NAMES = ["pelvis", "l_hip", "r_hip", "spine1", "l_knee", "r_knee", "spine2", "l_ankle",
         "r_ankle", "spine3", "l_toe", "r_toe", "neck", "l_collar", "r_collar",
         "head", "l_shoulder", "r_shoulder", "l_elbow", "r_elbow", "l_wrist", "r_wrist"]
PARENTS = np.array([-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19])
WORDING = {
    "very slowly": "with very slow movements", "slowly": "with slow movements",
    "fast": "with quick movements", "very fast": "with very quick movements",
    "staying in one spot": "while staying in one spot", "barely travelling": "with very little travel",
    "travelling": "while moving across the floor", "covering a lot of ground": "while covering a lot of ground",
    "very low to the ground": "while staying very low to the ground", "low": "with a low posture",
    "upright": "with an upright posture", "tall and upright": "with a tall upright posture",
    "limbs tucked in": "with their limbs tucked in", "compact": "with compact limb movements",
    "open": "with an open posture", "limbs stretched wide": "with their limbs stretched wide",
    "almost all footwork": "with most of the motion in their feet", "legs leading": "leading with their legs",
    "arms leading": "leading with their arms", "almost all upper body": "with most of the motion in their upper body",
}
SOURCE_SHA256 = "f4f33686944564910e0fd2f3111df96a3c08b1b98fefe88b5fad754dcbb78ea5"


def read(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def rephrase(caption):
    action, *parts = caption.split(", ")
    action = action[:-6] + " dancing" if action.endswith(" dance") else action
    parts = [WORDING.get(part, part) for part in parts]
    return ", ".join([f"A person is performing {action}", *parts]) + "."


def plan(args):
    if digest(args.source) != SOURCE_SHA256:
        raise ValueError("Expected the archived caption CSV for run 67022732")
    base = [row for row in read(args.source) if row["condition"] == "real"]
    if len(base) != 139 or len({(row["sequence_id"], row["start"]) for row in base}) != 139:
        raise ValueError("The caption suite must contain 139 unique source windows")
    rows = []
    for row in base:
        for form, prompt in (("verbatim", row["caption"]), ("rephrased", rephrase(row["caption"]))):
            for seed in (0, 1, 2):
                sample = f"{row['sequence_id']}_{row['start']}_{form}_{seed}"
                rows.append({k: row[k] for k in ("dataset", "sequence_id", "sequence", "start", "track", "caption")}
                            | {"sample_id": sample, "prompt": prompt, "form": form, "seed": seed})
    if args.out.exists():
        raise FileExistsError(args.out)
    write_rows(args.out, rows)


def dials_for(joints, fps):
    if joints.ndim != 3 or joints.shape[1:] != (22, 3) or fps != 20:
        raise ValueError(f"Expected 20 fps HumanML3D native joints, got {joints.shape} at {fps}")
    if not np.isfinite(joints).all():
        raise ValueError("External motion contains nonfinite joints")
    t = np.arange(len(joints)) / fps
    ts = np.arange(kin.WINDOW) / kin.FPS
    if len(t) == 0 or t[-1] < ts[-1]:
        return None
    clip = np.stack([np.interp(ts, t, x) for x in joints.reshape(len(joints), -1).T], axis=1)
    clip = clip.reshape(kin.WINDOW, 22, 3)
    bones = np.median(np.linalg.norm(clip[:, 1:] - clip[:, PARENTS[1:]], axis=-1), axis=0)
    offsets = np.zeros((22, 3))
    offsets[1:, 0] = bones
    height, leg = kin.body_height(NAMES, PARENTS, offsets)
    if not (height > 0 and leg > 0):
        return None
    return kin.descriptors(clip, NAMES, height, leg)


def score(args):
    import torch
    from dataset import Store

    rows = read(args.plan)
    if len(rows) != 834:
        raise ValueError("Scoring requires the full 2-form × 3-seed caption suite")
    store = Store(args.data)
    opts = SimpleNamespace(data=str(args.data), split="test", codes="bridge_loo")
    prior = torch.load(args.prior, map_location="cpu", weights_only=False)
    captions = Captions(SimpleNamespace(args=opts, store=store), prior)
    out = []
    for row in rows:
        with np.load(args.motion / (row["sample_id"] + ".npz"), allow_pickle=False) as archive:
            status = str(archive["status"])
            raw = dials_for(archive["joints"], int(archive["fps"])) if status == "generated" else None
        scored = row | {"condition": f"{args.model}_{row['form']}", "suite": "caption", "expected": row["caption"],
                        "status": ("short_or_degenerate" if status == "generated" and raw is None else status)}
        if raw is not None:
            pct = captions.percentile(raw, row["dataset"])
            words = dict(kin.manner_phrases(pct))
            scored.update(dial_fields("raw", raw) | dial_fields("pct", pct))
            for dial, options in kin.MANNER.items():
                asked = next((a for a in row["caption"].split(", ") if a in options), None)
                if asked is not None:
                    scored[f"hit_{dial}"] = int(words.get(dial) == asked)
                    scored[f"asked_{dial}"] = options.index(asked)
        out.append(scored)
    args.out.mkdir(parents=True, exist_ok=False)
    write_rows(args.out / "prompt.csv", out)
    write_rows(args.out / "summary.csv", list(summarize(out, "prompt", 1000, np.random.default_rng(2026))))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="stage", required=True)
    q = sub.add_parser("plan")
    q.add_argument("--source", type=Path, required=True)
    q.add_argument("--out", type=Path, required=True)
    q = sub.add_parser("score")
    for arg in ("plan", "motion", "data", "prior", "out"):
        q.add_argument("--" + arg, type=Path, required=True)
    q.add_argument("--model", choices=("t2m_gpt", "motiongpt", "mdm"), required=True)
    args = p.parse_args()
    {"plan": plan, "score": score}[args.stage](args)


if __name__ == "__main__":
    main()
