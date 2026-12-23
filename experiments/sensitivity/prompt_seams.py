"""Fixed-checkpoint multi-window prompt stitching evaluation."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

SCRIPT_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "experiments/sensitivity"), str(ROOT / "experiments/evaluation"),
                str(ROOT / "src")]

import kinematics as kin
from dataset import CLIP, Clips, Store, decode, rotation_6d_to_matrix
from eval_common import digest
from generate import OVERLAP, ids_to_codes, recentre, sample_window
from kinematics import body_height, descriptors, percentile
from language import ActionLM, AUDIO_DIM, N_CHUNK, Planner
from model import load

METHODS = ("keyframe_overwrite", "rotation_crossfade", "empirical_keyframe_bridge")
SEEDS = (0, 1, 2)
DATASETS = ("aistpp", "finedance", "motorica", "lafan1", "100style")
STORIES = [('A commuter leaves a platform', 'walk forward', 'turn sideways', 'hurry forward', 'wait in place', 'walk back'), ('A street dancer changes styles', 'dance hip-hop', 'switch to popping', 'switch to locking', 'switch to house dance', 'finish with footwork'), ('A cautious explorer crosses a room', 'walk carefully', 'crouch and step', 'rise and walk', 'turn and retreat', 'stop and gesture'), ('A performer warms up before a show', 'step in place', 'swing the arms', 'walk forward', 'dance freely', 'settle into walking'), ('A robot gradually comes alive', 'stand and move the arms', 'take stiff steps', 'walk forward', 'dance energetically', 'slow down'), ('A dancer moves through changing levels', 'dance upright', 'crouch and dance', 'rise into turns', 'lower into footwork', 'stand and reach'), ('A traveler navigates obstacles', 'walk forward', 'step sideways', 'crouch and move', 'rise and change direction', 'walk onward'), ('A character changes from shy to confident', 'take small steps', 'gesture with the arms', 'walk across the space', 'dance openly', 'finish standing'), ('A ballroom performer enters the stage', 'walk in', 'turn while stepping', 'dance jazz', 'travel sideways', 'bow low'), ('A hip-hop dancer answers a drum phrase', 'dance in place', 'travel forward', 'perform low footwork', 'raise the arms', 'dance backward'), ('A person searches for a dropped object', 'walk and look', 'crouch down', 'move sideways low', 'rise and reach', 'walk away'), ('A conductor turns into a dancer', 'gesture with the arms', 'step in place', 'dance jazz', 'travel forward', 'finish with broad gestures'), ('A runner cools down', 'run forward', 'jog sideways', 'walk forward', 'stretch the arms', 'take small steps'), ('A dancer alternates upper and lower emphasis', 'perform footwork', 'wave the arms', 'travel with steps', 'dance with the arms', 'finish with footwork'), ('A person sneaks then celebrates', 'walk cautiously', 'crouch and travel', 'rise quickly', 'dance in place', 'walk away proudly'), ('A stage character grows tired', 'dance krump', 'travel energetically', 'slow the steps', 'crouch low', 'stand and sway'), ('A dancer traces a square', 'walk forward', 'step sideways', 'walk backward', 'step sideways again', 'dance at the center'), ('A person crosses a crowded corridor', 'walk forward', 'turn and sidestep', 'crouch briefly', 'rise and hurry', 'stop and turn'), ('A jazz dancer changes tempo', 'dance jazz', 'travel with quick steps', 'pause with arm gestures', 'dance low', 'finish with walking'), ('A martial performer relaxes into dance', 'take guarded steps', 'turn and crouch', 'rise with arm motions', 'dance freely', 'walk backward'), ('A person greets a distant friend', 'walk forward', 'reach with both arms', 'hurry ahead', 'dance in celebration', 'stand and wave'), ('A dancer switches between house and popping', 'dance house', 'travel sideways', 'dance popping', 'perform low steps', 'dance house again'), ('A character tests uncertain ground', 'step carefully', 'crouch and reach', 'step backward', 'rise and walk', 'gesture in place'), ('A parade performer changes formation', 'march forward', 'step to the side', 'turn while moving', 'dance in place', 'march onward'), ('A person wakes and heads out', 'stretch upright', 'take small steps', 'bend low', 'rise and walk', 'hurry forward'), ('A dancer winds down after a solo', 'dance krump', 'turn while travelling', 'dance low', 'slow into swaying', 'walk offstage'), ('A person changes direction repeatedly', 'walk forward', 'walk sideways', 'turn and walk backward', 'crouch and sidestep', 'rise and walk'), ('A theatrical puppet gains freedom', 'move the arms in place', 'take compact steps', 'walk broadly', 'dance with wide limbs', 'finish with a low pose'), ('A dancer follows a rising melody', 'dance low', 'rise with footwork', 'travel upright', 'reach with the arms', 'dance in place'), ('A person approaches and retreats', 'walk toward the front', 'reach outward', 'step backward', 'crouch and turn', 'walk forward again'), ('A dancer contrasts quiet and bold phrases', 'dance softly', 'burst into travelling dance', 'return to small steps', 'open the upper body', 'finish with low footwork'), ('A walker turns a corner and joins a dance', 'walk forward', 'step sideways around a corner', 'hurry onward', 'dance hip-hop', 'finish with arm-led movement')]

def frozen_prompt(index):
    story = STORIES[index]
    targets = []
    clauses = []
    for stage, action in enumerate(story[1:]):
        target = {name: (index * (dial + 1) + stage * (dial + 2)) % 4
                  for dial, name in enumerate(kin.NAMES)}
        phrases = [kin.MANNER[name][target[name]] for name in kin.NAMES]
        clauses.append(f"{stage + 1}. {action}, " + ", ".join(phrases))
        targets.append(target)
    return story[0] + ". Generate five connected stages: " + "; ".join(clauses), targets


def stable_seed(*parts):
    token = "/".join(map(str, parts)).encode()
    return int.from_bytes(hashlib.blake2s(token, digest_size=8).digest(), "little") % (2**63 - 1)


def assignment_rows():
    for index in range(len(STORIES)):
        yield dict(prompt_id=f"prompt_{index:02d}", dataset=DATASETS[index % len(DATASETS)],
                   prompt=frozen_prompt(index)[0], stages=5, overlap_frames=OVERLAP,
                   output_frames=5 * CLIP - 4 * OVERLAP,
                   stage_targets_json=json.dumps(frozen_prompt(index)[1], sort_keys=True),
                   seed_policy="0,1,2; stable prompt/stage keyed noise")


def write_csv(path, rows):
    rows = list(rows)
    if not rows:
        raise ValueError(f"Refusing to write an empty table: {path}")
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(dict.fromkeys(key for row in rows for key in row)))
        writer.writeheader()
        writer.writerows(rows)


def model_file_manifest(model_dir):
    """Hash the top-level files used by the local Hugging Face model snapshot."""
    files = sorted(path for path in model_dir.iterdir() if path.is_file())
    if not files:
        raise FileNotFoundError(f"No model files found in {model_dir}")
    return [dict(name=path.name, bytes=path.stat().st_size, sha256=digest(path)) for path in files]


def prompt_targets(text):
    """Return the hand-frozen dial targets for each of five prompt stages."""
    for index in range(len(STORIES)):
        prompt, targets = frozen_prompt(index)
        if text == prompt:
            return targets
    raise ValueError("Prompt is not in the frozen evaluation set")


def training_quantiles(store, data_dir):
    """Build the existing 101-bin percentile table from training windows only."""
    with np.load(data_dir / "packed/dials.npz") as table:
        raw, seq_ids = table["raw"], table["seq"]
    output = {}
    for dataset in DATASETS:
        train_ids = {i for i, item in enumerate(store.seqs)
                     if item["dataset"] == dataset and item["split"] == "train"}
        values = raw[np.isin(seq_ids, list(train_ids))]
        if not len(values):
            raise RuntimeError(f"No training dial rows are available for {dataset}")
        quantiles = []
        for dial in range(len(kin.NAMES)):
            ordered = np.sort(values[:, dial])
            cumulative = np.arange(1, len(ordered) + 1, dtype=np.float64) / len(ordered)
            quantiles.append(np.interp(np.linspace(0, 1, 101), cumulative, ordered))
        output[dataset] = np.asarray(quantiles)
    return output


def hit_fields(pct, targets):
    result = {}
    for dial_index, name in enumerate(kin.NAMES):
        expected = int(targets[name])
        # Quantile targets are categorical: very low, low, high, and very high.
        category = int(np.searchsorted((0.12, 0.35, 0.65, 0.88), pct[dial_index]))
        observed = category if category < 2 else (-1 if category == 2 else category - 1)
        result[f"requested_{name}_category"] = expected
        result[f"hit_{name}"] = int(observed == expected)
    return result


def decode_world(x, model_stats, body, joint_count, rotation, translation):
    local = decode(x, model_stats, body["offsets"], body["parents"])[0, :, :joint_count]
    return local, (local @ rotation + translation)[None]


def rotation_crossfade(left, right, stats):
    """SLERP local rotations and LERP root translation in a common local frame."""
    from scipy.spatial.transform import Rotation, Slerp
    result = right.clone()
    n = left.shape[1]
    alpha = np.linspace(0, 1, n)
    matrices = [rotation_6d_to_matrix(
        x[..., :6] * stats["rot_std"] + stats["rot_mean"]).cpu().numpy() for x in (left, right)]
    blended = np.empty_like(matrices[0])
    for frame in range(n):
        for joint in range(left.shape[2]):
            keys = Rotation.from_matrix(np.stack([matrices[0][0, frame, joint],
                                                  matrices[1][0, frame, joint]]))
            blended[0, frame, joint] = Slerp([0, 1], keys)([alpha[frame]]).as_matrix()[0]
    result[..., :6] = (torch.as_tensor(blended[..., :2, :].reshape(*left.shape[:-1], 6),
                                     device=left.device, dtype=left.dtype) - stats["rot_mean"]) / stats["rot_std"]
    weight = torch.linspace(0, 1, n, device=left.device)[None, :, None, None]
    result[..., 6:] = (1 - weight) * left[..., 6:] + weight * right[..., 6:]
    result[:, 0] = left[:, 0]
    result[:, -1] = right[:, -1]
    return result


def build_motion(method, model, codes, body, stats, curve, joints_meta, prompt_id, seed, steps,
                 proposals=None):
    """Compose canonical windows using the same transforms as generate.py.

    Independent proposals are canonicalized at frame zero, then placed at the
    preceding window's overlap origin. Bridge windows instead receive the exact
    preceding four poses in that coordinate frame.
    """
    _, names, height, leg, joint_count = joints_meta
    device = body["x"].device
    rotation, translation = torch.eye(3, device=device), torch.zeros(3, device=device)
    previous_x = previous_world = None
    output, stage_locals, anchors = [], [], []
    for stage in range(5):
        start = None
        if stage:
            centered_previous, ry, offset = recentre(previous_x, CLIP - OVERLAP, body, stats)
            translation = offset @ rotation + translation
            rotation = ry @ rotation
            start = centered_previous[:, -OVERLAP:]
        if stage == 0 or method != "empirical_keyframe_bridge":
            if proposals is None:
                raise ValueError("Independent proposals must be generated once and reused")
            x, _, _ = recentre(proposals[stage], 0, body, stats)
        else:
            torch.manual_seed(stable_seed(prompt_id, seed, stage))
            x = sample_window(model, body, codes[stage:stage + 1], start, curve, steps)
        if stage and method == "rotation_crossfade":
            x = x.clone()
            x[:, :OVERLAP] = rotation_crossfade(start, x[:, :OVERLAP], stats)
        local, world_batch = decode_world(x, stats, body, joint_count, rotation, translation)
        world = world_batch[0]
        if stage:
            old_tail = previous_world[-OVERLAP:]
            if method == "keyframe_overwrite":
                world = world.clone()
                world[:OVERLAP] = old_tail
            elif method == "rotation_crossfade":
                output[-1] = torch.cat([output[-1][:-OVERLAP], world[:OVERLAP]])
            anchors.append(float(torch.linalg.vector_norm(world[:OVERLAP] - old_tail, dim=-1).max()) * 100)
        output.append(world if stage == 0 else world[OVERLAP:])
        previous_x, previous_world = x, world
        stage_locals.append(local.detach().cpu().numpy())
    result = torch.cat(output)
    if result.shape[0] != 284:
        raise RuntimeError(f"Stitching produced {len(result)} rather than 284 frames")
    return result, stage_locals, anchors


def trajectory_metrics(trajectory, stage_locals, anchors):
    joints = trajectory.detach().cpu().numpy()
    # Score both overlap-entry and overlap-exit boundaries for every method.
    seams = [boundary for stage in range(1, 5)
             for boundary in (stage * (CLIP - OVERLAP), stage * (CLIP - OVERLAP) + OVERLAP)]
    pose, velocity, acceleration, jerk = [], [], [], []
    for seam in seams:
        pose.append(np.linalg.norm(joints[seam] - joints[seam - 1], axis=-1).mean() * 100)
        before = joints[seam - 1] - joints[seam - 2]
        after = joints[seam + 1] - joints[seam]
        velocity.append(np.linalg.norm(after - before, axis=-1).mean() * 30 * 100)
        acceleration.append(np.linalg.norm(joints[seam + 1] - 2 * joints[seam] + joints[seam - 1], axis=-1).mean() * 100)
        jerk.append(np.linalg.norm(joints[seam + 2] - 3 * joints[seam + 1] + 3 * joints[seam] - joints[seam - 1], axis=-1).mean() * 100)
    acc = np.diff(joints, n=2, axis=0)
    return dict(pose_discontinuity_cm=float(np.mean(pose)),
                velocity_discontinuity_cm_per_second=float(np.mean(velocity)),
                seam_acceleration_cm_per_frame2=float(np.mean(acceleration)),
                seam_jerk_cm_per_frame3=float(np.mean(jerk)),
                whole_clip_acceleration_cm_per_frame2=float(np.linalg.norm(acc, axis=-1).mean() * 100),
                exact_overlap_error_cm=float(np.mean(anchors)) if anchors else 0.0,
                output_frames=len(joints), output_seconds=len(joints) / 30)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--generator", type=Path, required=True)
    parser.add_argument("--prior", type=Path, required=True)
    parser.add_argument("--phi-model", type=Path, required=True)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--reuse-smoke", type=Path)
    parser.add_argument("--smoke", action="store_true", help="First five frozen prompts, one per skeleton; all seeds and methods")
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(f"Output already exists: {args.out}")
    if args.plan_only:
        phi_files = model_file_manifest(args.phi_model)
        args.out.mkdir(parents=True)
        rows = list(assignment_rows())
        write_csv(args.out / "prompt_seam_assignment.csv", rows)
        (args.out / "prompt_seam_plan.json").write_text(json.dumps(dict(
            source_run="contribution-prompt-seams-v1", prompts=len(rows), seeds=list(SEEDS),
            methods=list(METHODS), stages=5, overlap_frames=OVERLAP,
            output_frames=5 * CLIP - 4 * OVERLAP, output_seconds=(5 * CLIP - 4 * OVERLAP) / 30,
            stage_rows=len(rows) * len(SEEDS) * len(METHODS) * 5,
            prompt_seed_method_rows=len(rows) * len(SEEDS) * len(METHODS),
            generated_windows=len(rows) * len(SEEDS) * 9,
            planner_captions=len(rows) * 5, action_code_windows=len(rows) * len(SEEDS) * 5,
            bootstrap_unit="prompt_id", bootstrap_draws=1000, bootstrap_seed=args.seed,
            checkpoint_sha256=digest(args.generator), prior_sha256=digest(args.prior),
            phi_model_path=str(args.phi_model), phi_model_files=phi_files,
            data_index=str(args.data / "packed/index.json")), indent=2) + "\n")
        return
    if not args.manifest or not args.manifest.is_file():
        raise FileNotFoundError("Inference requires the frozen prompt assignment CSV from --plan-only")
    expected_assignments = list(assignment_rows())
    with args.manifest.open(newline="") as handle:
        assignments = list(csv.DictReader(handle))
    expected_keys = [tuple(str(row[key]) for key in expected_assignments[0]) for row in expected_assignments]
    observed_keys = [tuple(row[key] for key in expected_assignments[0]) for row in assignments]
    if observed_keys != expected_keys:
        raise ValueError("Frozen prompt assignment does not match the reviewed 32-prompt set")

    if digest(args.generator) != "ae8034cc69bb68a8d421f268b9b573c8fcb7b45a24f8b4fab8327afa3be95445":
        raise ValueError("Generator checkpoint hash mismatch")
    if digest(args.prior) != "63e2b25707bc9e580748b0b0d139270838c0483981009a8af26a2781912d28bf":
        raise ValueError("Prior checkpoint hash mismatch")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("Prompt seam inference requires the authorized CUDA allocation")
    store = Store(args.data)
    clips = Clips(store, "test", train=False, per_dataset=0)
    phi = Planner(str(args.phi_model), device=str(device), index_path=str(args.data / "packed/index.json"))
    if args.smoke:
        assignments = assignments[:5]
    plans, raw_plans, reused_ids = {}, {}, set()
    cached_actions = {}
    if args.reuse_smoke:
        prior_metadata = json.loads((args.reuse_smoke / "metadata.json").read_text())
        if prior_metadata["generator_sha256"] != digest(args.generator) or prior_metadata["prior_sha256"] != digest(args.prior):
            raise ValueError("Smoke checkpoint provenance mismatch")
        cached_plan = json.loads((args.reuse_smoke / "planner_outputs.json").read_text())
        plans, raw_plans = cached_plan["captions"], cached_plan["raw"]
        reused_ids = set(plans)
        if reused_ids != {row["prompt_id"] for row in assignments[:5]}:
            raise ValueError("Smoke prompt coverage differs from the fixed first-five selection")
        cached_actions = json.loads((args.reuse_smoke / "action_ids.json").read_text())
    for item in assignments:
        if item["prompt_id"] in reused_ids:
            continue
        plans[item["prompt_id"]], raw_plans[item["prompt_id"]] = phi.plan(item["prompt"], 5)
        if len(plans[item["prompt_id"]]) != 5:
            raise RuntimeError(f"Planner did not return five captions for {item['prompt_id']}")
    args.out.mkdir(parents=True)
    (args.out / "planner_outputs.json").write_text(json.dumps(
        dict(captions=plans, raw=raw_plans), indent=2) + "\n")
    del phi
    torch.cuda.empty_cache()

    prior = ActionLM(str(args.phi_model), half=True).to(device).eval()
    prior_checkpoint = torch.load(args.prior, map_location="cpu", weights_only=False)
    prior_step = prior_checkpoint.get("step")
    prior_state = prior_checkpoint["model"]
    required_prior = set(prior.trainable())
    missing_prior = required_prior - set(prior_state)
    unexpected_prior = set(prior_state) - set(prior.state_dict())
    if missing_prior or unexpected_prior:
        raise ValueError(f"Prior checkpoint incompatible: missing={sorted(missing_prior)}, unexpected={sorted(unexpected_prior)}")
    prior.load_state_dict(prior_state, strict=False)
    action_ids = {}
    for item in assignments:
        prompt_id = item["prompt_id"]
        for seed in SEEDS:
            if prompt_id in reused_ids:
                action_ids[(prompt_id, seed)] = torch.tensor(cached_actions[f"{prompt_id}/{seed}"],
                                                            dtype=torch.long, device=device)
                continue
            previous = torch.zeros(1, N_CHUNK, dtype=torch.long, device=device)
            ids = []
            for stage, caption in enumerate(plans[prompt_id]):
                audio = dict(audio=torch.zeros(1, CLIP, AUDIO_DIM, device=device),
                             has_audio=torch.tensor([False], device=device),
                             prev=previous, has_prev=torch.tensor([stage > 0], device=device))
                use = torch.tensor([[True, False, stage > 0]], device=device)
                torch.manual_seed(stable_seed(prompt_id, seed, "actions", stage))
                with torch.autocast("cuda", dtype=torch.float16, enabled=True):
                    previous = prior.sample([caption], audio, use)
                ids.append(previous.clone())
            action_ids[(prompt_id, seed)] = torch.cat(ids)
    (args.out / "action_ids.json").write_text(json.dumps(
        {f"{prompt}/{seed}": ids.cpu().tolist() for (prompt, seed), ids in action_ids.items()},
        indent=2) + "\n")
    del prior, prior_state, prior_checkpoint
    torch.cuda.empty_cache()

    model, step, gargs = load(args.generator, len(store.vocab), device)
    if not gargs.get("bridge"):
        raise ValueError("The prompt seam study requires the verified bridge generator checkpoint")
    checkpoint = torch.load(args.generator, map_location="cpu", weights_only=False)
    curve = torch.as_tensor(checkpoint["bridge_curve"], device=device)
    stats = {key: torch.as_tensor(value, device=device) for key, value in store.stats.items()}
    model.eval().requires_grad_(False)
    quantiles = training_quantiles(store, args.data)
    body_cache = {}
    for dataset in DATASETS:
        seq = next((i for i, entry in enumerate(store.seqs)
                    if entry["dataset"] == dataset and entry["split"] == "test" and entry["length"] >= CLIP), None)
        if seq is None:
            raise RuntimeError(f"No held-out test skeleton is available for {dataset}")
        clips.fixed = [(seq, 0)]
        body = {key: value[None].to(device) for key, value in clips[0].items()}
        body["hips"] = torch.as_tensor(store.sk["hips"][seq], device=device)
        body_cache[dataset] = body

    assignment_path = args.out / "prompt_seam_assignment.csv"
    write_csv(assignment_path, assignments)
    caption_rows, action_rows, stage_rows, summary_rows = [], [], [], []
    if args.reuse_smoke:
        def read_smoke(name):
            with (args.reuse_smoke / name).open(newline="") as handle:
                return list(csv.DictReader(handle))
        caption_rows = read_smoke("prompt_seam_captions.csv")
        action_rows = read_smoke("prompt_seam_actions.csv")
        stage_rows = [r for r in read_smoke("prompt_seam_stage_metrics.csv") if r["method"] in METHODS]
        summary_rows = [r for r in read_smoke("prompt_seam_summary.csv") if r["method"] in METHODS]
        if len(stage_rows) not in (150, 225) or len(summary_rows) not in (30, 45):
            raise ValueError("Incomplete smoke metrics cannot be reused")
    ckpt_hash, prior_hash = digest(args.generator), digest(args.prior)
    phi_files = model_file_manifest(args.phi_model)
    for item in assignments:
        prompt_id, dataset = item["prompt_id"], item["dataset"]
        captions = plans[prompt_id]
        for stage, caption in ([] if prompt_id in reused_ids else enumerate(captions)):
            caption_rows.append(dict(prompt_id=prompt_id, dataset=dataset, stage=stage,
                                     original_prompt=item["prompt"], caption=caption,
                                     planner_raw=raw_plans[prompt_id]))
        body = body_cache[dataset]
        joint_count = int(body["jmask"].sum())
        names = [store.vocab[index] for index in body["name_ids"][0, :joint_count].tolist()]
        parents = body["parents"][0, :joint_count].cpu().numpy().copy()
        parents[0] = -1
        height, leg = body_height(names, parents, body["offsets"][0, :joint_count].cpu().numpy())
        meta = (None, names, height, leg, joint_count)
        for seed in SEEDS:
            ids = action_ids[(prompt_id, seed)]
            for stage in ([] if prompt_id in reused_ids else range(5)):
                action_rows.append(dict(prompt_id=prompt_id, dataset=dataset, stage=stage, seed=seed,
                                        action_ids=" ".join(map(str, ids[stage].tolist())),
                                        pairing_key="prompt_id,stage,seed"))
            codes = ids_to_codes(model.encoder.fsq, ids.to(device))
            needed = [m for m in METHODS if not any(
                r["prompt_id"] == prompt_id and str(r["seed"]) == str(seed) and r["method"] == m
                for r in summary_rows)]
            if not needed:
                continue
            proposals = []
            with torch.no_grad():
                for stage in range(5):
                    torch.manual_seed(stable_seed(prompt_id, seed, stage))
                    proposals.append(sample_window(model, body, codes[stage:stage + 1], None, curve, args.steps))
            np.savez_compressed(args.out / f"proposal_tokens_{prompt_id}_seed{seed}.npz",
                                tokens=torch.stack(proposals).cpu().numpy(),
                                action_ids=ids.cpu().numpy(), seed=seed, prompt_id=prompt_id,
                                noise_seeds=np.asarray([stable_seed(prompt_id, seed, stage) for stage in range(5)],
                                                       dtype=np.int64))
            for method in needed:
                trajectory, stage_locals, anchor_errors = build_motion(
                    method, model, codes, body, stats, curve, meta, prompt_id, seed, args.steps, proposals)
                if seed == 0:
                    np.savez_compressed(args.out / f"preview_{prompt_id}_{method}.npz",
                                        joints=trajectory.cpu().numpy(), names=np.asarray(names),
                                        parents=parents, fps=30, captions=np.asarray(captions))
                if seed != 0:
                    np.savez_compressed(args.out / f"trajectory_{prompt_id}_seed{seed}_{method}.npz",
                                        joints=trajectory.cpu().numpy(), names=np.asarray(names),
                                        parents=parents, fps=30, captions=np.asarray(captions))
                summary = trajectory_metrics(trajectory, stage_locals, anchor_errors)
                summary_rows.append(dict(source_run="contribution-prompt-seams-v1", prompt_id=prompt_id,
                                         dataset=dataset, method=method, seed=seed,
                                         planner_captions=" || ".join(captions),
                                         checkpoint_sha256=ckpt_hash, prior_sha256=prior_hash,
                                         generator_step=step, nfe=args.steps, **summary,
                                         pairing_key="prompt_id,seed"))
                targets_by_stage = prompt_targets(item["prompt"])
                seam_rows = {stage: {} for stage in range(5)}
                for stage, seam in enumerate((None, 60, 116, 172, 228)):
                    if seam is not None:
                        seam_rows[stage] = dict(
                            pose_discontinuity_cm=float(np.linalg.norm(
                                trajectory[seam].cpu().numpy() - trajectory[seam - 1].cpu().numpy(), axis=-1).mean() * 100),
                            velocity_discontinuity_cm_per_second=float(np.linalg.norm(
                                ((trajectory[seam + 1] - trajectory[seam])
                                 - (trajectory[seam - 1] - trajectory[seam - 2])).cpu().numpy(),
                                axis=-1).mean() * 3000),
                            seam_acceleration_cm_per_frame2=float(np.linalg.norm(
                                (trajectory[seam + 1] - 2 * trajectory[seam] + trajectory[seam - 1]).cpu().numpy(), axis=-1).mean() * 100),
                            seam_jerk_cm_per_frame3=float(np.linalg.norm(
                                (trajectory[seam + 2] - 3 * trajectory[seam + 1] + 3 * trajectory[seam] - trajectory[seam - 1]).cpu().numpy(), axis=-1).mean() * 100))
                    segment = trajectory[stage * (CLIP - OVERLAP):stage * (CLIP - OVERLAP) + CLIP].cpu().numpy()
                    pct = percentile(descriptors(segment, names, height, leg), quantiles[dataset])
                    measured = pct
                    score = hit_fields(measured, targets_by_stage[stage])
                    stage_rows.append(dict(source_run="contribution-prompt-seams-v1", prompt_id=prompt_id,
                                           dataset=dataset, method=method, seed=seed, stage=stage,
                                           caption=captions[stage], requested_targets_json=json.dumps(targets_by_stage[stage], sort_keys=True),
                                           measured_percentiles_json=json.dumps(dict(zip(kin.NAMES, map(float, measured))), sort_keys=True),
                                           exact_keyframe_error_cm=(float(anchor_errors[stage - 1]) if stage > 0 else 0.0),
                                           whole_clip_acceleration_cm_per_frame2=summary["whole_clip_acceleration_cm_per_frame2"],
                                           **seam_rows[stage], **score,
                                           checkpoint_sha256=ckpt_hash, prior_sha256=prior_hash,
                                           pairing_key="prompt_id,stage,seed"))
                prompt_stage_rows = stage_rows[-5:]
                dial_hits = {}
                for dial_name in kin.NAMES:
                    dial_hits[f"hit_rate_{dial_name}"] = float(np.mean(
                        [int(row[f"hit_{dial_name}"]) for row in prompt_stage_rows]))
                summary_rows[-1].update(dial_hits)
                summary_rows[-1]["requested_attribute_hit_rate"] = float(np.mean(
                    [int(prompt_stage_rows[stage][f"hit_{dial}"])
                     for stage in range(5) for dial in kin.NAMES]))
        print(f"prompt seam: {prompt_id} {dataset}", flush=True)
    write_csv(args.out / "prompt_seam_captions.csv", caption_rows)
    write_csv(args.out / "prompt_seam_actions.csv", action_rows)
    write_csv(args.out / "prompt_seam_stage_metrics.csv", stage_rows)
    write_csv(args.out / "prompt_seam_summary.csv", summary_rows)
    (args.out / "metadata.json").write_text(json.dumps(dict(
        source_run="contribution-prompt-seams-v1", assignment_sha256=digest(assignment_path),
        reused_smoke_directory=str(args.reuse_smoke) if args.reuse_smoke else None,
        raw_token_archives="HOME only; excluded from Git; save independent proposals to avoid future GPU reruns",
        generator_sha256=ckpt_hash, prior_sha256=prior_hash, phi_model_files=phi_files,
        generator_step=step, prior_step=prior_step, script_sha256=SCRIPT_SHA256,
        torch_version=torch.__version__, cuda_version=torch.version.cuda,
        gpu_name=torch.cuda.get_device_name(),
        gpu_total_memory_bytes=torch.cuda.get_device_properties(0).total_memory,
        quantile_scope="per-dataset training windows, all five dials; differs from historical global non-level calibration",
        overlap_policy="4-frame local-rotation SLERP and root LERP; weights 0,1/3,2/3,1",
        seam_summary_scope="overlap entry and exit; stage metric rows are exit-only diagnostics",
        fixed_story_targets="explicit manner phrases are scored; narrative genre and direction are not scored",
        rotation_policy="existing generator FK and root recenter; crossfade uses quaternion shortest-path SLERP",
        stages=5, overlap_frames=OVERLAP, output_frames=5 * CLIP - 4 * OVERLAP,
        output_seconds=(5 * CLIP - 4 * OVERLAP) / 30, samples=len(summary_rows),
        expected_stage_rows=len(assignments) * len(SEEDS) * len(METHODS) * 5,
        actual_stage_rows=len(stage_rows), pairing_key="prompt_id,stage,seed",
        bootstrap_unit="prompt_id", bootstrap_draws=1000, bootstrap_seed=args.seed,
        normalization="per-dataset training-only quantiles recomputed from packed/dials.npz"), indent=2) + "\n")
    if len(stage_rows) != len(assignments) * len(SEEDS) * len(METHODS) * 5 or len(summary_rows) != len(assignments) * 9:
        raise RuntimeError(f"Prompt seam output count mismatch: {len(stage_rows)} stage, {len(summary_rows)} summary rows")


if __name__ == "__main__":
    main()
