"""Fixed-checkpoint inference sensitivity analysis for keyframe noise width.

The four initializations are evaluated with one bridge-trained checkpoint. The
Albergo-style binary-mask base is an inference-time diagnostic because its
original paper trains the velocity field for that base distribution.
"""
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "experiments/sensitivity"), str(ROOT / "experiments/evaluation"),
                str(ROOT / "src")]

from eval_common import (CLIP, Evaluation, batches, digest, noise_for, parser, rotations,
                         sequence_ids, write_rows)
from eval_motion import (global_quaternions, lafan_training_std, lafan_yaw,
                         npss_parts, spectral_scores)
from dataset import Store
from train import SK_KEYS, accel, band_of, bridge, feature_mask

METHODS = ("binary_mask_albergo_style", "binary_width_interpolated_mean",
           "linear_distance_ramp", "empirical_bridge_width")
GAPS = (5, 15, 30, 45)
SEEDS = (0, 1, 2)


def initialize(x1, kf, curve, method):
    """Return base pose and per-frame noise width for one named variant."""
    interpolated, empirical = bridge(x1, kf, curve)
    observed = kf > 0.5
    if method == "binary_mask_albergo_style":
        mask = kf[:, :, None, None]
        return x1 * mask, (~observed).to(x1.dtype)
    if method == "binary_width_interpolated_mean":
        return interpolated, (~observed).to(x1.dtype)
    if method == "linear_distance_ramp":
        b, t = kf.shape
        idx = torch.arange(t, device=kf.device)[None].expand(b, t)
        on = observed
        prev = torch.where(on, idx, torch.full_like(idx, -1)).cummax(1).values
        nxt = torch.where(on, idx, torch.full_like(idx, 10 * t)).flip(1).cummin(1).values.flip(1)
        has_prev, has_next = prev >= 0, nxt < t
        left = torch.where(has_prev, idx - prev, torch.full_like(idx, t))
        right = torch.where(has_next, nxt - idx, torch.full_like(idx, t))
        distance = torch.minimum(left, right).clamp(min=0, max=CLIP - 1).to(x1.dtype)
        width = (distance / (CLIP - 1)).sqrt().clamp(max=1)
        width = torch.where(on, torch.zeros_like(width), width)
        return interpolated, width
    if method == "empirical_bridge_width":
        return interpolated, empirical
    raise ValueError(f"Unknown noise-width method: {method}")


def sample_variant(ev, batch, codes, kf, noise, method):
    """Integrate the frozen flow with one initialization and width curve."""
    x1 = batch["x"]
    b, width = initialize(x1, kf, ev.curve, method)
    fm = feature_mask(batch["jmask"])
    w = width[:, :, None, None]
    obs = x1 * kf[:, :, None, None]
    x = (b + w * noise) * fm
    sk = {key: batch[key] for key in SK_KEYS}
    with torch.no_grad():
        for step in range(ev.args.steps):
            t = x.new_full((len(x),), step / ev.args.steps)
            with ev.amp():
                velocity = ev.model(x, t, sk, codes, obs, kf).float()
            x = x + w * velocity * fm / ev.args.steps
    return x


def lafan_protocol(ev, ids):
    """Return the exact normalization and yaw protocol used by eval_motion.lafan."""
    raw = Path(ev.args.data).resolve().parents[1] / "raw/lafan1"
    train_ids = [i for i, entry in enumerate(ev.store.seqs)
                 if entry["dataset"] == "lafan1" and entry["split"] in ("train", "val")]
    official = all((raw / (ev.store.seqs[i]["name"] + ".bvh")).is_file() for i in train_ids)
    if official:
        std = lafan_training_std(ev, raw, train_ids)
    else:
        from eval_common import windows
        calibration = windows(ev.store, train_ids, 8, stride=40)
        decoded = [ev.decode(batch["x"], batch)[:, :, :22].cpu().numpy()
                   for batch in (ev.batch(chunk) for chunk in batches(calibration, ev.args.batch_size))]
        std = np.concatenate(decoded).std((0, 1)).clip(1e-6)
    return raw, train_ids, std, official


def row_metrics(ev, batch, generated, reference, kf, gap, start, std, official):
    """Calculate LaFAN benchmark metrics and absolute keyframe/seam roughness."""
    joints = ev.decode(generated, batch)
    real = ev.decode(reference, batch)
    count = int(batch["jmask"][0].sum())
    key_last = 10 + gap
    missing = slice(10, key_last)
    if official:
        yaw = lafan_yaw(rotations(ev, reference)[:, 9, 0].cpu().numpy())
    else:
        yaw = np.broadcast_to(np.eye(3), (len(generated), 3, 3))
    real_pos = real[:, :, :22].cpu().numpy()
    pred_pos = joints[:, :, :22].cpu().numpy()
    q_ref = global_quaternions(ev, reference, batch, yaw)[:, missing]
    q_pred = global_quaternions(ev, generated, batch, yaw)[:, missing]
    q_pred *= np.where((q_pred[:, :1] * q_ref[:, :1]).sum(-1, keepdims=True) < 0, -1., 1.)
    delta = np.einsum("bij,btqj->btqi", yaw, pred_pos[:, missing] - real_pos[:, missing])
    l2p = np.linalg.norm((delta / std).reshape(len(generated), gap, -1), axis=-1).mean(1)
    l2q = np.linalg.norm((q_pred - q_ref).reshape(len(generated), gap, -1), axis=-1).mean(1)
    num, den = npss_parts(q_ref, q_pred)
    position_error = np.linalg.norm(pred_pos[:, missing] - real_pos[:, missing], axis=-1).mean((1, 2)) * 100
    spectrum_error = spectral_scores(joints[:, missing], real[:, missing], batch)

    active = batch["jmask"][:, None, :]
    key_error = (joints - real).norm(dim=-1) * active
    landing = 100 * key_error[:, key_last].sum(1) / active.sum((1, 2)).clamp_min(1)
    acceleration = accel(joints) * active
    seam_mask = band_of(kf)[:, 1:-1, None]
    seam = 100 * (acceleration * seam_mask * active).sum((1, 2)) / (
        seam_mask * active).sum((1, 2)).clamp_min(1)
    whole = 100 * acceleration.sum((1, 2)) / (
        acceleration.shape[1] * active.sum((1, 2))).clamp_min(1)
    return [dict(l2p=float(l2p[i]), l2q=float(l2q[i]),
                 position_error_cm=float(position_error[i]),
                 articulation_power_wasserstein_hz=float(spectrum_error[i]),
                 npss_numerator=float(num[i]),
                 npss_weight=float(den[i]), npss=float(num[i] / max(den[i], 1e-12)),
                 landing_cm=float(landing[i]), seam_accel_cm_per_frame2=float(seam[i]),
                 whole_accel_cm_per_frame2=float(whole[i]), generated_frames=gap,
                 valid_joints=count, lafan_protocol=("ubisoft_official" if official else "packed_fallback"))
            for i in range(len(generated))]


def write_csv(path, rows):
    if not rows:
        raise ValueError(f"Refusing to write an empty metric table: {path}")
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    p = parser(__doc__)
    p.set_defaults(batch_size=16)
    p.add_argument("--gaps", nargs="+", type=int, default=list(GAPS), choices=GAPS)
    p.add_argument("--source-run", default="contribution-noise-width-v1")
    p.add_argument("--plan-only", action="store_true")
    p.add_argument("--manifest", type=Path)
    p.add_argument("--execution-gap", type=int, choices=GAPS, help="Execute one gap shard of the unchanged full manifest")
    p.add_argument("--reuse-smoke", type=Path, help="Reuse validated metrics from the same null-action smoke run")
    p.add_argument("--smoke", action="store_true", help="Use one existing assigned window per source sequence, every gap, variant, and seed")
    args = p.parse_args()
    if args.split != "test":
        p.error("Noise-width evaluation is frozen to the LaFAN1 test split.")
    if args.plan_only:
        if args.out.exists():
            p.error(f"Plan output path already exists: {args.out}")
        store = Store(args.data)
        ids = dict(sequence_ids(store, "test"))["lafan1"]
        items = [(seq, start) for seq in ids
                 for start in range(0, store.seqs[seq]["length"] - 65, 40)]
        if len(items) != 2232 or len(ids) != 13:
            raise RuntimeError(f"Frozen LaFAN1 selector changed: {len(ids)} sequences, {len(items)} windows")
        assignments = [dict(dataset="lafan1", sequence_id=seq, sequence=store.seqs[seq]["name"],
                            start=start, gap=gap, method=method, seed=seed,
                            noise_key=f"{seed}/{seq}/{start}", pairing_key="dataset,sequence_id,start,gap,seed")
                       for gap in args.gaps for seq, start in items for seed in args.seeds for method in METHODS]
        args.out.mkdir(parents=True, exist_ok=False)
        write_rows(args.out / "noise_width_assignment.csv", assignments)
        assignment_hash = digest(args.out / "noise_width_assignment.csv")
        (args.out / "noise_width_plan.json").write_text(json.dumps(dict(
            source_run=args.source_run, split="test", dataset="lafan1", sequences=len(ids),
            source_windows=len(items), gaps=args.gaps, seeds=args.seeds, methods=list(METHODS),
            assignment_rows=len(assignments), assignment_sha256=assignment_hash,
            checkpoint_path=str(args.ckpt), checkpoint_sha256=digest(args.ckpt), nfe=args.steps,
            bootstrap_unit="source sequence", bootstrap_draws=1000, bootstrap_seed=2026), indent=2) + "\n")
        print(f"wrote frozen assignment of {len(assignments)} rows to {args.out}", flush=True)
        return
    if not args.manifest or not args.manifest.is_file():
        p.error("Inference requires --manifest from a completed --plan-only run.")
    if args.out.exists():
        p.error(f"Output path already exists: {args.out}")
    args.parts = ["keyframes"]
    args.samplers = []
    args.gaussian_diagnostic = True
    if digest(args.ckpt) != "ae8034cc69bb68a8d421f268b9b573c8fcb7b45a24f8b4fab8327afa3be95445":
        raise ValueError("Generator checkpoint SHA-256 does not match the verified bridge checkpoint")
    ev = Evaluation(args)
    if not ev.bridged:
        raise ValueError("Sensitivity evaluation requires the verified bridge checkpoint")
    ids = dict(sequence_ids(ev.store, "test"))["lafan1"]
    items = [(seq, start) for seq in ids
             for start in range(0, ev.store.seqs[seq]["length"] - 65, 40)]
    with args.manifest.open(newline="") as handle:
        planned = list(csv.DictReader(handle))
    expected_keys = {(str(seq), str(start), str(gap), method, str(seed))
                     for gap in args.gaps for seq, start in items
                     for seed in args.seeds for method in METHODS}
    actual_keys = {(r["sequence_id"], r["start"], r["gap"], r["method"], r["seed"]) for r in planned}
    if len(items) != 2232 or len(ids) != 13 or actual_keys != expected_keys or len(planned) != len(expected_keys):
        raise RuntimeError("The frozen assignment does not match the verified LaFAN1 selector and requested variants")
    if args.smoke:
        items = [next(item for item in items if item[0] == seq) for seq in ids]
    plan_file_hash = digest(args.manifest)
    _, train_ids, std, official = lafan_protocol(ev, ids)
    curve_hash = hashlib.sha256(np.ascontiguousarray(ev.curve.cpu().numpy()).tobytes()).hexdigest()
    metadata = ev.metadata | dict(
        source_run=args.source_run, lafan_sequences=len(ids), lafan_windows=len(items),
        assignment_csv=str(args.manifest), assignment_sha256=plan_file_hash,
        gaps=args.gaps, methods=list(METHODS), seeds=args.seeds,
        checkpoint_mode="fixed_checkpoint_inference_time_sensitivity",
        comparison_scope="not_a_matched_training_comparison", nfe=args.steps,
        spectral_metric="eval_motion.spectral_scores over the missing frames",
        keyframe_protocol="10 observed past frames and one future goal at frame 10 + gap",
        latent_action_condition="null_action; matches eval_motion.lafan primary protocol",
        training_normalization_sequences=len(train_ids), lafan_normalization=("ubisoft_official" if official else "packed_fallback"),
        checkpoint_curve_sha256=curve_hash,
        hand_ramp="sqrt(min(distance_to_nearest_keyframe,59)/59); zero on observed frames",
        albergo_definition="x0 = mask*x_known + (1-mask)*Gaussian; mask=observed keyframe frames",
        expected_metric_rows=len(items) * len(args.gaps) * len(METHODS) * len(args.seeds),
        expected_diversity_rows=len(items) * len(args.gaps) * len(METHODS),
        pairing_key="dataset,sequence_id,start,gap,seed",
        bootstrap_unit="source sequence", bootstrap_draws=1000, bootstrap_seed=2026)
    (args.out / "metadata.json").write_text(json.dumps(metadata, indent=2, default=str) + "\n")
    rows, diversity_rows = [], []
    executed_gaps = [args.execution_gap] if args.execution_gap else args.gaps
    reused_pairs = set()
    if args.reuse_smoke:
        prior_meta = json.loads((args.reuse_smoke / "metadata.json").read_text())
        for field in ("checkpoint_sha256", "latent_action_condition", "nfe", "assignment_sha256"):
            if prior_meta[field] != metadata[field]:
                raise ValueError(f"Smoke provenance differs for {field}")
        with (args.reuse_smoke / "noise_width_metrics.csv").open(newline="") as handle:
            rows = [r for r in csv.DictReader(handle) if int(r["gap"]) in executed_gaps]
        with (args.reuse_smoke / "noise_width_diversity.csv").open(newline="") as handle:
            diversity_rows = [r for r in csv.DictReader(handle) if int(r["gap"]) in executed_gaps]
        if len(rows) != 13 * len(executed_gaps) * 12:
            raise ValueError("Smoke row coverage mismatch")
        reused_pairs = {(int(r["sequence_id"]), int(r["start"])) for r in rows}
    for gap in executed_gaps:
        for chosen in batches([item for item in items if item not in reused_pairs], args.batch_size):
            batch = ev.batch(chosen)
            reference = batch["x"]
            kf = reference.new_zeros((len(chosen), CLIP))
            kf[:, :10] = 1.0
            key = 10 + gap
            kf[:, key] = 1.0
            codes = None
            generated = {method: [] for method in METHODS}
            for seed in args.seeds:
                noise = noise_for(batch, chosen, seed)
                for method in METHODS:
                    x = sample_variant(ev, batch, codes, kf, noise, method)
                    generated[method].append(ev.decode(x, batch)[:, :, :22].cpu().numpy())
                    if args.smoke and seed == args.seeds[0] and chosen[0] == items[0]:
                        np.savez_compressed(args.out / f"preview_gap{gap}_{method}.npz",
                                            joints=ev.decode(x, batch)[0, :, :22].cpu().numpy(),
                                            real_joints=ev.decode(reference, batch)[0, :, :22].cpu().numpy(),
                                            fps=30, keyframe_mask=kf[0].cpu().numpy())
                    scores = row_metrics(ev, batch, x, reference, kf, gap, key, std, official)
                    for item, score in zip(chosen, scores):
                        seq, start = item
                        rows.append(dict(source_run=args.source_run, dataset="lafan1", sequence_id=seq,
                                         sequence=ev.store.seqs[seq]["name"], start=start, gap=gap,
                                         method=method, seed=seed, reference_run="67022732_laFan_protocol",
                                         checkpoint_sha256=ev.metadata["checkpoint_sha256"], **score))
            for method, values in generated.items():
                stack = np.stack(values, axis=0)[:, :, 10:10 + gap]
                diffs = []
                for left in range(len(args.seeds)):
                    for right in range(left + 1, len(args.seeds)):
                        diffs.append(np.linalg.norm(stack[left] - stack[right], axis=-1).mean((1, 2)) * 100)
                diversity = np.mean(diffs, axis=0)
                for item, value in zip(chosen, diversity):
                    seq, start = item
                    diversity_rows.append(dict(source_run=args.source_run, dataset="lafan1",
                                               sequence_id=seq, sequence=ev.store.seqs[seq]["name"],
                                               start=start, gap=gap, method=method,
                                               diversity_cm=float(value), seeds=";".join(map(str, args.seeds)),
                                               checkpoint_sha256=ev.metadata["checkpoint_sha256"]))
        print(f"noise width: gap={gap} rows={len(rows)}", flush=True)
    expected_rows = len(items) * len(executed_gaps) * len(METHODS) * len(args.seeds)
    expected_diversity = len(items) * len(executed_gaps) * len(METHODS)
    if len(rows) != expected_rows or len(diversity_rows) != expected_diversity:
        raise RuntimeError(f"Output count mismatch: {len(rows)}/{expected_rows}, {len(diversity_rows)}/{expected_diversity}")
    metadata.update(executed_gaps=executed_gaps, expected_metric_rows=expected_rows,
                    expected_diversity_rows=expected_diversity, reused_smoke_rows=len(reused_pairs) * len(executed_gaps) * 12)
    (args.out / "metadata.json").write_text(json.dumps(metadata, indent=2, default=str) + "\n")
    write_csv(args.out / "noise_width_metrics.csv", rows)
    write_csv(args.out / "noise_width_diversity.csv", diversity_rows)
    print(f"wrote {len(rows)} metric rows and {len(diversity_rows)} diversity rows to {args.out}", flush=True)


if __name__ == "__main__":
    main()
