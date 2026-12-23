"""Controlled fixed-checkpoint temporal shifts."""
import hashlib
from contextlib import contextmanager
import csv
import json
from pathlib import Path
import sys

import numpy as np
import torch

SCRIPT_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "experiments/sensitivity"), str(ROOT / "experiments/evaluation"),
                str(ROOT / "src")]
from eval_common import Evaluation, digest, noise_for, parser, position_metrics, sample, write_rows
from eval_beats import BEAT, bounce, lock_depth, read_tracks, score, sound_noise, speed_signal
from train import accel, feature_mask

GENERATOR_SHA = "ae8034cc69bb68a8d421f268b9b573c8fcb7b45a24f8b4fab8327afa3be95445"


def continuous_slices(length, shift):
    if not 0 < shift < length:
        raise ValueError("Shift must lie inside the clip")
    return (slice(0, shift), slice(shift, length))


def boundary_score(joints, real, feet, references, shift, support="both_segments"):
    """Score each continuous segment on its own, so no filter or difference crosses the wrap."""
    joints, real, feet = np.asarray(joints), np.asarray(real), np.asarray(feet)
    if joints.shape != real.shape or joints.ndim != 4 or not np.isfinite(joints).all():
        raise ValueError("Invalid paired joint arrays")
    slices = continuous_slices(joints.shape[1], shift)
    if support == "unwrapped_suffix":
        slices = slices[1:]
    elif support != "both_segments":
        raise ValueError(f"Unknown scoring support: {support}")
    parts = [p for segment in slices for p in joints[:, segment]]
    signals = dict(bounce=[bounce(p) for p in parts],
                   foot=[speed_signal(p, f) for segment in slices
                         for p, f in zip(joints[:, segment], feet)],
                   body=[speed_signal(p) for p in parts])
    result = {}
    for side, audio in references.items():
        beats = [a[:, BEAT] for segment in slices for a in audio[:, segment]]
        valid_count = sum(int(np.count_nonzero((np.flatnonzero(b) >= 10)
                                               & (np.flatnonzero(b) < len(b) - 10))) for b in beats)
        result[f"valid_beats_{side}"] = valid_count
        for name, values in signals.items():
            result[f"{name}_lock_{side}"] = lock_depth(values, beats)
    for name in signals:
        result[f"{name}_own_minus_wrong"] = result[f"{name}_lock_own"] - result[f"{name}_lock_wrong"]
    accelerations = [accel(torch.as_tensor(joints[:, segment])).numpy().ravel() for segment in slices]
    reference = [accel(torch.as_tensor(real[:, segment])).numpy().ravel() for segment in slices]
    generated_mean, reference_mean = np.concatenate(accelerations).mean(), np.concatenate(reference).mean()
    result.update(accel_cm_per_frame2=float(100 * generated_mean),
                  accel_ratio=float(generated_mean / max(reference_mean, 1e-8)),
                  acceleration_centers_per_window=sum(joints[:, s].shape[1] - 2 for s in slices),
                  boundary_protocol="independent_continuous_segments", scoring_support=support,
                  segment_lengths=";".join(str(joints[:, s].shape[1]) for s in slices))
    return result


@contextmanager
def shifted_positions(model, shift):
    """Temporarily shift temporal embeddings without changing model parameters."""
    hook = model.skel.register_forward_hook(lambda module, args, output: output.roll(shift, dims=1))
    try:
        yield
    finally:
        hook.remove()


def residual(prediction, base, independent, mask, shift, interior=False, exclude_root=False):
    """Normalized rotation-coordinate residual, returning numerator and denominator."""
    delta = prediction[..., :6] - base[..., :6].roll(shift, dims=1)
    reference = (independent[..., :6] - base[..., :6]).roll(shift, dims=1)
    valid = torch.ones(base.shape[1], dtype=torch.bool, device=base.device)
    if interior:
        valid[:] = False
        valid[shift + 6:base.shape[1] - 6] = True
    mask = mask.clone()
    if exclude_root:
        mask[:, 0] = 0
    active = mask[:, None, :, None] * valid[None, :, None, None]
    numerator = (delta.square() * active).sum((1, 2, 3)).sqrt()
    denominator = (reference.square() * active).sum((1, 2, 3)).sqrt()
    ratio = torch.where(denominator > 1e-8, numerator / denominator,
                        torch.full_like(numerator, float("nan")))
    return numerator.cpu().numpy(), denominator.cpu().numpy(), ratio.cpu().numpy(), int(valid.sum())


def main():
    p = parser(__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--audio-root", type=Path, required=True)
    p.add_argument("--plan-only", action="store_true")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--reuse-smoke", type=Path)
    p.add_argument("--boundary-replay", type=Path, help="Correct scoring only; reuse validated residuals, omit base/reference generation")
    args = p.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    with args.manifest.open(newline="") as handle:
        assignments = [r for r in csv.DictReader(handle) if r["dataset"] == "aistpp"]
    if len(assignments) != 20 or sum(int(r["n_windows"]) for r in assignments) != 68:
        raise ValueError("Expected fixed run-2811 AIST++ manifest: 20 sequences, 68 windows")
    if len({r["sequence_id"] for r in assignments}) != 20:
        raise ValueError("Duplicate source sequence assignments")
    if args.seeds != [0, 1, 2] or args.steps != 5:
        p.error("Protocol is frozen to seeds 0,1,2 and five Euler evaluations")
    metadata = dict(source_run="contribution-temporal-shift-v1",
                    source_manifest_sha256=digest(args.manifest),
                    checkpoint_sha256=digest(args.ckpt), source_sequences=20,
                    nfe=args.steps, packed_index_sha256=digest(Path(args.data) / "packed/index.json"),
                    packed_skeleton_sha256=digest(Path(args.data) / "packed/skeletons.npz"),
                    windows=68, seeds=args.seeds, shifts=[15, 30], mix=.2,
                    expected_generated_windows=2856, expected_metric_rows=600,
                    expected_residual_rows=8160, keyframes="none",
                    bootstrap_draws=1000, bootstrap_seed=2026,
                    primary_cluster="sequence_id", sensitivity_cluster="track",
                    script_sha256=SCRIPT_SHA256,
                    comparison_scope="fixed-checkpoint inference sensitivity; no causal claim")
    if metadata["checkpoint_sha256"] != GENERATOR_SHA:
        raise ValueError("Unexpected generator checkpoint hash")
    if args.plan_only:
        args.out.mkdir(parents=True)
        write_rows(args.out / "source_assignment.csv", assignments)
        (args.out / "plan.json").write_text(json.dumps(metadata, indent=2) + "\n")
        return
    if args.smoke:
        first = assignments[0]
        second = next(r for r in assignments if r["track"] != first["track"])
        assignments = [first, second]
    actual_windows = sum(int(r["n_windows"]) for r in assignments)
    metadata.update(source_sequences=len(assignments), windows=actual_windows, smoke=args.smoke,
                    expected_generated_windows=14 * actual_windows * 3,
                    expected_metric_rows=len(assignments) * 30,
                    expected_residual_rows=actual_windows * 120)
    diagnostic_rows = {}
    if args.boundary_replay:
        original = json.loads((args.boundary_replay / "metadata.json").read_text())
        for field in ("checkpoint_sha256", "source_manifest_sha256", "nfe", "packed_index_sha256", "packed_skeleton_sha256"):
            if original[field] != metadata[field]:
                raise ValueError(f"Boundary replay input mismatch: {field}")
        with (args.boundary_replay / "temporal_metrics.csv").open(newline="") as handle:
            diagnostic_rows = {tuple(r[k] for k in ("sequence_id", "family", "condition", "shift", "seed")): r
                               for r in csv.DictReader(handle)}
        metadata.update(source_run="contribution-temporal-boundary-v2",
                        residual_source_run=original["source_run"],
                        original_residual_sha256=digest(args.boundary_replay / "temporal_residuals.csv"),
                        expected_generated_windows=10 * actual_windows * 3,
                        expected_metric_rows=len(assignments) * 60,
                        boundary_protocol="filter/difference continuous segments separately; no cross-wrap beat contexts")
    ev = Evaluation(args)
    if not ev.bridged:
        raise ValueError("The verified bridge checkpoint is required")
    metadata.update(torch_version=torch.__version__, cuda_version=torch.version.cuda,
                    gpu_name=torch.cuda.get_device_name(),
                    gpu_total_memory_bytes=torch.cuda.get_device_properties(0).total_memory)
    tracks = read_tracks(args.audio_root)["aistpp"]
    projector = torch.randn((2, ev.store.maxj * 9), generator=torch.Generator().manual_seed(0)).to(ev.device)
    metadata["audio_feature_sha256"] = {
        track: digest(args.audio_root / "audio_30fps" / (track + ".npy"))
        for track in sorted({r[key] for r in assignments for key in ("track", "donor_track")})}
    metric_rows, residual_rows, reused_sequences = [], [], set()
    if args.reuse_smoke:
        prior = json.loads((args.reuse_smoke / "metadata.json").read_text())
        for key in ("source_manifest_sha256", "checkpoint_sha256", "nfe", "packed_index_sha256", "packed_skeleton_sha256"):
            if prior[key] != metadata[key]:
                raise ValueError(f"Cannot reuse temporal smoke with different {key}")
        with (args.reuse_smoke / "temporal_metrics.csv").open(newline="") as handle:
            metric_rows = list(csv.DictReader(handle))
        with (args.reuse_smoke / "temporal_residuals.csv").open(newline="") as handle:
            residual_rows = list(csv.DictReader(handle))
        if len(metric_rows) != (120 if args.boundary_replay else 60) or len(residual_rows) != 840:
            raise ValueError("Incomplete temporal smoke outputs")
        reused_sequences = {int(r["sequence_id"]) for r in metric_rows}
        if len(reused_sequences) != 2 or not reused_sequences.issubset({int(r["sequence_id"]) for r in assignments}):
            raise ValueError("Unexpected reused sequence identities")
    metadata.update(reused_smoke_directory=str(args.reuse_smoke) if args.reuse_smoke else None,
                    reused_metric_rows=len(metric_rows), reused_residual_rows=len(residual_rows))
    if args.boundary_replay:
        eligible = {r["sequence_id"] for r in assignments}
        with (args.boundary_replay / "temporal_residuals.csv").open(newline="") as handle:
            residual_rows = [r for r in csv.DictReader(handle) if r["sequence_id"] in eligible]
        metadata.update(reused_residual_rows=len(residual_rows),
                        newly_generated_windows=30 * sum(int(r["n_windows"]) for r in assignments
                                                        if int(r["sequence_id"]) not in reused_sequences))
    for row in assignments:
        seq, start, count = int(row["sequence_id"]), int(row["start"]), int(row["n_windows"])
        if seq in reused_sequences:
            continue
        entry = ev.store.seqs[seq]
        if entry["split"] != "test" or entry["music"] != row["track"]:
            raise ValueError("Source sequence/split/track identity mismatch")
        if start < 0 or start + 60 * count > entry["length"]:
            raise ValueError("Motion window assignment exceeds source sequence")
        items = [(seq, start + 60 * k) for k in range(count)]
        batch = ev.batch(items)
        refs = {}
        for side, track in (("own", row["track"]), ("wrong", row["donor_track"])):
            values = tracks[track][start:start + 60 * count]
            if len(values) != 60 * count:
                raise ValueError(f"Audio shorter than fixed window assignment: {track}")
            refs[side] = values.reshape(count, 60, -1)
        shape = sound_noise(torch.as_tensor(refs["own"], device=ev.device)[:, :, 37:39],
                            projector, feature_mask(batch["jmask"]))
        codes, _ = ev.encode(batch)
        real = ev.decode(batch["x"], batch)
        for seed in args.seeds:
            cache = dict(real_joints=real[:, :, :int(batch["jmask"][0].sum())].cpu().numpy(),
                         feet=batch["feet"].cpu().numpy(), own_audio=refs["own"], wrong_audio=refs["wrong"])
            eps, eps_other = noise_for(batch, items, seed), noise_for(batch, items, seed + 10000)
            for family in ("ordinary", "beat_own_0.2"):
                mix = .2 if family.startswith("beat") else 0
                z = (1 - mix * mix) ** .5 * eps + mix * shape
                other_z = (1 - mix * mix) ** .5 * eps_other + mix * shape
                base = independent = None
                if not args.boundary_replay:
                    base = sample(ev, batch, codes, z)
                    independent = sample(ev, batch, codes, other_z)
                    if not torch.isfinite(base).all() or not torch.isfinite(independent).all():
                        raise RuntimeError(f"Invalid reference generation at sequence={seq}, seed={seed}")
                for shift in (15, 30):
                    conditions = ["coupled"]
                    if mix:
                        conditions = ["noise_only", "phase_only", "coupled", "position_aligned"]
                    for condition in conditions:
                        reference = refs
                        shifted_codes = codes
                        if condition == "noise_only":
                            shifted_z = (1 - mix * mix) ** .5 * eps.roll(shift, 1) + mix * shape
                        elif condition == "phase_only":
                            shifted_z = (1 - mix * mix) ** .5 * eps + mix * shape.roll(shift, 1)
                        else:
                            shifted_z = z.roll(shift, 1)
                            shifted_codes = codes.roll(shift // 15, 1)
                        if condition in ("phase_only", "coupled", "position_aligned"):
                            reference = {side: np.roll(values, shift, axis=1) for side, values in refs.items()}
                        if condition == "position_aligned":
                            with shifted_positions(ev.model, shift):
                                predicted = sample(ev, batch, shifted_codes, shifted_z)
                        else:
                            predicted = sample(ev, batch, shifted_codes, shifted_z)
                        if not torch.isfinite(predicted).all():
                            raise RuntimeError(f"Invalid shifted generation at sequence={seq}, seed={seed}, condition={condition}, shift={shift}")
                        joints = ev.decode(predicted, batch)
                        quality = {k: float(np.mean(v[np.isfinite(v)])) if np.isfinite(v).any() else np.nan
                                   for k, v in position_metrics(joints, real, batch).items()
                                   if k in ("accel_ratio", "accel_cm_per_frame2")}
                        common = dict(source_run=metadata["source_run"], sequence_id=seq,
                                      track=row["track"], donor_track=row["donor_track"], donor_fallback=row["donor_fallback"],
                                      start=start, n_windows=count, family=family,
                                      condition=condition, shift=shift, seed=seed)
                        if args.boundary_replay:
                            n = int(batch["jmask"][0].sum())
                            motion = joints[:, :, :n].cpu().numpy()
                            lookup = diagnostic_rows[(str(seq), family, condition, str(shift), str(seed))]
                            replay_delta = abs(quality["accel_cm_per_frame2"] - float(lookup["accel_cm_per_frame2"]))
                            if replay_delta > 1e-5:
                                raise ValueError(f"Replay does not match prior trajectory statistics: {replay_delta}")
                            for support in ("unwrapped_suffix", "both_segments"):
                                corrected = boundary_score(motion, np.roll(cache["real_joints"], shift, axis=1),
                                                           cache["feet"], reference, shift, support)
                                metric_rows.append(common | corrected | dict(
                                    replay_whole_accel_abs_difference=replay_delta,
                                    scoring_source_run=metadata["source_run"]))
                            cache[f"{family}__{condition}__{shift}"] = motion
                        else:
                            metric_rows.append(common | score(joints, batch, reference) | quality)
                        if not args.boundary_replay:
                            for scope, exclude_root in (("all_rotations", False), ("articulation_rotations", True)):
                                for interior in (False, True):
                                    num, den, error, frames = residual(predicted, base, independent,
                                                                       batch["jmask"], shift, interior, exclude_root)
                                    for k, item in enumerate(items):
                                        residual_rows.append(common | dict(
                                            start=item[1], support="nonwrapped_interior" if interior else "circular_all",
                                            feature_scope=scope, support_frames=frames,
                                            numerator=float(num[k]), denominator=float(den[k]),
                                            equivariance_error=float(error[k]), missing_ratio=int(not np.isfinite(error[k])),
                                            interpretation="conditional_equivariance" if condition in ("coupled", "position_aligned")
                                            else "partial_conditioning_intervention"))
            if args.boundary_replay:
                np.savez_compressed(args.out / f"motion_seq{seq}_seed{seed}.npz", **cache)
        print(f"Temporal shifts: sequence={seq}, metric rows={len(metric_rows)}", flush=True)
    write_rows(args.out / "temporal_metrics.csv", metric_rows)
    write_rows(args.out / "temporal_residuals.csv", residual_rows)
    (args.out / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    if len(metric_rows) != metadata["expected_metric_rows"] or len(residual_rows) != metadata["expected_residual_rows"]:
        raise RuntimeError(f"Unexpected output counts: {len(metric_rows)}, {len(residual_rows)}")


if __name__ == "__main__":
    main()
