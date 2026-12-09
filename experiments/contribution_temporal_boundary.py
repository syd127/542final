"""Boundary-safe scoring for circular temporal-shift diagnostics.

Filter and difference each continuous segment independently. No beat-lag or
acceleration window crosses the circular seam. Uses the original metric helpers.
"""
import numpy as np
import torch

from music import BEAT, bounce, lock_depth, speed_signal
from train import accel


def continuous_slices(length, shift):
    if not 0 < shift < length:
        raise ValueError("Shift must lie inside the clip")
    return (slice(0, shift), slice(shift, length))


def boundary_score(joints, real, feet, references, shift, support="both_segments"):
    """Score existing generated arrays without smoothing across the wrap."""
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
