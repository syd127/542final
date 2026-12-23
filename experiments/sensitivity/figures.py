"""Plot validated contribution aggregates; preserve prior publication figures."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

COLORS = ("#0072B2", "#D55E00", "#009E73", "#CC79A7")
WIDTH_METHODS = ("binary_mask_albergo_style", "binary_width_interpolated_mean",
                 "linear_distance_ramp", "empirical_bridge_width")
WIDTH_LABELS = ("Binary mask (diagnostic)", "Binary width + interpolated mean",
                "Hand-designed ramp", "Checkpoint width curve")
SEAM_METHODS = ("keyframe_overwrite", "rotation_crossfade", "empirical_keyframe_bridge")


def read(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def save(fig, out, name):
    for extension in ("pdf", "png"):
        target = out / (name + "." + extension)
        if target.exists():
            raise FileExistsError(target)
        fig.savefig(target, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def width_figure(rows, metrics, title, out, name):
    fig, axes = plt.subplots(2, 2, figsize=(9, 6), constrained_layout=True)
    for ax, (metric, label) in zip(axes.ravel(), metrics):
        for method, method_label, color in zip(WIDTH_METHODS, WIDTH_LABELS, COLORS):
            selected = sorted([r for r in rows if r["method"] == method and r["metric"] == metric],
                              key=lambda r: int(r["gap"]))
            if len(selected) != 4:
                raise ValueError(f"Expected all four gaps for {metric}/{method}")
            x = np.array([int(r["gap"]) for r in selected])
            y = np.array([float(r["estimate"]) for r in selected])
            low = np.array([float(r["ci_low"]) for r in selected])
            high = np.array([float(r["ci_high"]) for r in selected])
            ax.plot(x, y, "o-", color=color, label=method_label, ms=4, lw=1.3)
            ax.fill_between(x, low, high, color=color, alpha=.13)
        selected_all = [r for r in rows if r["metric"] == metric]
        lo_values = np.array([float(r["ci_low"]) for r in selected_all])
        hi_values = np.array([float(r["ci_high"]) for r in selected_all])
        if np.all(lo_values > 0) and hi_values.max() / lo_values.min() > 20:
            ax.set_yscale("log")
            label += " (log scale)"
        ax.set(xlabel="Missing frames", ylabel=label, xticks=(5, 15, 30, 45))
        ax.grid(alpha=.2)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=2, frameon=False)
    fig.suptitle(title + "\nFixed checkpoint; null actions; pointwise 95% sequence-cluster CIs",
                 fontsize=11)
    save(fig, out, name)


def seam_figure(rows, out):
    metrics = (
        ("pose_discontinuity_cm", "Pose step (cm)"),
        ("seam_acceleration_cm_per_frame2", "Seam acceleration (cm/frame²)"),
        ("seam_jerk_cm_per_frame3", "Seam jerk (cm/frame³)"),
        ("requested_attribute_hit_rate", "Requested attribute hit rate"),
    )
    fig, axes = plt.subplots(2, 2, figsize=(8, 6), constrained_layout=True)
    for ax, (metric, label) in zip(axes.ravel(), metrics):
        for i, method in enumerate(SEAM_METHODS):
            selected = [r for r in rows if r["method"] == method and r["metric"] == metric]
            if len(selected) != 1:
                raise ValueError(f"Expected one aggregate for {method}/{metric}")
            row = selected[0]
            y, low, high = (float(row[key]) for key in ("estimate", "ci_low", "ci_high"))
            ax.plot(i, y, "o", color=COLORS[i], ms=6)
            ax.vlines(i, low, high, color=COLORS[i], lw=2)
        ax.set(ylabel=label, xticks=range(3),
               xticklabels=("Overwrite", "Crossfade", "Bridge"), xlim=(-.5, 2.5))
        if metric == "requested_attribute_hit_rate":
            from matplotlib.ticker import PercentFormatter
            ax.set_ylim(0, 1)
            ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(axis="y", alpha=.2)
    fig.suptitle("Prompt-generated multi-window stitching\nMatched inputs; pointwise 95% prompt-cluster CIs",
                 fontsize=11)
    save(fig, out, "prompt_seams")


def seam_dial_figure(rows, out):
    from matplotlib.ticker import PercentFormatter
    fig, ax = plt.subplots(figsize=(8, 3.7), constrained_layout=True)
    dials = ("energy", "travel", "level", "reach", "updown")
    for index, (method, label) in enumerate(zip(SEAM_METHODS, ("Overwrite", "Rotation crossfade", "Bridge"))):
        x = np.arange(5) + (index - 1) * .18
        selected = [next(r for r in rows if r["method"] == method and r["metric"] == "hit_rate_" + dial)
                    for dial in dials]
        y = np.array([float(r["estimate"]) for r in selected])
        low = np.array([float(r["ci_low"]) for r in selected])
        high = np.array([float(r["ci_high"]) for r in selected])
        ax.errorbar(x, y, yerr=[y - low, high - y], fmt="o", capsize=3,
                    color=COLORS[index], label=label)
    ax.set(xticks=range(5), xticklabels=("Energy", "Travel", "Level", "Reach", "Upper/lower"),
           ylim=(0, 1), ylabel="Requested attribute hit rate", title="Multi-stage target adherence")
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.grid(axis="y", alpha=.2)
    ax.legend(frameon=False, loc="upper right")
    save(fig, out, "prompt_seam_attribute_hits")


def temporal_figure(rows, out):
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.7), constrained_layout=True)
    for ax, metric, label in zip(axes, ("equivariance_error", "accel_cm_per_frame2"),
                                ("Normalized rotation residual (log scale)", "Acceleration (cm/frame²)")):
        for condition, color, text, dx in (("coupled", "#0072B2", "Coupled shift", -.35),
                                          ("position_aligned", "#D55E00", "Position-aligned control", .35)):
            selected = sorted([r for r in rows if r["family"] == "beat_own_0.2"
                               and r["condition"] == condition and r["metric"] == metric
                               and r["support"] == "nonwrapped_interior"
                               and r["feature_scope"] == "articulation_rotations"
                               and r["bootstrap_unit"] == "sequence_id"],key=lambda r:int(r["shift"]))
            if len(selected) != 2 or any(int(r["n_units"]) != 16 for r in selected):
                raise ValueError("Incomplete primary sequence-cluster results")
            for i, row in enumerate(selected):
                x = int(row["shift"]) + dx
                ax.plot(x, float(row["estimate"]), "o", color=color, label=text if i == 0 else None)
                ax.vlines(x,float(row["ci_low"]),float(row["ci_high"]),color=color,lw=2)
        ax.set(xlabel="Temporal shift (frames)",ylabel=label,xticks=(15,30),xlim=(11,34))
        ax.grid(alpha=.2)
    axes[0].set_yscale("log")
    axes[1].legend(frameon=False,fontsize=8)
    fig.suptitle("Fixed-checkpoint temporal sensitivity: nonwrapped support\n16 sequences; pointwise 95% sequence-cluster CIs",fontsize=11)
    fig.supxlabel("Beat association unavailable: only two eligible sequences on one track",fontsize=9)
    save(fig, out, "temporal_shift")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--width", type=Path)
    parser.add_argument("--seams", type=Path)
    parser.add_argument("--temporal", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not (args.width or args.seams or args.temporal):
        parser.error("Provide at least one validated aggregate table")
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                         "pdf.fonttype": 42, "ps.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False})
    args.out.mkdir(parents=True, exist_ok=False)
    if args.width:
        rows = read(args.width)
        if any(int(r["n_sequences"]) != 13 for r in rows):
            raise ValueError("Width figure requires all 13 source-sequence clusters")
        width_figure(rows, (("l2p", "L2P"), ("l2q", "L2Q"), ("npss", "NPSS"),
                           ("articulation_power_wasserstein_hz", "Articulation spectrum distance (Hz)")),
                     "Noise initialization sensitivity", args.out, "noise_width_fidelity")
        width_figure(rows, (("position_error_cm", "MPJPE (cm)"), ("whole_accel_cm_per_frame2", "Whole-clip acceleration (cm/frame²)"),
                           ("seam_accel_cm_per_frame2", "Seam acceleration (cm/frame²)"),
                           ("diversity_cm", "Seed diversity (cm)")),
                     "Noise initialization: fidelity and motion quality",
                     args.out, "noise_width_quality")
    if args.seams:
        rows = read(args.seams)
        if any(int(r["n_prompts"]) != 32 for r in rows):
            raise ValueError("Seam figure requires all 32 frozen prompt clusters")
        seam_figure(rows, args.out)
        seam_dial_figure(rows, args.out)
    if args.temporal:
        with plt.rc_context({"axes.spines.top": True, "axes.spines.right": True}):
            temporal_figure(read(args.temporal), args.out)


if __name__ == "__main__":
    main()
