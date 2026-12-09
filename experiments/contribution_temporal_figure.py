"""Plot valid nonwrapped residuals; do not visualize underpowered correlations."""
import argparse
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with args.table.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    args.out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":9,
                         "pdf.fonttype":42, "ps.fonttype":42})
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
    for extension in ("pdf","png"):
        target=args.out / ("contribution_temporal_boundary."+extension)
        if target.exists(): raise FileExistsError(target)
        fig.savefig(target,dpi=300,bbox_inches="tight",facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
