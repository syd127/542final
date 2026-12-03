"""Export external baseline figures from audited aggregate CSV files."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

DIALS = {"energy": "Energy", "travel": "Travel", "level": "Level", "reach": "Reach", "updown": "Upper/lower"}
EXTERNAL = {"mdm": "MDM", "t2m_gpt": "T2M-GPT", "motiongpt": "MotionGPT"}
CONTROLS = {"phi_no_text": "No text", "phi_text": "Phi text", "retrieval_text_only": "Caption retrieval", "oracle": "Oracle"}
COLORS = {"rhythmflow": "#315a83", "edge": "#007d73", "bailando": "#c15627",
          "mdm": "#66528f", "t2m_gpt": "#007d73", "motiongpt": "#c15627",
          "phi_no_text": "#666666", "phi_text": "#315a83", "retrieval_text_only": "#657647", "oracle": "#222222"}


def read(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def save(fig, path):
    fig.savefig(path.with_suffix(".pdf"))
    fig.savefig(path.with_suffix(".png"), dpi=300)
    plt.close(fig)


def bounds(row, scale=1):
    return np.array([float(row[key]) for key in ("estimate", "ci_low", "ci_high")]) * scale


def mark(ax, x, row, color, marker="o", scale=100):
    v, lo, hi = bounds(row, scale)
    if np.isfinite(lo + hi):
        ax.hlines(x, lo, hi, color=color, linewidth=1.4)
    ax.plot(v, x, marker=marker, color=color, markersize=4.7)


def prompt(data, output):
    rows = {(r["model"], r["form"], r["metric"], r["reference"]): r for r in data if r["dataset"] == "all"}
    arms = [(model, "control", name) for model, name in CONTROLS.items()]
    arms.extend((model, form, f"{name} ({form})") for model, name in EXTERNAL.items()
                for form in ("verbatim", "rephrased"))
    fig, axes = plt.subplots(1, 5, figsize=(11, 3.4), sharey=True, layout="constrained")
    for field, ax in zip(DIALS, axes):
        for y, (model, form, _) in enumerate(arms):
            mark(ax, y, rows[model, form, f"hit_{field}", ""], COLORS[model], "^" if form == "rephrased" else "o")
        ax.axhline(3.5, color=".82", linewidth=.7)
        ax.set_title(DIALS[field], fontweight="semibold")
        ax.set_xlim(0, 100)
        ax.set_xticks((0, 50, 100))
        ax.grid(axis="x", alpha=.25)
    axes[0].set_yticks(range(len(arms)), [name for _, _, name in arms])
    axes[0].invert_yaxis()
    fig.supxlabel("Requested attribute hit rate (%) · pointwise 95% sequence-bootstrap CI")
    save(fig, output / "external_prompt_hit_rates")

    fig, axes = plt.subplots(1, 5, figsize=(10.5, 3), sharey=True, layout="constrained")
    external = [(m, f, f"{n} ({f})") for m, n in EXTERNAL.items() for f in ("verbatim", "rephrased")]
    for field, ax in zip(DIALS, axes):
        for y, (model, form, _) in enumerate(external):
            mark(ax, y, rows[model, form, f"hit_{field}", "phi_text"], COLORS[model],
                 "^" if form == "rephrased" else "o")
        ax.set_title(DIALS[field], fontweight="semibold")
        ax.set_xlim(-75, 45)
        ax.set_xticks((-60, -30, 0, 30))
        ax.axvline(0, color=".45", linestyle="--", linewidth=.9)
        ax.grid(axis="x", alpha=.25)
    axes[0].set_yticks(range(len(external)), [name for _, _, name in external])
    axes[0].invert_yaxis()
    fig.supxlabel("External minus Phi hit rate (percentage points) · pointwise 95% sequence-bootstrap CI")
    save(fig, output / "external_prompt_paired")


def music(data, output):
    rows = {(r["model"], r["condition"], r["metric"]): r for r in data
            if r["subset"] == "matched" and r["bootstrap_unit"] == "track"
            and r["comparison"] in ("absolute", "within_model")}
    models = {"rhythmflow": ("RhythmFlow", "beat_own_0.2"), "edge": ("EDGE", "edge_own"),
              "bailando": ("Bailando", "bailando_own")}
    fig, axs = plt.subplots(1, 3, figsize=(11.3, 3.0), layout="constrained")
    y, labels = [], []
    for model, (name, arm) in models.items():
        if (model, arm, "accel_ratio") not in rows:
            continue
        labels.append(name)
        y.append(len(y))
        mark(axs[0], y[-1], rows[model, "own_minus_swapped", "bounce_own_minus_wrong"], COLORS[model], scale=1)
        mark(axs[1], y[-1], rows[model, arm, "accel_ratio"], COLORS[model], scale=1)
        mark(axs[2], y[-1], rows[model, arm, "accel_cm_per_frame2"], COLORS[model], scale=1)
    for index, (ax, label, reference) in enumerate(zip(
        axs,
        ("Bounce-lock crossover", "Own-arm acceleration / real motion", "Own-arm acceleration (cm/frame²)"),
        (0, 1, 0),
    )):
        ax.set_yticks(y if index == 0 else [], labels if index == 0 else [])
        ax.invert_yaxis()
        ax.set_xlabel(label)
        ax.axvline(reference, color=".45", linestyle="--", linewidth=.9)
        ax.grid(axis="x", alpha=.25)
    fig.suptitle("AIST++ BPM- and beat-count-matched tracks", fontweight="semibold")
    save(fig, output / "external_music_sync_roughness")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt", type=Path, required=True)
    parser.add_argument("--music", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"pdf.fonttype": 42, "font.family": "DejaVu Sans", "font.size": 9,
                         "axes.spines.top": False, "axes.spines.right": False})
    prompt(read(args.prompt), args.out)
    music(read(args.music), args.out)


if __name__ == "__main__":
    main()
