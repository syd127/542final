"""Prepare provenance-linked plot data and render the RhythmFlow evaluation suite."""
import argparse
import csv
from hashlib import file_digest
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

DATASETS = ("aistpp", "finedance", "motorica", "lafan1", "100style")
NAMES = dict(zip(DATASETS, ("AIST++", "FineDance", "Motorica", "LaFAN1", "100STYLE")))
DIALS = ("energy", "travel", "level", "reach", "updown")
DIAL_NAMES = ("Energy", "Travel", "Level", "Reach", "Upper/lower")
ACTIONS = ("correct", "wrong", "none")
ACTION_NAMES = ("Correct actions", "Wrong actions", "No actions")
BLUE, ORANGE, GRAY, GREEN, PURPLE, GOLD = ("#176587", "#B65035", "#52616B", "#217762", "#755695", "#967320")
PALETTE = (BLUE, ORANGE, GRAY, GREEN, PURPLE, GOLD)
MARKERS = ("o", "s", "D", "^", "v", "P")
MIXES = ("0.1", "0.2", "0.3")
TRANSFER = (("aistpp", "finedance"), ("finedance", "aistpp"), ("100style", "lafan1"),
            ("aistpp", "motorica"), ("finedance", "motorica"), ("motorica", "aistpp"),
            ("motorica", "finedance"), ("motorica", "motorica"))
PROMPT = ("phi_no_text", "phi_text", "retrieval_text_only", "oracle")
GUIDANCE = ("phi_text", "text_guidance_3", "action_guidance_2.5", "both_guidance")
BITS = ("no_text", "music_only", "previous_only", "text_only", "text_previous", "all")
DIST = (*(f"wasserstein_{dial}_train_iqr" for dial in DIALS), "wasserstein_acceleration_gt_median")
FILES = (
    "01_motion_mpjpe", "02_wrong_action_effects", "03_transfer_dials", "04_lafan1_benchmark",
    "05_keyframe_landing_seams", "06_prompt_hit_rates", "07_prior_bits", "08_guidance",
    "09_code_usage", "10_diversity_skate", "11_articulation_spectra", "12_sampling_equivariance",
    "13_music_tradeoff", "14_handcrafted_distributions",
)


def digest(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def read_csv(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def one(rows, **criteria):
    matches = [r for r in rows if all(r[k] == v for k, v in criteria.items())]
    if len(matches) != 1:
        raise ValueError(f"Expected one row for {criteria}, found {len(matches)}")
    return matches[0]


def prepare(args):
    """Extract the plotted quantities from the preserved evaluation artifacts."""
    archive = json.loads((args.cpu / "tables/manifest.json").read_text())
    audited = json.loads((args.targeted / "audit.json").read_text())
    origins = {
        "summary": (args.archive / "summary.csv", "67022732/summary.csv"),
        "motion_rows": (args.archive / "motion/motion.csv", "67022732/motion/motion.csv"),
        "report": (args.cpu / "archived_report_tables/historical_audit.json",
                   "CPU correction/archived_report_tables/historical_audit.json"),
        "seam": (args.cpu / "keyframe_seam/keyframe_roughness_summary.csv",
                 "CPU correction/keyframe_seam/keyframe_roughness_summary.csv"),
        "distribution": (args.cpu / "tables/handcrafted_distribution.csv",
                         "CPU correction/tables/handcrafted_distribution.csv"),
    }
    for name in ("motion", "transfer", "retrieval", "music"):
        origins[name] = (args.targeted / f"{name}.csv", f"2811/analysis-verified/{name}.csv")
    hashes = {key: digest(path) for key, (path, _) in origins.items()}
    if (hashes["summary"] != archive["source_sha256"]["summary.csv"]
            or hashes["motion_rows"] != archive["source_sha256"]["motion/motion.csv"]
            or any(hashes[name] != audited["table_sha256"][f"{name}.csv"]
                   for name in ("motion", "transfer", "retrieval", "music"))):
        raise ValueError("An input hash does not match the verified evaluation manifest")
    report = json.loads(origins["report"][0].read_text())
    if report["summary_sha256"] != hashes["summary"]:
        raise ValueError("The historical statistics refer to a different archive")
    data = {key: read_csv(path) for key, (path, _) in origins.items() if key != "report"}
    rows = []

    def add(fig, panel, category, series, source, row, selector, scale=1, run=""):
        scores = {}
        for field in ("estimate", "ci_low", "ci_high"):
            value = float(row.get(field) or "nan")
            scores[field] = format(value * scale, ".17g") if np.isfinite(value) else ""
        if not scores["estimate"] or bool(scores["ci_low"]) != bool(scores["ci_high"]):
            raise ValueError(f"Unexpected missing estimate or interval: {fig}, {selector}")
        rows.append(dict(figure=FILES[fig - 1], panel=panel, category=category, series=series, **scores,
                         n_units=row.get("n_units", row.get("n_sequences", "")), n_valid=row.get("n_valid", ""),
                         n_rows=row.get("n_rows", ""), bootstrap_unit=row.get("bootstrap_unit", row.get("unit", "")),
                         pairing_key=row.get("pairing_key", ""), source_run=run or row.get("source_run", "67022732"),
                         reference_run=row.get("reference_run", ""), source=origins[source][1],
                         source_sha256=hashes[source], selector=selector))

    def take(fig, panel, category, series, source, scale=1, **criteria):
        row = one(data[source], **criteria)
        add(fig, panel, category, series, source, row, json.dumps(criteria, sort_keys=True), scale)

    def historical(fig, panel, ds, arm, task, metric, unit="sequence"):
        take(fig, panel, ds, arm, "summary", table=task, subset=ds, condition=arm,
             metric=metric, unit=unit, reference="")

    def pooled(fig, panel, category, series, task, arm, metric, ref=None, seed=None, music=False, scale=1):
        key = f"{task}/{arm}/{metric}/ref={ref}/seed={seed}/music={music}"
        row = report["report_only_statistics"][key] | {"bootstrap_unit": "sequence_id"}
        add(fig, panel, category, series, "report", row, key, scale)

    for ds in DATASETS:
        for arm in ACTIONS:
            for fig, panel, metric, scale in ((1, "joint", "joint_cm", 1),
                                               (9, "recovery", "code_recovery", 100),
                                               (10, "skate", "reference_contact_skate_cm_s", 1),
                                               (11, "spectral", "articulation_power_wasserstein_hz", 1)):
                take(fig, panel, ds, arm, "motion", scale=scale, dataset=ds, condition=arm,
                     metric=metric, reference="", donor_seed="all")
            for metric in DIST:
                take(14, metric, ds, arm, "distribution", dataset=ds, condition=arm, metric=metric)
        for donor in ("all", "101", "202", "303"):
            take(2, "paired", ds, donor, "motion", dataset=ds, condition="wrong",
                 metric="joint_cm", reference="correct", donor_seed=donor)
        for arm in ("correct", "none"):
            take(10, "diversity", ds, arm, "motion", dataset=ds, condition=f"{arm}_diversity",
                 metric="diversity_cm", reference="", donor_seed="all")
        for arm, ref in (("wrong", "correct"), ("correct", "none")):
            take(11, "effects", ds, arm, "motion", dataset=ds, condition=arm, reference=ref,
                 metric="articulation_power_wasserstein_hz", donor_seed="all" if arm == "wrong" else "")
        correct = [r for r in data["motion_rows"] if r["dataset"] == ds and r["condition"] == "correct"]
        codes = {int(code) for r in correct for code in r["reference_codes"].split()}
        if not codes or min(codes) < 0 or max(codes) >= 64:
            raise ValueError(f"Invalid reference codes for {ds}")
        n_windows = len({(r["sequence_id"], r["start"]) for r in correct})
        add(9, "coverage", ds, "reference", "motion_rows", {"estimate": len(codes), "n_rows": n_windows},
            f"Unique reference codes over distinct correct windows in {ds}; alphabet size 64")
        for arm in ("bridge", "slerp", "condition", "pin", "guide", "dno"):
            group = "main" if arm in ("bridge", "slerp") else "diagnostic"
            for metric in ("key_cm", "seam_accel_estimate_cm_per_frame2"):
                take(5, f"{group}_{metric}", ds, arm, "seam", dataset=ds, condition=arm, table=group, metric=metric)
        for nfe in (2, 5, 10):
            historical(12, "steps", ds, f"steps_{nfe}", "sampling_diagnostics", "joint_cm")
        for shift in (15, 30):
            historical(12, "shift", ds, f"shift_{shift}", "sampling_diagnostics", "equivariance_error")
    for src, dst in TRANSFER:
        for dial in DIALS:
            for arm in ("correct", "wrong", "none", "same_body", "naive_retarget"):
                take(3, dial, f"{src}/{dst}", arm, "transfer", dataset=src, transfer_target=dst,
                     metric=f"spearman_{dial}", condition=arm, reference="")
    for gap in (5, 15, 30, 45):
        for metric in ("l2p", "l2q", "npss"):
            for arm in ("zero_velocity", "slerp", "bridge"):
                historical(4, metric, f"lafan1/{gap}.0", arm, "lafan", metric,
                           "sequence" if metric == "npss" else "window_weighted")
    for dial in DIALS:
        metric = f"hit_{dial}"
        for arm in PROMPT:
            take(6, "hit", dial, arm, "retrieval", scale=100, dataset="all",
                 condition=arm, reference="", metric=metric)
        take(6, "paired", dial, "retrieval_text_only", "retrieval", scale=100, dataset="all",
             condition="retrieval_text_only", reference="phi_text", metric=metric)
        for arm in GUIDANCE:
            pooled(8, "hit", dial, arm, "prompt", arm, metric, seed=0, scale=100)
        pooled(8, "paired", dial, "both_guidance", "prompt", "both_guidance", metric,
               ref="phi_text", seed=0, scale=100)
    for arm in BITS:
        for music in (False, True):
            pooled(7, "bits", arm, "audio" if music else "all", "prior_bits", arm, "bits_per_action", music=music)
    for ds in DATASETS[:3]:
        unit = "track" if ds == "aistpp" else "sequence_id"
        for mix in MIXES:
            for panel, ref, metric in (("accel", "ordinary", "accel_cm_per_frame2"),
                                       ("ordinary", "ordinary", "bounce_own_minus_wrong"),
                                       ("swapped", f"beat_wrong_{mix}", "bounce_own_minus_wrong")):
                take(13, panel, ds, mix, "music", dataset=ds, subset="matched",
                     condition=f"beat_own_{mix}", reference=ref, metric=metric, bootstrap_unit=unit)
    with args.data.open("x", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def layout(nrows, ncols, width, height, title, context):
    fig, axes = plt.subplots(nrows, ncols, figsize=(width, height), squeeze=False, layout="constrained")
    fig.suptitle(f"{title}\n{context}", fontsize=13, fontweight="bold", linespacing=1.45)
    return fig, axes.flat


def legend(ax, labels, colors=PALETTE, loc="best", columns=1):
    handles = [Line2D([], [], marker=MARKERS[i], linestyle="none", color=color, label=label)
               for i, (label, color) in enumerate(zip(labels, colors))]
    ax.legend(handles=handles, frameon=False, loc=loc, ncols=columns)


class Plots:
    def __init__(self, rows):
        self.values = {}
        for row in rows:
            key = tuple(row[k] for k in ("figure", "panel", "category", "series"))
            if key in self.values:
                raise ValueError(f"Duplicate plot key: {key}")
            self.values[key] = tuple(float(row[k] or "nan") for k in ("estimate", "ci_low", "ci_high"))
        if {key[0] for key in self.values} != set(FILES):
            raise ValueError("Figure data does not cover all requested figures")

    def value(self, fig, panel, cat, series):
        return self.values[FILES[fig - 1], panel, cat, series]

    @staticmethod
    def dot(ax, y, result, color, marker):
        point, lo, hi = result
        if np.isfinite(lo) and np.isfinite(hi):
            ax.hlines(y, lo, hi, color=color, linewidth=1.25, zorder=2)
        ax.scatter(point, y, color=color, marker=marker, s=27, zorder=3)

    def forest(self, ax, fig, panel, categories, labels, series, colors=PALETTE, zero=False):
        offsets = np.linspace(-.25, .25, len(series)) if len(series) > 1 else [0]
        for i, (key, color, offset) in enumerate(zip(series, colors, offsets)):
            for pos, category in enumerate(categories):
                self.dot(ax, pos + offset, self.value(fig, panel, category, key), color, MARKERS[i])
        ax.set_yticks(range(len(labels)), labels)
        ax.set_ylim(len(labels) - .5, -.5)
        if zero:
            ax.axvline(0, color="#77848B", linestyle="--", linewidth=.9, zorder=1)
        ax.grid(axis="x")

    def ds_forest(self, ax, fig, panel, series, **kwargs):
        self.forest(ax, fig, panel, DATASETS, [NAMES[d] for d in DATASETS], series, **kwargs)

    def line(self, ax, x, results, label, color, marker):
        y, lo, hi = np.array(results).T
        ax.plot(x, y, color=color, marker=marker, linewidth=1.5, label=label, markersize=4)
        ax.fill_between(x, lo, hi, color=color, alpha=.13, linewidth=0)
        ax.grid(axis="y")

    def motion(self):
        fig, (ax,) = layout(1, 1, 7.8, 3.8, "Motion reconstruction", "Corrected test evaluation · run 2811")
        self.ds_forest(ax, 1, "joint", ACTIONS)
        ax.set_xlabel("Mean per-joint position error (cm)")
        legend(ax, ACTION_NAMES, loc="upper right")
        return fig

    def donors(self):
        fig, axes = layout(1, 2, 10.4, 4.0, "Wrong-action reconstruction effects", "Corrected test evaluation · run 2811")
        a, b = axes
        self.ds_forest(a, 2, "paired", ("all",), colors=(BLUE,), zero=True)
        self.ds_forest(b, 2, "paired", ("101", "202", "303"), colors=(GREEN, ORANGE, PURPLE), zero=True)
        a.set_title("Pooled across donor assignments")
        b.set_title("Donor-seed sensitivity")
        for ax in (a, b):
            ax.set_xlabel("Wrong minus correct MPJPE (cm)")
            ax.set_xlim(-2, max(a.get_xlim()[1], b.get_xlim()[1]))
        legend(b, ("Seed 101", "Seed 202", "Seed 303"), (GREEN, ORANGE, PURPLE), loc="upper right")
        return fig

    def transfer(self):
        fig, axes = layout(2, 3, 17.6, 9.2, "Kinematic dial transfer", "Corrected test evaluation · run 2811")
        axes = list(axes)
        series = (*ACTIONS, "same_body", "naive_retarget")
        routes = tuple(f"{s}/{t}" for s, t in TRANSFER)
        labels = [f"{NAMES[s]} → {NAMES[t]}" for s, t in TRANSFER]
        for ax, dial, title in zip(axes, DIALS, DIAL_NAMES):
            values = np.array([[self.value(3, dial, r, a) for a in series] for r in routes])
            image = ax.pcolormesh(np.arange(6) - .5, np.arange(9) - .5, values[:, :, 0],
                                  cmap="RdBu", vmin=-1, vmax=1, linewidth=.3, edgecolors="white")
            ax.invert_yaxis()
            for i, row in enumerate(values):
                for j, (v, lo, hi) in enumerate(row):
                    ax.text(j, i, f"{v:.2f}\n[{lo:.2f}, {hi:.2f}]", ha="center", va="center",
                            fontsize=6.1, linespacing=1.1, color="white" if abs(v) > .67 else "#19242B")
            ax.set_xticks(range(5), ("Correct", "Wrong", "None", "Same body", "CPU retarget"), rotation=23, ha="right")
            ax.set_yticks(range(8), labels, fontsize=7)
            ax.set_title(title)
            ax.tick_params(length=0)
        axes[5].set_axis_off()
        cbar = fig.colorbar(image, ax=axes[5], location="left", fraction=.13, shrink=.78,
                            label="Spearman correlation")
        cbar.solids.set_rasterized(False)
        axes[5].text(.08, .77, "Cell labels\nEstimate\n[95% confidence interval]\n\nWrong actions average\nthree donor assignments.",
                     transform=axes[5].transAxes, va="top")
        return fig

    def lafan(self):
        fig, axes = layout(1, 3, 11, 3.6, "LaFAN1 Subject 5 in-betweening", "Historical benchmark · run 67022732")
        gaps = (5, 15, 30, 45)
        for ax, metric, label in zip(axes, ("l2p", "l2q", "npss"), ("L2P", "L2Q", "NPSS")):
            for i, (arm, name, color) in enumerate(zip(("zero_velocity", "slerp", "bridge"),
                                                        ("Zero velocity", "SLERP", "Bridge"), (GRAY, ORANGE, BLUE))):
                self.line(ax, gaps, [self.value(4, metric, f"lafan1/{gap}.0", arm) for gap in gaps],
                          name, color, MARKERS[i])
            ax.set(xlabel="Gap (frames)", ylabel=label, xticks=gaps)
            ax.set_ylim(bottom=0)
        fig.axes[0].legend(frameon=False, loc="upper left")
        return fig

    def keyframes(self):
        fig, axes = layout(2, 2, 10.3, 7.0, "Keyframe landing and seam acceleration",
                           "CPU reanalysis of historical run 67022732")
        for ax, (kind, metric) in zip(axes, ((k, m) for k in ("main", "diagnostic")
                                           for m in ("key_cm", "seam_accel_estimate_cm_per_frame2"))):
            arms = ("bridge", "slerp") if kind == "main" else ("condition", "pin", "guide", "dno")
            colors = (BLUE, ORANGE) if kind == "main" else (GRAY, ORANGE, GREEN, PURPLE)
            self.ds_forest(ax, 5, f"{kind}_{metric}", arms, colors=colors)
            ax.set_title("Bridge and interpolation" if kind == "main" else "Gaussian sampler diagnostics")
            ax.set_xlabel("Landing error (cm)" if metric == "key_cm" else "Estimated seam acceleration (cm/frame²)")
            if kind == "main" and metric == "key_cm":
                ax.set_xlim(-.1, 1)
                ax.set_xticks([0, .5, 1])
            else:
                ax.set_xlim(left=-3 if metric == "key_cm" else 0)
            if metric == "key_cm":
                legend(ax, ("Bridge", "SLERP") if kind == "main" else ("Condition", "Pin", "Guide", "DNO"),
                       colors, loc="upper right")
        return fig

    def prompts(self, guide=False):
        fig_no = 8 if guide else 6
        fig, (a, b) = layout(1, 2, 10.2, 3.8, "Classifier-free guidance" if guide else "Prompt conditioning",
                             "Historical seed-0 diagnostic · run 67022732" if guide
                             else "Matched caption windows · runs 67022732 and 2811")
        series = GUIDANCE if guide else PROMPT
        labels = ("Phi text", "Text guidance", "Action guidance", "Both guidance") if guide else (
            "No text", "Phi text", "Caption retrieval", "Oracle actions")
        colors = (BLUE, GREEN, ORANGE, PURPLE) if guide else (GRAY, BLUE, GREEN, PURPLE)
        self.forest(a, fig_no, "hit", DIALS, DIAL_NAMES, series, colors=colors)
        a.set(xlabel="Requested-dial hit rate (%)", xlim=(0, 100))
        legend(a, labels, colors, loc="lower right")
        self.forest(b, fig_no, "paired", DIALS, DIAL_NAMES, (series[-1] if guide else series[2],),
                    colors=(PURPLE if guide else GREEN,), zero=True)
        b.set_xlabel("Both guidance minus Phi text (percentage points)" if guide else
                     "Caption retrieval minus Phi text (percentage points)")
        return fig

    def bits(self):
        fig, (ax,) = layout(1, 1, 7.7, 4, "Teacher-forced action prediction", "Historical context ablation · run 67022732")
        labels = ("No context", "Music", "Previous actions", "Text", "Text + previous", "All context")
        self.forest(ax, 7, "bits", BITS, labels, ("all", "audio"), colors=(BLUE, GREEN))
        ax.set_xlabel("Cross-entropy (bits per action)")
        legend(ax, ("All windows", "Audio available"), (BLUE, GREEN), loc="lower right")
        return fig

    def code_usage(self):
        fig, (a, b) = layout(1, 2, 10.4, 3.8, "Latent action recovery and codebook coverage",
                             "Corrected reconstruction and historical reference codes")
        self.ds_forest(a, 9, "recovery", ACTIONS)
        a.set(xlabel="Re-encoded source ID match (%)", xlim=(0, 100), title="Recovery · run 2811")
        legend(fig, ACTION_NAMES, loc="outside lower center", columns=3)
        self.ds_forest(b, 9, "coverage", ("reference",), colors=(PURPLE,))
        b.axvline(64, color=GRAY, ls="--", lw=1)
        b.set(xlabel="Distinct reference codes (of 64)", xlim=(0, 68), title="Coverage · run 67022732")
        return fig

    def diversity(self):
        fig, (a, b) = layout(1, 2, 10.4, 3.8, "Noise-seed diversity and reference-contact skating",
                             "Corrected test evaluation · run 2811")
        self.ds_forest(a, 10, "diversity", ("correct", "none"), colors=(BLUE, GRAY))
        self.ds_forest(b, 10, "skate", ACTIONS)
        a.set_xlabel("Joint-space seed diversity (cm)")
        b.set_xlabel("Horizontal foot speed in reference contacts (cm/s)")
        for ax in (a, b):
            ax.set_xlim(left=0)
        legend(b, ACTION_NAMES, loc="upper right")
        return fig

    def spectra(self):
        fig, (a, b) = layout(1, 2, 10.4, 3.8, "Articulation spectra", "Corrected test evaluation · run 2811")
        self.ds_forest(a, 11, "spectral", ACTIONS)
        self.ds_forest(b, 11, "effects", ("wrong", "correct"), colors=(ORANGE, BLUE), zero=True)
        a.set_xlabel("Power-distribution Wasserstein distance (Hz)")
        b.set_xlabel("Paired change in spectral distance (Hz)")
        a.set_xlim(left=0)
        action_key = [Line2D([], [], marker=MARKERS[i], ls="none", color=color, label=label)
                      for i, (label, color) in enumerate(zip(ACTION_NAMES, PALETTE))]
        contrast_key = [Line2D([], [], marker=MARKERS[i], ls="none", color=color, label=label)
                        for i, (label, color) in enumerate(zip(("Wrong minus correct", "Correct minus none"),
                                                               (ORANGE, BLUE)))]
        fig.legend(handles=action_key + contrast_key, frameon=False, loc="outside lower center", ncols=5)
        return fig

    def sampling(self):
        fig, (a, b) = layout(1, 2, 10.4, 4.1, "Sampling effort and time-shift equivariance",
                             "Historical first-batch diagnostics · run 67022732")
        for i, ds in enumerate(DATASETS):
            self.line(a, (2, 5, 10), [self.value(12, "steps", ds, f"steps_{n}") for n in (2, 5, 10)],
                      NAMES[ds], PALETTE[i], MARKERS[i])
        a.set(xlabel="Euler network evaluations", ylabel="MPJPE (cm)", xticks=(2, 5, 10))
        fig.legend(*a.get_legend_handles_labels(), frameon=False, loc="outside lower center", ncols=5)
        self.ds_forest(b, 12, "shift", ("shift_15", "shift_30"), colors=(BLUE, PURPLE))
        b.set_xlabel("Relative equivariance error")
        legend(b, ("Shift 15 frames", "Shift 30 frames"), (BLUE, PURPLE), loc="upper right")
        return fig

    def music(self):
        fig, axes = layout(2, 3, 11.7, 6.2, "Music synchronization and motion roughness",
                           "BPM- and beat-count-matched subset · run 2811")
        axes = list(axes)
        for i, ds in enumerate(DATASETS[:3]):
            a, b = axes[i], axes[i+3]
            color = PALETTE[i]
            x = [self.value(13, "accel", ds, m) for m in MIXES]
            y = [self.value(13, "ordinary", ds, m) for m in MIXES]
            a.plot([r[0] for r in x], [r[0] for r in y], color=color, linewidth=1.2)
            a.axhline(0, color=GRAY, linestyle="--", linewidth=.8)
            for mix, (xx, xlo, xhi), (yy, ylo, yhi) in zip(MIXES, x, y):
                a.errorbar(xx, yy, xerr=[[xx-xlo], [xhi-xx]], yerr=[[yy-ylo], [yhi-yy]],
                           fmt="o", color=color, markersize=4, capsize=2)
                a.annotate(mix, (xx, yy), xytext=(4, 4), textcoords="offset points", fontsize=8)
            a.set(title=NAMES[ds], xlabel="Acceleration vs ordinary (cm/frame²)", xlim=(0, .40), ylim=(-.18, 1.05))
            b.axhline(0, color=GRAY, linestyle="--", linewidth=.8)
            self.line(b, (.1, .2, .3), [self.value(13, "swapped", ds, m) for m in MIXES], NAMES[ds], color, "o")
            b.set(xlabel="Beat-noise mix", xticks=(.1, .2, .3), ylim=(-.24, 1.65))
        axes[0].set_ylabel("Bounce specificity vs ordinary")
        axes[3].set_ylabel("Bounce specificity vs swapped")
        return fig

    def distributions(self):
        fig, axes = layout(2, 3, 11.1, 7.1, "Handcrafted motion distribution distances",
                           "CPU reanalysis of historical run 67022732")
        labels = (*DIAL_NAMES, "Absolute acceleration")
        for ax, metric, label in zip(axes, DIST, labels):
            self.ds_forest(ax, 14, metric, ACTIONS)
            ax.set(title=label, xlabel="Wasserstein distance (train IQR units)" if metric != DIST[-1]
                   else "Wasserstein distance (reference median units)")
            ax.set_xlim(left=0)
        legend(fig, ACTION_NAMES, loc="outside lower center", columns=3)
        return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(__file__).resolve().with_name("plot_data.csv"))
    sub = parser.add_subparsers(dest="command", required=True)
    inputs = sub.add_parser("prepare", help="Extract plot data from verified artifacts")
    for name in ("archive", "cpu", "targeted"):
        inputs.add_argument(f"--{name}", type=Path, required=True)
    render = sub.add_parser("render", help="Draw all figures using the extracted plot CSV")
    render.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args)
        return
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.edgecolor": "#687780",
                         "grid.color": "#DFE5E8", "grid.linewidth": .65, "pdf.fonttype": 42,
                         "axes.titleweight": "bold", "figure.facecolor": "white",
                         "savefig.facecolor": "white"})
    plots = Plots(read_csv(args.data))
    args.out.mkdir()
    renderers = (plots.motion, plots.donors, plots.transfer, plots.lafan, plots.keyframes,
                 plots.prompts, plots.bits, lambda: plots.prompts(guide=True), plots.code_usage,
                 plots.diversity, plots.spectra, plots.sampling, plots.music, plots.distributions)
    for name, draw in zip(FILES, renderers):
        fig = draw()
        fig.savefig(args.out / f"{name}.pdf", metadata={"CreationDate": None, "ModDate": None})
        fig.savefig(args.out / f"{name}.png", dpi=300)
        plt.close(fig)
        print(name)


if __name__ == "__main__":
    main()
