"""Bootstrap tables for the external models, paired with the RhythmFlow controls.

    python experiments/external/ext_summary.py {prompt|music|tokenizer} --help
"""
import argparse
from collections import Counter
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evaluation"))  # shared eval modules
from eval_common import write_rows
from eval_summary import DIALS, bootstrap, grouped_function, grouped_mean, paired_means, result, rho
from eval_targeted_audit import average, index, number
from ext_edge import read_plan
from ext_prompt import read

PROMPT_KEYS = ("dataset", "sequence_id", "start", "seed")
REFERENCES = ("phi_no_text", "phi_text", "retrieval_text_only", "oracle")
MUSIC_KEYS = ("dataset", "sequence_id", "start", "track", "donor_track", "n_windows", "seed")
MUSIC_METRICS = ("bounce_lock_own", "bounce_lock_wrong", "bounce_own_minus_wrong", "foot_own_minus_wrong",
                 "body_own_minus_wrong", "accel_ratio", "accel_cm_per_frame2")


def prompt(args):
    plan = index(read(args.plan), (*PROMPT_KEYS, "form"))
    rows = index(read(args.external), (*PROMPT_KEYS, "form"))
    if len(plan) != 834 or plan.keys() != rows.keys():
        raise ValueError("External rows must cover the exact 834-row prompt plan")
    for key, source in plan.items():
        actual = rows[key]
        if any(actual[field] != source[field] for field in ("sample_id", "prompt", "caption")):
            raise ValueError(f"External caption metadata disagrees with the frozen plan at {key}")
        if actual["condition"] != f"{args.model}_{actual['form']}":
            raise ValueError(f"Unexpected external condition at {key}")
        for dial in DIALS:
            hit = actual.get(f"hit_{dial}", "")
            if hit not in ("", "0", "1") or (hit and actual["status"] != "generated"):
                raise ValueError(f"Invalid {dial} hit or status at {key}")
    historical = read(args.historical)
    references = {k: [r for r in historical if r["condition"] == k] for k in REFERENCES if k != "retrieval_text_only"}
    references["retrieval_text_only"] = read(args.retrieval)
    out = []
    coverage = []
    for dataset in ("all", *sorted({r["dataset"] for r in rows.values()})):
        def filter_dataset(pool):
            return [r for r in pool if dataset in ("all", r["dataset"])]

        for form in ("verbatim", "rephrased"):
            local = [r for r in filter_dataset(rows.values()) if r["form"] == form]
            for status, count in sorted(Counter(r["status"] for r in local).items()):
                coverage.append(dict(dataset=dataset, model=args.model, form=form, status=status, n_rows=count))
            for dial in DIALS:
                metric = f"hit_{dial}"
                fields = dict(dataset=dataset, model=args.model, form=form, metric=metric, source_run=args.model)
                out.append(fields | dict(reference="", reference_run="") | average(local, metric, "sequence_id", PROMPT_KEYS))
                for ref in REFERENCES:
                    against = index(filter_dataset(references[ref]), PROMPT_KEYS)
                    run = "2811" if ref == "retrieval_text_only" else "67022732"
                    out.append(fields | dict(reference=ref, reference_run=run) | average(
                        local, metric, "sequence_id", PROMPT_KEYS, against))
                if form == "rephrased":
                    verbatim = index([r for r in filter_dataset(rows.values()) if r["form"] == "verbatim"], PROMPT_KEYS)
                    out.append(fields | dict(reference="verbatim", reference_run=args.model) |
                               average(local, metric, "sequence_id", PROMPT_KEYS, verbatim))
    args.out.mkdir(parents=True, exist_ok=False)
    write_rows(args.out / "prompt_comparisons.csv", out)
    write_rows(args.out / "prompt_coverage.csv", coverage)


def validate_music(rows, plan, arms, seeds):
    indexed = index(rows, (*MUSIC_KEYS, "condition"))
    expected = {tuple(map(str, (p["dataset"], p["sequence_id"], p["start"], p["track"], p["donor_track"],
                                p["n_windows"], seed, arm)))
                for p in plan for seed in seeds for arm in arms}
    if indexed.keys() != expected:
        raise ValueError(f"Unexpected music keys or row count for {arms}: {len(indexed)}")
    plans = {str(r["sequence_id"]): r for r in plan}
    for row in rows:
        p = plans[row["sequence_id"]]
        for field in ("track_seed", "donor_fallback", "donor_split", "donor_uses", "donor_same_label"):
            if row[field] != str(p[field]):
                raise ValueError(f"Music plan disagreement for {field}: {row['sequence_id']}")
        side = arms[row["condition"]]
        if side is not None and row["track_given"] != row[side]:
            raise ValueError(f"Incorrect conditioning audio: {row['sequence_id']}")
        for metric in ("accel_ratio", "accel_cm_per_frame2"):
            v = number(row, metric)
            if not np.isfinite(v) or v < 0:
                raise ValueError(f"Invalid roughness metric: {row['sequence_id']}")
        for signal in ("bounce", "foot", "body"):
            a, b, d = (number(row, f"{signal}_{suffix}") for suffix in ("lock_own", "lock_wrong", "own_minus_wrong"))
            np.testing.assert_allclose(a - b, d, atol=1e-12, equal_nan=True)


def music_effects(rows, conditions):
    own, swapped = ([r for r in rows if r["condition"] == arm] for arm in conditions)
    wrong = index(swapped, MUSIC_KEYS)
    # The archived statistics reader expects CSV strings. Preserve numeric zero as a finite value.
    return [r | {field: str(number(r, field) - number(wrong[tuple(r[k] for k in MUSIC_KEYS)], field))
                 for field in MUSIC_METRICS} for r in own]


def music(args):
    if (args.edge is None) != (args.edge_job_id is None) or (args.edge_job_id is not None and args.edge_job_id < 1):
        raise SystemExit("Pass both --edge and a positive --edge-job-id for a completed EDGE run")
    plan = read_plan(args.plan)
    spec = {
        "rhythmflow": (args.rhythmflow, {"beat_own_0.2": "track", "beat_wrong_0.2": "donor_track",
                                        "ordinary": None}, (0, 1, 2)),
        "bailando": (args.bailando, {"bailando_own": "track", "bailando_wrong": "donor_track"}, (0,)),
    }
    if args.edge:
        spec["edge"] = (args.edge, {"edge_own": "track", "edge_wrong": "donor_track"}, (0, 1, 2))
    validated = {}
    for model, (path, arms, seeds) in spec.items():
        rows = [r for r in read(path) if r["dataset"] == "aistpp" and r["condition"] in arms]
        validate_music(rows, plan, arms, seeds)
        if model == "bailando":
            # Repeat deterministic values solely for comparison with three paired RhythmFlow draws.
            rows = [row | {"seed": str(seed)} for row in rows for seed in (0, 1, 2)]
        validated[model] = rows

    output = []
    sources = {"rhythmflow": "2811", "bailando": "119228", "edge": str(args.edge_job_id)}
    for subset in ("matched", "all"):
        local = {m: [r for r in rows if subset == "all" or r["donor_fallback"] == "matched"]
                 for m, rows in validated.items()}
        contrasts = {m: music_effects(rows, tuple(spec[m][1])[:2]) for m, rows in local.items()}
        for model, rows in local.items():
            arms = tuple(spec[model][1])
            for unit in ("track", "sequence_id"):
                for metric in MUSIC_METRICS:
                    meta = dict(model=model, subset=subset, metric=metric, source_run=sources[model],
                                independent_seed_draws=len(spec[model][2]), stats_seed=2026, bootstrap_draws=1000)
                    for arm_index, arm in enumerate(arms):
                        selected = [r for r in rows if r["condition"] == arm
                                    and (model != "bailando" or r["seed"] == "0")]
                        output.append(meta | dict(condition=arm, comparison="absolute", reference="") |
                                      average(selected, metric, unit, MUSIC_KEYS))
                        if model != "rhythmflow":
                            actual = [r for r in rows if r["condition"] == arm]
                            target = tuple(spec["rhythmflow"][1])[arm_index]
                            reference = index([r for r in local["rhythmflow"] if r["condition"] == target], MUSIC_KEYS)
                            output.append(meta | dict(condition=arm, comparison="arm_minus_rhythmflow", reference=target) |
                                          average(actual, metric, unit, MUSIC_KEYS, reference))
                    actual = contrasts[model]
                    selected = [r for r in actual if model != "bailando" or r["seed"] == "0"]
                    output.append(meta | dict(condition="own_minus_swapped", comparison="within_model", reference=arms[1]) |
                                  average(selected, metric, unit, MUSIC_KEYS))
                    if model != "rhythmflow":
                        output.append(meta | dict(condition="own_minus_swapped", comparison="contrast_minus_rhythmflow",
                                                  reference="rhythmflow") |
                                      average(actual, metric, unit, MUSIC_KEYS, index(contrasts["rhythmflow"], MUSIC_KEYS)))
                    if model == "edge":
                        other = local["bailando"]
                        other_arms = ("bailando_own", "bailando_wrong")
                        other_contrast = index(contrasts["bailando"], MUSIC_KEYS)
                        for arm_index, arm in enumerate(arms):
                            actual_arm = [r for r in rows if r["condition"] == arm]
                            reference_arm = index([r for r in other if r["condition"] == other_arms[arm_index]], MUSIC_KEYS)
                            output.append(meta | dict(condition=arm, comparison="arm_minus_bailando",
                                                      reference=other_arms[arm_index]) |
                                          average(actual_arm, metric, unit, MUSIC_KEYS, reference_arm))
                        output.append(meta | dict(condition="own_minus_swapped", comparison="contrast_minus_bailando",
                                                  reference="bailando") |
                                      average(actual, metric, unit, MUSIC_KEYS, other_contrast))
    if args.out.exists():
        raise FileExistsError(args.out)
    write_rows(args.out, output)


def tokenizer(args):
    reference = [r for r in read(args.historical) if r["dataset"] == "aistpp" and r["condition"] == "correct"]
    all_external = {method: read(path) for method, path in (
        ("t2m_gpt", args.t2m_gpt), ("motiongpt", args.motiongpt), ("bailando_vq", args.bailando))}
    keys = lambda rows: {(r["sequence_id"], r["start"]) for r in rows}
    reference_keys = keys(reference)
    if len(reference_keys) != 40 or len(reference) != 120 or len({r["sequence_id"] for r in reference}) != 20:
        raise ValueError("Expected 40 windows and 120 archived rows from 20 AIST++ sequences")
    for name, rows in all_external.items():
        if len(rows) != len(reference_keys) or keys(rows) != reference_keys or {r["condition"] for r in rows} != {name}:
            raise ValueError(f"Invalid or duplicate window keys for {name}")
    combined = {"rhythmflow": reference} | all_external
    summary = []
    for name, rows in combined.items():
        rng = np.random.default_rng(2026)
        for field in ("joint_cm", "accel_ratio", *(f"source_{d}" for d in DIALS), *(f"generated_{d}" for d in DIALS)):
            if not all(np.isfinite(float(r[field])) for r in rows):
                raise ValueError(f"Nonfinite {field} for {name}")
        stats = {"source_run": "67022732" if name == "rhythmflow" else "external_tokenizers",
                 "n_windows": len(reference_keys), "n_rows": len(rows), "bootstrap_unit": "sequence_id",
                 "pairing_key": "sequence_id,start", "seed": 2026, "draws": 1000,
                 "metric_space": rows[0].get("metric_space", "aistpp_24_packed"),
                 "bitrate": rows[0].get("bitrate", 12)}
        for field in ("joint_cm", "accel_ratio"):
            values = list(grouped_mean(rows, field, "sequence").values())
            lo, hi = bootstrap(values, 1000, rng)
            summary.append(result("motion", "aistpp", name, field, "sequence", np.mean(values), lo, hi, len(values)) | stats)
        for dial in DIALS:
            est, lo, hi, n = grouped_function(rows, (f"source_{dial}", f"generated_{dial}"), "sequence", rho, 1000, rng)
            summary.append(result("motion", "aistpp", name, f"rho_{dial}", "sequence", est, lo, hi, n) | stats)

    first, second = all_external["motiongpt"], all_external["t2m_gpt"]
    diffs = paired_means(first, second, "joint_cm", "sequence")
    if len(diffs) != 20:
        raise ValueError("Missing HumanML3D tokenizer sequence pairs")
    lo, hi = bootstrap(diffs, 1000, np.random.default_rng(2026))
    summary.append(result("motion", "aistpp", "motiongpt", "joint_cm_difference", "sequence", np.mean(diffs),
                          lo, hi, len(diffs), "t2m_gpt") | {"source_run": "external_tokenizers", "n_windows": 40,
                          "n_rows": 80, "bootstrap_unit": "sequence_id", "pairing_key": "sequence_id,start",
                          "seed": 2026, "draws": 1000, "metric_space": "humanml3d_22_canonical"})
    if args.out.exists():
        raise FileExistsError(args.out)
    write_rows(args.out, summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    for run, fields in ((prompt, ("plan", "external", "historical", "retrieval", "out")),
                        (music, ("plan", "rhythmflow", "bailando", "out")),
                        (tokenizer, ("historical", "t2m-gpt", "motiongpt", "bailando", "out"))):
        p = commands.add_parser(run.__name__)
        p.set_defaults(run=run)
        for field in fields:
            p.add_argument("--" + field, type=Path, required=True)
        if run is prompt:
            p.add_argument("--model", choices=("mdm", "motiongpt", "t2m_gpt"), required=True)
        if run is music:
            p.add_argument("--edge", type=Path)
            p.add_argument("--edge-job-id", type=int)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
