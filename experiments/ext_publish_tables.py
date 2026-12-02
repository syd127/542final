"""Collect audited comparison and coverage rows for external publication tables."""
import argparse
import csv
from pathlib import Path

from ext_prompt import read

REFERENCES = ("phi_no_text", "phi_text", "retrieval_text_only", "oracle")
JOBS = {"mdm": "118395", "t2m_gpt": "118563", "motiongpt": "118565"}


def write_release_rows(target, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    pending = target.with_suffix(".tmp")
    with pending.open("x", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    pending.replace(target)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("prompt-root", "music", "controls", "out"):
        p.add_argument("--" + field, type=Path, required=True)
    args = p.parse_args()
    prompt, coverage = [], []
    for model, job in JOBS.items():
        comparisons = read(args.prompt_root / model / "prompt_comparisons.csv")
        counts = read(args.prompt_root / model / "prompt_coverage.csv")
        for form in ("verbatim", "rephrased"):
            if sum(int(r["n_rows"]) for r in counts if r["form"] == form and r["dataset"] == "all") != 417:
                raise ValueError(f"Invalid total counts for {job}/{form}")
        prompt.extend(r | {"source_run": job,
                           "reference_run": job if r["reference"] == "verbatim" else r["reference_run"],
                           "stats_seed": 2026, "bootstrap_draws": 1000} for r in comparisons)
        coverage.extend(r | {"source_run": job} for r in counts)
    for row in read(args.controls):
        if row["condition"] in REFERENCES and not row["reference"] and row["metric"].startswith("hit_"):
            prompt.append(row | {"model": row["condition"], "form": "control",
                                 "stats_seed": 2026, "bootstrap_draws": 1000})

    music = read(args.music)
    for row in music:
        if row["model"] == "bailando":
            row["source_run"] = "119228"
        if row["model"] == "edge" and not row["source_run"].isdigit():
            raise ValueError("EDGE statistics require a verified Slurm source job")
    if not all(any(r["model"] == model for r in music) for model in ("rhythmflow", "bailando")):
        raise ValueError("Music comparisons must include both completed models")

    args.out.mkdir(parents=True, exist_ok=True)
    for file, rows in (("external_prompt.csv", prompt), ("external_prompt_coverage.csv", coverage),
                       ("external_music.csv", music)):
        target = args.out / file
        if target.exists():
            raise FileExistsError(target)
        write_release_rows(target, rows)


if __name__ == "__main__":
    main()
