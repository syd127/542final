"""Audit generated prompt rows and compare them with the immutable RhythmFlow controls."""
import argparse
from collections import Counter
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # experiments/: shared eval modules
from eval_common import write_rows
from eval_summary import DIALS
from eval_targeted_audit import average, index
from ext_prompt import read

KEYS = ("dataset", "sequence_id", "start", "seed")
REFERENCES = ("phi_no_text", "phi_text", "retrieval_text_only", "oracle")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("plan", "external", "historical", "retrieval", "out"):
        p.add_argument("--" + field, type=Path, required=True)
    p.add_argument("--model", choices=("mdm", "motiongpt", "t2m_gpt"), required=True)
    args = p.parse_args()
    plan = index(read(args.plan), (*KEYS, "form"))
    rows = index(read(args.external), (*KEYS, "form"))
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
                out.append(fields | dict(reference="", reference_run="") | average(local, metric, "sequence_id", KEYS))
                for ref in REFERENCES:
                    against = index(filter_dataset(references[ref]), KEYS)
                    run = "2811" if ref == "retrieval_text_only" else "67022732"
                    out.append(fields | dict(reference=ref, reference_run=run) | average(
                        local, metric, "sequence_id", KEYS, against))
                if form == "rephrased":
                    verbatim = index([r for r in filter_dataset(rows.values()) if r["form"] == "verbatim"], KEYS)
                    out.append(fields | dict(reference="verbatim", reference_run=args.model) |
                               average(local, metric, "sequence_id", KEYS, verbatim))
    args.out.mkdir(parents=True, exist_ok=False)
    write_rows(args.out / "prompt_comparisons.csv", out)
    write_rows(args.out / "prompt_coverage.csv", coverage)


if __name__ == "__main__":
    main()
