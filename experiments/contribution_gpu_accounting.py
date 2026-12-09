"""Capture one Slurm accounting query; never poll in a loop."""
import argparse
import csv
from datetime import datetime, timezone
import io
import json
from pathlib import Path
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    if not all(job.isdecimal() for job in args.jobs):
        raise ValueError("Slurm job IDs must contain only digits")
    command = ["sacct", "-j", ",".join(args.jobs), "-P", "--format",
               "JobIDRaw,JobName,State,ElapsedRaw,AllocTRES,TRESUsageInMax,Start,End,ExitCode"]
    result = subprocess.run(command, text=True, capture_output=True, check=True)
    rows = list(csv.DictReader(io.StringIO(result.stdout), delimiter="|"))
    captured = datetime.now(timezone.utc).isoformat()
    jobs = []
    for job in args.jobs:
        found = [r for r in rows if r["JobIDRaw"] == job]
        if len(found) != 1:
            raise ValueError(f"Expected one allocation accounting record for {job}, found {len(found)}")
        row = found[0]
        batch = next((r for r in rows if r["JobIDRaw"] == job + ".batch"), {})
        allocation = dict(item.split("=", 1) for item in row["AllocTRES"].split(",") if "=" in item)
        gpu_count = int(allocation.get("gres/gpu", "0"))
        elapsed = int(row["ElapsedRaw"] or 0)
        terminal = row["State"].split()[0] in ("COMPLETED", "FAILED", "CANCELLED", "TIMEOUT", "OUT_OF_MEMORY", "NODE_FAIL")
        jobs.append(dict(job_id=job, state=row["State"], elapsed_seconds=elapsed,
                         allocated_gpu_count=gpu_count,
                         allocated_gpu_seconds=elapsed * gpu_count,
                         allocated_gpu_hours=elapsed * gpu_count / 3600,
                         usage_is_final=terminal, start=row["Start"], end=row["End"],
                         exit_code=row["ExitCode"], sampled_maximum_tres=batch.get("TRESUsageInMax", ""),
                         captured_utc=captured))
    args.out.mkdir(parents=True)
    (args.out / "sacct.psv").write_text(result.stdout)
    with (args.out / "gpu_accounting.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(jobs[0]))
        writer.writeheader()
        writer.writerows(jobs)
    final_seconds = sum(row["allocated_gpu_seconds"] for row in jobs if row["usage_is_final"])
    (args.out / "summary.json").write_text(json.dumps(dict(
        captured_utc=captured, command=command, jobs=jobs,
        terminal_allocated_gpu_seconds=final_seconds,
        terminal_allocated_gpu_hours=final_seconds / 3600,
        all_jobs_terminal=all(row["usage_is_final"] for row in jobs),
        interpretation="Allocated time, not measured accelerator-active time; excludes unlisted historical jobs"),
        indent=2) + "\n")
    print(f"Captured {len(jobs)} jobs; terminal allocation {final_seconds} GPU-seconds")


if __name__ == "__main__":
    main()
