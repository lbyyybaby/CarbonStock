"""Submit one dependency-bound fixed-checkpoint evaluation per full run."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path


def _job_number(path: Path) -> int:
    value = path.read_text(encoding="utf-8").strip().split(";", 1)[0]
    if not value.isdigit():
        raise ValueError(f"Invalid Slurm job ID in {path}: {value!r}")
    return int(value)


def discover_runs(runs_root: Path, first_job: int, last_job: int) -> list[tuple[int, Path]]:
    found = []
    for path in runs_root.glob("*/slurm_job_id.txt"):
        job = _job_number(path)
        if first_job <= job <= last_job:
            found.append((job, path.parent.resolve()))
    found.sort()
    expected = set(range(first_job, last_job + 1))
    actual = {job for job, _ in found}
    if actual != expected:
        raise ValueError(
            f"Training run discovery mismatch: missing={sorted(expected - actual)}, "
            f"unexpected={sorted(actual - expected)}"
        )
    return found


def submit(
    repository: Path,
    runs: list[tuple[int, Path]],
    script: Path,
    dry_run: bool,
) -> list[dict]:
    records = []
    for training_job, run_dir in runs:
        marker = run_dir / "evaluation_job_id.txt"
        command = [
            "sbatch", "--parsable", f"--dependency=afterok:{training_job}",
            f"--chdir={repository}", f"--output={run_dir}/evaluation-%j.out",
            f"--error={run_dir}/evaluation-%j.err", str(script), str(run_dir),
        ]
        if marker.is_file():
            evaluation_job = _job_number(marker)
            status = "existing"
        elif dry_run:
            evaluation_job = None
            status = "dry-run"
        else:
            result = subprocess.run(
                command, cwd=repository, check=True, capture_output=True, text=True
            )
            raw = result.stdout.strip().split(";", 1)[0]
            if not raw.isdigit():
                raise ValueError(f"Unexpected sbatch response for {run_dir}: {result.stdout!r}")
            evaluation_job = int(raw)
            marker.write_text(f"{evaluation_job}\n", encoding="utf-8")
            status = "submitted"
        records.append(
            {
                "training_job_id": training_job,
                "evaluation_job_id": evaluation_job,
                "run_dir": str(run_dir),
                "dependency": f"afterok:{training_job}",
                "status": status,
                "command": command,
            }
        )
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-root", type=Path, default=Path("runs/agbd"))
    parser.add_argument("--first-job", required=True, type=int)
    parser.add_argument("--last-job", required=True, type=int)
    parser.add_argument("--script", type=Path, default=Path("slurm/evaluate.slurm"))
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--record", type=Path)
    args = parser.parse_args()
    repository = Path(__file__).resolve().parents[2]
    runs_root = args.runs_root if args.runs_root.is_absolute() else repository / args.runs_root
    script = args.script if args.script.is_absolute() else repository / args.script
    if not script.is_file():
        raise FileNotFoundError(script)
    runs = discover_runs(runs_root.resolve(), args.first_job, args.last_job)
    records = submit(repository, runs, script.resolve(), args.dry_run)
    payload = {"count": len(records), "runs": records}
    if args.record:
        record = args.record if args.record.is_absolute() else repository / args.record
        record.parent.mkdir(parents=True, exist_ok=True)
        record.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
