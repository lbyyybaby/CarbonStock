"""Assemble the Q1 point-model results and record the GEDI metadata status."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

from analysis.q1_diagnostics import metric_rows, paired_rows, read_predictions
from analysis.shot_metrics import write_csv
from common.serialization import sha256, write_json


def coverage(root):
    from analysis.q1_diagnostics import audit_input_coverage

    processed = Path.home() / "data/CarbonStock/releases/mangrove-patches-v1/processed"
    periods = sorted(path for domain in processed.iterdir() for aoi in domain.iterdir() for path in aoi.iterdir()
                     if (path / "shot_number").is_dir())
    if len(periods) != 30:
        raise ValueError(f"Expected 30 AOI-periods, found {len(periods)}")
    destination = root / "results" / "input_coverage"
    destination.mkdir(parents=True, exist_ok=True)
    write_csv(destination / "input_coverage.csv", audit_input_coverage(periods))


def capacity_comparison(root, plan, capacity_runs):
    from experiments import south_vietnam as south

    baseline = [entry for entry in south.read(plan)["existing_models"]
                if (entry["task"]["model"], entry["task"]["init"], entry["task"]["sensor"])
                == ("ResNet", "pretrained", "s1_s2")]
    if len(baseline) != 3:
        raise ValueError("Expected three locked SoftCon fusion seeds for the capacity comparison.")
    baseline_runs = [Path(entry["run"]) for entry in sorted(baseline, key=lambda value: value["task"]["seed"])]
    control = read_predictions([directory / "test_shots.csv" for directory in capacity_runs])
    fusion = read_predictions([directory / "test_shots.csv" for directory in baseline_runs])
    results = root / "results"
    write_csv(results / "sar_control_south_paired_rmse.csv", paired_rows(fusion, control, 2000))
    metrics = []
    for name, arms, directories in (("s1_s2", fusion, baseline_runs), ("s2_x2", control, capacity_runs)):
        rows, _ = metric_rows(arms, {}, {}, 2000)
        parameters = {south.read(path / "config.json")["parameters"] for path in directories}
        if len(parameters) != 1:
            raise ValueError(f"Parameter count varies across seeds for {name}.")
        metrics.extend({"arm": name, "parameters": next(iter(parameters)), **row}
                       for row in rows if row["stratification"] == "range")
    write_csv(results / "sar_control_south_metrics.csv", metrics)


def run(root):
    from experiments import south_vietnam as south

    primary = root / "results" / "zero_shot_complete.json"
    loro = root / "loro" / "metrics.csv"
    comparisons = root / "loro" / "paired_differences.csv"
    plan = root / "transfer_plan.json"
    if json.loads(primary.read_text())["primary_evaluations"] != 54:
        raise ValueError("The zero-shot manifest must contain all 54 planned evaluations.")
    source = Path(json.loads(plan.read_text())["source"])
    control = root / "south_control"
    control_tasks = south.read(control / "tasks.json")
    capacity_runs = [control / "runs" / task["task_id"] for task in control_tasks]
    if len(capacity_runs) != 3 or not all((path / "evaluation_complete.json").is_file() for path in capacity_runs):
        raise ValueError("The three paired capacity-control evaluations must complete before summarizing.")
    capacity_comparison(root, plan, capacity_runs)
    release = Path.home() / "data/CarbonStock/releases/mangrove-patches-v1"
    quality = root / "gedi_quality" / "extracted.csv"
    diagnostics = root / "results" / "diagnostics"
    arguments = [sys.executable, "-Bu", "-m", "analysis.q1_diagnostics",
                 "--experiment-root", str(root), "--stage", "all", "--output", str(diagnostics),
                 "--patch-release-plan", str(release / "plan.json")]
    if quality.is_file():
        arguments.extend(("--gedi-quality", str(quality)))
    subprocess.run(arguments, check=True)
    detailed = {str(path.relative_to(root)): sha256(path) for path in (primary, loro, comparisons)}
    metadata_status = "available" if quality.is_file() else "authorization_or_quality_export_required"
    write_json(root / "results" / "point_and_interval_complete.json",
               {"point_model_evaluations": 54, "loro_evaluations": 36, "capacity_controls": len(capacity_runs),
                "gedi_quality_metadata": metadata_status, "source_benchmark": str(source),
                "agbd_se": "deferred_at_user_request",
                "summary_sha256": detailed})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("coverage", "run"))
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    (coverage if args.stage == "coverage" else run)(args.root.resolve())


if __name__ == "__main__":
    main()
