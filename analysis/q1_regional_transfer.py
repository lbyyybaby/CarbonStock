"""Pool frozen zero-shot predictions by the two Indonesian study domains."""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

from analysis.q1_diagnostics import _disjoint, _interval_row, metric_rows, paired_rows, read_predictions
from analysis.shot_metrics import write_csv
from common.serialization import sha256, write_json
from experiments import south_vietnam as south


TARGETS = {
    "east_indonesia": ("Bintuni",),
    "west_indonesia": ("Sumatra122", "Sumatra155"),
}
REFERENCE = ("ResNet", "pretrained", "s1_s2")
REPLICATES = 2000
PRIMARY_SHOTS = {"east_indonesia": 43_999, "west_indonesia": 57_209}
TAIL_SHOTS = {"east_indonesia": 2_092, "west_indonesia": 60}


def pooled_shots(root, areas, tasks, filename):
    pooled = {}
    for aoi in areas:
        directory = root / "transfer" / aoi
        data = read_predictions([directory / task / filename for task in tasks])
        if data.keys() & pooled.keys():
            raise ValueError(f"GEDI IDs overlap among AOIs being pooled: {areas}")
        if {position[0] for position, _, _ in data.values()} != {aoi}:
            raise ValueError(f"Prediction records do not match their AOI: {directory}")
        pooled.update(data)
    return pooled


def summarize(root, output):
    entries = south.read(root / "transfer_models.json")
    task_groups = defaultdict(dict)
    for entry in entries:
        task = entry["task"]
        key = task["model"], task["init"], task["sensor"]
        task_groups[key][task["seed"]] = task["task_id"]
    if len(task_groups) != 6 or any(set(seeds) != set(south.SEEDS) for seeds in task_groups.values()):
        raise ValueError("The frozen zero-shot plan must contain six recipes and three seeds per recipe")

    metrics, comparisons, intervals = [], [], []
    for domain, areas in TARGETS.items():
        domain_data = {}
        for model, seeds in sorted(task_groups.items()):
            tasks = [seeds[seed] for seed in south.SEEDS]
            primary = pooled_shots(root, areas, tasks, "test_shots.csv")
            tail = pooled_shots(root, areas, tasks, "test_high_extrapolation_shots.csv")
            if len(primary) != PRIMARY_SHOTS[domain] or len(tail) != TAIL_SHOTS[domain] or primary.keys() & tail.keys():
                raise ValueError(f"Unexpected primary or extrapolation shot inventory for {domain}")
            calibration_paths = [root / "transfer" / areas[0] / task / "calibration_shots.csv" for task in tasks]
            for aoi in areas[1:]:
                if any((root / "transfer" / aoi / task / "calibration_shots.csv").resolve() != path.resolve()
                       for task, path in zip(tasks, calibration_paths)):
                    raise ValueError(f"AOIs in {domain} have different source calibration predictions")
            calibration = read_predictions(calibration_paths)
            _disjoint(calibration, primary, 2520)
            prefix = dict(zip(("model", "init", "sensor"), model), domain=domain,
                          constituent_aois=",".join(areas))
            rows, _ = metric_rows(primary, {}, tail, REPLICATES)
            metrics.extend({**prefix, **row} for row in rows
                           if row["aoi"] == "all" and row["stratification"] == "range")
            intervals.append({**prefix, **_interval_row("source_pooled", "original_evaluation", domain,
                                                        calibration, primary, .90, REPLICATES)})
            domain_data[model] = primary
        for model, rows in sorted(domain_data.items()):
            if model != REFERENCE:
                differences = paired_rows(domain_data[REFERENCE], rows, REPLICATES)
                difference = next(row for row in differences if row["aoi"] == "all")
                comparisons.append({
                    "domain": domain, "model_a": "_".join(REFERENCE), "model_b": "_".join(model),
                    **{key: value for key, value in difference.items() if key != "aoi"},
                })
        print(f"{domain}: {PRIMARY_SHOTS[domain]} pooled primary shots", flush=True)
    output.mkdir(parents=True, exist_ok=True)
    for name, rows in (("regional_transfer_metrics.csv", metrics), ("regional_transfer_paired_rmse.csv", comparisons),
                       ("regional_transfer_intervals.csv", intervals)):
        write_csv(output / name, rows)
    write_json(output / "regional_transfer_complete.json", {
        "primary_shots": PRIMARY_SHOTS, "extrapolation_shots": TAIL_SHOTS, "constituent_aois": TARGETS,
        "seed_domain_evaluations": len(entries) * len(TARGETS),
        "point_results_sha256": sha256(root / "results" / "point_and_interval_complete.json"),
        "pooling": "exact shot union within each seed, followed by metrics averaged across the three seeds",
        "bootstrap": "paired 2520 m spatial cells nested by AOI within domain",
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    summarize(args.root.resolve(), args.output.resolve())


if __name__ == "__main__":
    main()
