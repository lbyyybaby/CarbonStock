"""Aggregate fixed-checkpoint experiment evaluations across model seeds."""
from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Iterable, Sequence


METRICS = ("rmse", "mae", "r2", "bias")
SENSOR_ORDER = {"s1": 0, "s2": 1, "s1_s2": 2}
AGBD_BIN_ORDER = {"[0, 30)": 0, "[30, 100)": 1, "[100, 200)": 2, "[200, inf)": 3}


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _evaluation_path(run: Path) -> Path | None:
    candidates = (
        run / "evaluation-test" / "evaluation_metrics.json",
        run / "evaluation" / "evaluation_metrics.json",
    )
    return next((path for path in candidates if path.is_file()), None)


def discover_rows(runs_root: Path) -> tuple[list[dict], list[dict]]:
    rows, bin_rows = [], []
    for summary_path in sorted(runs_root.rglob("data_summary.json")):
        run = summary_path.parent
        summary = _read_json(summary_path)
        experiment = summary.get("config", {}).get("experiment")
        if not isinstance(experiment, dict) or experiment.get("phase") != "full":
            continue
        evaluation_path = _evaluation_path(run)
        if evaluation_path is None:
            continue
        evaluation = _read_json(evaluation_path)
        scores = evaluation.get("metrics", {}).get("test")
        if not isinstance(scores, dict):
            continue
        row = {
            "scenario": str(experiment["scenario"]),
            "family": str(experiment["family"]),
            "train_regions": str(experiment["train_regions"]),
            "target_region": str(experiment["target_region"]),
            "sensor_mode": str(experiment["sensor_mode"]),
            "seed": int(experiment["seed"]),
            "run_dir": str(run),
            "n": int(scores["n"]),
            **{metric: scores.get(metric) for metric in METRICS},
        }
        if any(row[metric] is None for metric in METRICS):
            raise ValueError(f"Missing regression metric in {evaluation_path}")
        rows.append(row)
        bins_path = evaluation_path.parent / "by_agbd_bin.csv"
        if not bins_path.is_file():
            raise FileNotFoundError(f"Missing AGBD-bin metrics: {bins_path}")
        with bins_path.open(newline="", encoding="utf-8-sig") as stream:
            for raw in csv.DictReader(stream):
                if raw.get("split") != "test":
                    continue
                bin_rows.append(
                    {
                        **{key: row[key] for key in (
                            "scenario", "family", "train_regions", "target_region",
                            "sensor_mode", "seed", "run_dir",
                        )},
                        "agbd_bin": raw["agbd_bin"],
                        "n": int(raw["n"]),
                        **{
                            metric: float(raw[metric]) if raw.get(metric) not in (None, "") else None
                            for metric in METRICS
                        },
                    }
                )
    return rows, bin_rows


def _group_summary(rows: Iterable[dict], group_fields: Sequence[str]) -> list[dict]:
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for row in rows:
        groups[tuple(row[field] for field in group_fields)].append(row)
    result = []
    for key, members in sorted(groups.items()):
        record = dict(zip(group_fields, key))
        record["seed_count"] = len(members)
        record["seeds"] = ",".join(str(seed) for seed in sorted({row["seed"] for row in members}))
        record["n_min"] = min(row["n"] for row in members)
        record["n_max"] = max(row["n"] for row in members)
        for metric in METRICS:
            values = [float(row[metric]) for row in members if row[metric] is not None]
            record[f"{metric}_mean"] = statistics.fmean(values) if values else None
            record[f"{metric}_sd"] = statistics.stdev(values) if len(values) > 1 else None
        result.append(record)
    return result


def aggregate(
    rows: Sequence[dict],
    bin_rows: Sequence[dict],
    required_seeds: Sequence[int],
    allow_incomplete: bool = False,
) -> tuple[list[dict], list[dict]]:
    overall_fields = ("scenario", "family", "train_regions", "target_region", "sensor_mode")
    bin_fields = (*overall_fields, "agbd_bin")
    seen = set()
    duplicates = []
    for row in rows:
        key = (*(row[field] for field in overall_fields), row["seed"])
        if key in seen:
            duplicates.append(key)
        seen.add(key)
    if duplicates:
        raise ValueError(f"Duplicate completed runs for experiment/seed: {duplicates}")
    overall, by_bin = _group_summary(rows, overall_fields), _group_summary(bin_rows, bin_fields)
    overall.sort(
        key=lambda row: (
            row["scenario"], SENSOR_ORDER.get(row["sensor_mode"], len(SENSOR_ORDER)),
            row["sensor_mode"],
        )
    )
    by_bin.sort(
        key=lambda row: (
            row["scenario"], SENSOR_ORDER.get(row["sensor_mode"], len(SENSOR_ORDER)),
            row["sensor_mode"], AGBD_BIN_ORDER.get(row["agbd_bin"], len(AGBD_BIN_ORDER)),
            row["agbd_bin"],
        )
    )
    expected = set(required_seeds)
    if not allow_incomplete:
        incomplete = [
            (row["scenario"], row["sensor_mode"], row.get("agbd_bin", "overall"), row["seeds"])
            for row in (*overall, *by_bin)
            if {int(seed) for seed in row["seeds"].split(",") if seed} != expected
        ]
        if incomplete:
            raise ValueError(f"Incomplete seed groups; expected {sorted(expected)}: {incomplete}")
    changed_counts = [
        (row["scenario"], row["sensor_mode"], row.get("agbd_bin", "overall"), row["n_min"], row["n_max"])
        for row in (*overall, *by_bin)
        if row["n_min"] != row["n_max"]
    ]
    if changed_counts:
        raise ValueError(f"Fixed test membership changed across seeds: {changed_counts}")
    scenario_counts: dict[str, set[int]] = defaultdict(set)
    for row in overall:
        scenario_counts[row["scenario"]].add(row["n_min"])
    changed_sensors = {name: sorted(values) for name, values in scenario_counts.items() if len(values) != 1}
    if changed_sensors:
        raise ValueError(f"Target membership changed across sensor modes: {changed_sensors}")
    scenario_bin_counts: dict[tuple[str, str], set[int]] = defaultdict(set)
    for row in by_bin:
        scenario_bin_counts[(row["scenario"], row["agbd_bin"])].add(row["n_min"])
    changed_bins = {
        f"{scenario}/{agbd_bin}": sorted(values)
        for (scenario, agbd_bin), values in scenario_bin_counts.items()
        if len(values) != 1
    }
    if changed_bins:
        raise ValueError(f"AGBD-bin membership changed across sensor modes: {changed_bins}")
    return overall, by_bin


def _write_csv(path: Path, rows: Sequence[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_outputs(output: Path, rows: Sequence[dict], overall: Sequence[dict], by_bin: Sequence[dict]) -> None:
    output.mkdir(parents=True, exist_ok=True)
    payload = {"seed_level": list(rows), "mean_sd": list(overall), "by_agbd_bin_mean_sd": list(by_bin)}
    (output / "aggregate_results.json").write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    _write_csv(output / "seed_level_metrics.csv", rows)
    _write_csv(output / "mean_sd_metrics.csv", overall)
    _write_csv(output / "by_agbd_bin_mean_sd.csv", by_bin)
    lines = [
        "# Main experiment results",
        "",
        "Metrics are pooled over the fixed test manifest in each seed. SD is the sample standard deviation across seeds.",
        "",
        "| Scenario | Sensor | Seeds | RMSE mean +/- SD | MAE mean +/- SD | R2 mean +/- SD | Bias mean +/- SD |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    def cell(row: dict, metric: str) -> str:
        mean, sd = row[f"{metric}_mean"], row[f"{metric}_sd"]
        return (
            "n/a" if mean is None
            else f"{mean:.4f} +/- {sd:.4f}" if sd is not None
            else f"{mean:.4f} +/- n/a"
        )

    for row in overall:
        lines.append(
            f"| {row['scenario']} | {row['sensor_mode']} | {row['seed_count']} | "
            f"{cell(row, 'rmse')} | {cell(row, 'mae')} | {cell(row, 'r2')} | {cell(row, 'bias')} |"
        )
    lines += [
        "",
        "## Metrics by GEDI AGBD range",
        "",
        "| Scenario | Sensor | AGBD range (Mg/ha) | Test n | RMSE mean +/- SD | MAE mean +/- SD | R2 mean +/- SD | Bias mean +/- SD |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in by_bin:
        lines.append(
            f"| {row['scenario']} | {row['sensor_mode']} | {row['agbd_bin']} | {row['n_min']} | "
            f"{cell(row, 'rmse')} | {cell(row, 'mae')} | {cell(row, 'r2')} | {cell(row, 'bias')} |"
        )
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-root", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--required-seeds", nargs="+", type=int, default=(42, 43, 44))
    parser.add_argument("--allow-incomplete", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    rows, bin_rows = discover_rows(args.runs_root.expanduser().resolve())
    if not rows:
        raise ValueError("No completed full-phase fixed-checkpoint evaluations were found.")
    overall, by_bin = aggregate(rows, bin_rows, args.required_seeds, args.allow_incomplete)
    write_outputs(args.output_dir.expanduser().resolve(), rows, overall, by_bin)
    print(f"Aggregated {len(rows)} seed runs into {len(overall)} experiment groups.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
