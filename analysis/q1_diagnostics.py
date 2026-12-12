"""Shot-level sensitivity and spatially held-out empirical interval diagnostics."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import re

import numpy as np

from analysis.shot_metrics import metric_summary, paired_difference, write_csv
from common.serialization import sha256, write_json


EPOCH = datetime(2018, 1, 1, tzinfo=timezone.utc)
QUALITY_FLAGS = {"algorithm_run_flag": 1, "l4_quality_flag": 1, "degrade_flag": 0}
QUALITY_COLUMNS = (*QUALITY_FLAGS, "l2_quality_flag", "predictor_limit_flag",
                   "response_limit_flag", "sensitivity", "agbd_se", "delta_time")
BLOCK = re.compile(r"(?:.*\|)?x([+-]?\d+)\|y([+-]?\d+)$")


def canonical_shot(value):
    value = str(value).strip()
    if not value.isascii() or not value.isdecimal() or not 0 < int(value) < 2**64:
        raise ValueError(f"Invalid exact GEDI shot_number: {value!r}.")
    return str(int(value))


def read_table(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        yield from csv.DictReader(stream)


def read_predictions(paths):
    tables = []
    for path in paths:
        rows = {}
        for row in read_table(path):
            shot = canonical_shot(row["shot_number"])
            coordinates = (row["aoi"], row["block_id"], row.get("period", ""))
            target, prediction = float(row["target_agbd"]), float(row["prediction_agbd"])
            if shot in rows or not all(coordinates[:2]) or not np.isfinite([target, prediction]).all():
                raise ValueError(f"Duplicate shot or invalid prediction record in {path}: {shot}.")
            rows[shot] = (coordinates, target, prediction)
        if not rows:
            raise ValueError(f"Empty prediction cohort: {path}.")
        tables.append(rows)
    if not tables:
        raise ValueError("At least one seed prediction file is required.")
    reference = tables[0]
    ids = sorted(reference, key=int)
    for rows in tables[1:]:
        if rows.keys() != reference.keys() or any(rows[shot][:2] != reference[shot][:2] for shot in ids):
            raise ValueError("Prediction files must match in exact shot, AOI, period, block, and target.")
    return {shot: (*reference[shot][:2], [rows[shot][2] for rows in tables]) for shot in ids}


def load_metadata(paths):
    """Preserve exact IDs and distinguish missing fields from failed thresholds."""
    output = defaultdict(dict)
    for path in paths:
        for row in read_table(path):
            if not (row.get("shot_number") or "").strip():
                continue
            shot = canonical_shot(row["shot_number"])
            for key in QUALITY_COLUMNS:
                if row.get(key) in (None, ""):
                    continue
                try:
                    value = float(row[key])
                except ValueError:
                    continue
                if not np.isfinite(value) or value < 0:
                    continue
                current = output[shot].get(key)
                tolerance = 1e-3 if key == "delta_time" else 1e-7
                if current is not None and not np.isclose(current, value, rtol=0, atol=tolerance):
                    raise ValueError(f"Inconsistent {key} for exact GEDI shot {shot} in {path}.")
                output[shot][key] = value
    return output


def metric_rows(predictions, metadata, tail, replicates):
    rows, joined = [], []
    groups = defaultdict(list)
    for cohort, scoring in (("primary", predictions), ("extrapolation", tail)):
        for shot, (position, truth, estimates) in scoring.items():
            if not (0 <= truth <= 500 if cohort == "primary" else truth > 500):
                raise ValueError(f"{shot} is outside the declared {cohort} AGBD range.")
            aoi, block, period = position
            values = metadata.get(shot, {})
            measured = values.keys() >= QUALITY_FLAGS.keys()
            passes = measured and all(values[key] == expected for key, expected in QUALITY_FLAGS.items())
            time = EPOCH + timedelta(seconds=values["delta_time"]) if "delta_time" in values else None
            joined.append({"shot_number": shot, "aoi": aoi, "period": period, "block_id": block,
                           "cohort": cohort, "target_agbd": truth,
                           "mean_prediction_agbd": np.mean(estimates),
                           "quality_flags_available": measured, "pass_quality_flags": passes if measured else "",
                           "acquired_at_utc": time.isoformat() if time else "",
                           **{key: values.get(key, "") for key in QUALITY_COLUMNS}})
            strata = [("range", "0–500" if cohort == "primary" else ">500")]
            if 200 <= truth <= 500:
                strata.append(("range", "200–500"))
            if measured:
                strata.append(("GEDI_flags", "pass" if passes else "fail"))
                if passes and "sensitivity" in values:
                    strata.append(("GEDI_sensitivity", ">=0.95" if values["sensitivity"] >= .95 else "<0.95"))
            if "agbd_se" in values:
                relative_se = values["agbd_se"] / truth if truth > 0 else np.inf
                strata.append(("GEDI_relative_se", "<=0.5" if relative_se <= .5 else ">0.5"))
            if time:
                strata.append(("acquisition_year", str(time.year)))
            if period:
                strata.append(("observation_period", period))
            for stratification, label in strata:
                for region in ("all", aoi):
                    groups[region, cohort, stratification, label].append((truth, estimates, f"{aoi}|{block}"))
    for (aoi, cohort, stratification, label), records in sorted(groups.items()):
        truth, prediction, block = zip(*records)
        rows.append({"aoi": aoi, "cohort": cohort, "stratification": stratification, "stratum": label,
                     **metric_summary(np.array(truth), np.array(prediction), np.array(block), replicates)})
    return rows, joined


def paired_rows(candidate, reference, replicates):
    if candidate.keys() != reference.keys() or any(candidate[shot][:2] != reference[shot][:2] for shot in candidate):
        raise ValueError("Paired model comparison requires identical shot, block, target, and period.")
    groups = defaultdict(list)
    for shot, (position, truth, estimates) in candidate.items():
        aoi, block, _ = position
        for region in ("all", aoi):
            groups[region].append((truth, estimates, reference[shot][2], f"{aoi}|{block}"))
    results = []
    for aoi, entries in sorted(groups.items()):
        truth, first, second, blocks = zip(*entries)
        results.append({"aoi": aoi, **paired_difference(np.array(truth), np.array(first),
                                                       np.array(second), np.array(blocks), replicates)})
    return results


def audit_input_coverage(period_directories):
    """Count zero-covered and partially covered shots on the released patch mask."""
    periods = []
    for directory in period_directories:
        total, valid, primary_total, primary_valid = Counter(), Counter(), Counter(), Counter()
        shot_paths = sorted((directory / "shot_number").glob("*.npy"))
        if not shot_paths:
            raise ValueError(f"No shot arrays in {directory / 'shot_number'}.")
        for path in shot_paths:
            ids = np.load(path, mmap_mode="r", allow_pickle=False)
            if ids.dtype.kind not in "iu" or ids.dtype.itemsize != 8:
                raise ValueError(f"Expected an exact 64-bit shot raster in {path}.")
            if not (ids > 0).any():
                continue
            truth = np.load(directory / "gedi" / path.name, mmap_mode="r", allow_pickle=False)
            mask = np.load(directory / "input_valid_mask" / path.name, mmap_mode="r", allow_pickle=False)
            if truth.shape != ids.shape or mask.shape != ids.shape or mask.dtype != np.bool_:
                raise ValueError(f"Incompatible patch shapes or coverage mask: {path}.")
            labeled = (ids > 0) & np.isfinite(truth) & (truth >= 0)
            primary = labeled & (truth <= 500)
            for counter, subset in ((total, labeled), (valid, labeled & mask),
                                    (primary_total, primary), (primary_valid, primary & mask)):
                unique, counts = np.unique(ids[subset], return_counts=True)
                counter.update(dict(zip(unique.tolist(), counts.tolist())))
        periods.append({"aoi": directory.parent.name, "period": directory.name,
                        "shots_with_raster_label": len(total),
                        "shots_missing_all_input": len(total.keys() - valid.keys()),
                        "shots_with_partial_input": sum(0 < valid[shot] < count for shot, count in total.items()),
                        "primary_range_shots_before_input_mask": len(primary_total),
                        "primary_range_shots_after_input_mask": len(primary_valid),
                        "primary_range_shots_excluded_due_to_input_mask": len(primary_total.keys() - primary_valid.keys()),
                        "labeled_pixels": total.total(), "valid_labeled_pixels": valid.total()})
    return periods


def _partition_area(predictions, aoi, buffer_blocks):
    counts = Counter(position[1] for position, truth, _ in predictions.values()
                     if position[0] == aoi and 0 <= truth <= 500)
    grid = {}
    for block in counts:
        match = BLOCK.fullmatch(block)
        if not match:
            raise ValueError(f"Need grid block IDs to enforce a geographic buffer: {block!r}.")
        grid[block] = tuple(map(int, match.groups()))
    candidates = []
    for axis in range(2):
        for cut in sorted({point[axis] for point in grid.values()}):
            lower = {block for block, point in grid.items() if point[axis] <= cut}
            upper = {block for block, point in grid.items() if point[axis] > cut + buffer_blocks}
            n1 = sum(counts[block] for block in lower)
            n2 = sum(counts[block] for block in upper)
            if min(n1, n2) >= 19 and min(len(lower), len(upper)) >= 2:
                candidates.append((min(n1, n2), n1 + n2, -axis, -cut, lower, upper))
    if not candidates:
        raise ValueError(f"{aoi} lacks two calibration and two evaluation blocks separated by the buffer.")
    _, _, _, _, calibration, evaluation = max(candidates, key=lambda row: row[:4])
    return calibration, evaluation, counts.keys() - calibration - evaluation


def _block_gap(first, second, block_size_m):
    blocks = [BLOCK.fullmatch(block) for block in (first, second)]
    if any(block is None for block in blocks):
        raise ValueError("Same-AOI calibration and evaluation require spatial grid block IDs.")
    a, b = (np.array(block.groups(), dtype=int) for block in blocks)
    return float(np.linalg.norm(np.maximum(np.abs(a - b) - 1, 0)) * block_size_m)


def _radius(residual, nominal):
    if not len(residual):
        raise ValueError("Empty calibration cohort.")
    rank = min(len(residual), int(np.ceil((len(residual) + 1) * nominal)))
    return float(np.partition(residual, rank - 1)[rank - 1])


def _interval_row(method, scope, aoi, calibration, evaluation, nominal, replicates):
    calibration_truth = np.array([row[1] for row in calibration.values()])
    calibration_pred = np.mean([row[2] for row in calibration.values()], axis=1)
    radius = _radius(np.abs(calibration_pred - calibration_truth), nominal)
    truth = np.array([row[1] for row in evaluation.values()])
    pred = np.mean([row[2] for row in evaluation.values()], axis=1)
    lower, upper = np.maximum(0, pred - radius), np.maximum(0, pred + radius)
    covers = (truth >= lower) & (truth <= upper)
    widths = upper - lower
    _, inverse = np.unique([f"{row[0][0]}|{row[0][1]}" for row in evaluation.values()], return_inverse=True)
    counts = np.bincount(inverse)
    limits = (None, None)
    if len(counts) >= 2:
        sums = np.bincount(inverse, weights=covers)
        rng = np.random.default_rng(20261207)
        probabilities = np.full(len(counts), 1 / len(counts))
        draws = [rng.multinomial(len(counts), probabilities, size=min(100, replicates - start))
                 for start in range(0, replicates, 100)]
        sample = np.concatenate([(weights @ sums) / (weights @ counts) for weights in draws])
        limits = tuple(map(float, np.quantile(sample, [.025, .975])))
    calibration_blocks = {row[0][:2] for row in calibration.values()}
    evaluation_blocks = {row[0][:2] for row in evaluation.values()}
    return {"method": method, "scope": scope, "aoi": aoi, "nominal_coverage": nominal,
            "calibration_shots": len(calibration),
            "calibration_blocks": len(calibration_blocks),
            "evaluation_shots": len(evaluation), "evaluation_blocks": len(counts),
            "shared_shot_centroid_blocks": len(calibration_blocks & evaluation_blocks),
            "coverage": float(covers.mean()), "coverage_ci_low": limits[0], "coverage_ci_high": limits[1],
            "mean_width_mg_ha": float(widths.mean()), "radius_mg_ha": radius,
            "interval_claim": "empirical coverage conditional on fitted seeds and reserved spatial blocks"}


def _disjoint(calibration, evaluation, block_size_m, require_buffer=False, historical=False):
    if calibration.keys() & evaluation.keys():
        raise ValueError("Calibration and evaluation contain the same GEDI shots.")
    partitions = []
    for rows in (calibration, evaluation):
        by_aoi = defaultdict(set)
        for position, _, _ in rows.values():
            by_aoi[position[0]].add(position[1])
        partitions.append(by_aoi)
    left, right = partitions
    for aoi in left.keys() & right.keys():
        if left[aoi] & right[aoi] and not historical:
            raise ValueError(f"Calibration and evaluation overlap spatial blocks in {aoi}.")
        if require_buffer and min(_block_gap(a, b, block_size_m) for a in left[aoi] for b in right[aoi]) < block_size_m:
            raise ValueError(f"Calibration and evaluation blocks are less than {block_size_m:g} m apart in {aoi}.")


def interval_rows(test, source, target, retrospective_aoi, block_size_m, nominal, replicates):
    if not source:
        return [], []
    _disjoint(source, test, block_size_m, historical=bool(retrospective_aoi))
    if target:
        _disjoint(target, test, block_size_m, require_buffer=True)
        _disjoint(source, target, block_size_m)
    rows, memberships = [], []
    for aoi in sorted({row[0][0] for row in test.values()}):
        evaluation = {shot: row for shot, row in test.items() if row[0][0] == aoi}
        original_scope = "historical_original_evaluation" if retrospective_aoi else "original_evaluation"
        rows.append(_interval_row("source_pooled", original_scope, aoi,
                                  source, evaluation, nominal, replicates))
        area_target = {shot: row for shot, row in target.items() if row[0][0] == aoi}
        if aoi == retrospective_aoi:
            calibration, holdout, _ = _partition_area(evaluation, aoi, buffer_blocks=1)
            area_target = {shot: row for shot, row in evaluation.items() if row[0][1] in calibration}
            memberships.extend({"aoi": aoi, "shot_number": shot, "block_id": row[0][1],
                                "role": "calibration" if row[0][1] in calibration else
                                "evaluation" if row[0][1] in holdout else "buffer"}
                               for shot, row in evaluation.items())
            evaluation = {shot: row for shot, row in evaluation.items() if row[0][1] in holdout}
            _disjoint(area_target, evaluation, block_size_m, require_buffer=True)
        if area_target:
            if len({row[0][1] for row in area_target.values()}) < 2 or len({row[0][1] for row in evaluation.values()}) < 2:
                raise ValueError(f"{aoi} lacks multiple blocks for recalibration and evaluation.")
            scope = "retrospective_buffered_holdout" if aoi == retrospective_aoi else "target_adaptation"
            rows.append(_interval_row("source_pooled", scope, aoi, source, evaluation, nominal, replicates))
            rows.append(_interval_row("target_multiblock", scope, aoi, area_target, evaluation, nominal, replicates))
            if aoi == retrospective_aoi:
                heldout_blocks = {row[0][1] for row in evaluation.values()}
                buffered_source = {shot: row for shot, row in source.items()
                                   if row[0][0] != aoi or all(
                                       _block_gap(row[0][1], block, block_size_m) >= block_size_m
                                       for block in heldout_blocks)}
                if len(buffered_source) >= 19:
                    _disjoint(buffered_source, evaluation, block_size_m, require_buffer=True)
                    rows.append(_interval_row("source_pooled_buffered", scope, aoi,
                                              buffered_source, evaluation, nominal, replicates))
    if retrospective_aoi and not memberships:
        raise ValueError(f"No test shots for retrospective AOI {retrospective_aoi}.")
    return rows, memberships


def run_analysis(args, metadata=None):
    test = read_predictions(args.predictions) if args.predictions else {}
    tail = read_predictions(args.extrapolation) if args.extrapolation else {}
    source = read_predictions(args.calibration) if args.calibration else {}
    target = read_predictions(args.target_calibration) if args.target_calibration else {}
    if test.keys() & tail.keys():
        raise ValueError("The extrapolation and primary cohorts contain the same GEDI shots.")
    if metadata is None:
        metadata = load_metadata(args.gedi_quality)
    metrics, joined = metric_rows(test, metadata, tail, args.replicates)
    intervals, spatial_split = interval_rows(test, source, target, args.retrospective_aoi,
                                             args.block_size_m, args.nominal_coverage, args.replicates)
    comparison = paired_rows(test, read_predictions(args.reference_predictions), args.replicates) if args.reference_predictions else []
    coverage = audit_input_coverage(args.coverage_period)
    args.output.mkdir(parents=True, exist_ok=True)
    for filename, rows in (("sensitivity.csv", metrics), ("shot_quality_join.csv", joined),
                           ("intervals.csv", intervals), ("retrospective_split.csv", spatial_split),
                           ("paired_rmse.csv", comparison), ("input_coverage.csv", coverage)):
        if rows:
            write_csv(args.output / filename, rows)
    files = args.predictions + args.reference_predictions + args.extrapolation + args.calibration + args.target_calibration + args.gedi_quality
    write_json(args.output / "diagnostics.json", {
        "inputs_sha256": {str(path): sha256(path) for path in files},
        "fit_seeds": len(args.predictions), "block_size_m": args.block_size_m,
        "nominal_coverage": args.nominal_coverage, "bootstrap_replicates": args.replicates,
        "retrospective_aoi": args.retrospective_aoi,
        "patch_coverage_periods": [str(path) for path in args.coverage_period],
        "joined_field_counts": {key: sum(row[key] != "" for row in joined) for key in QUALITY_COLUMNS},
        "quality_flags_complete": sum(row["quality_flags_available"] for row in joined),
        "cohort_shots": {"primary": len(test), "extrapolation": len(tail)},
        "interval_policy": "quantile of absolute seed-ensemble residuals, lower bound clipped at zero",
        "historical_overlap_policy": ("preserve historical pooled radius with shared grid cells reported"
                                      if args.retrospective_aoi else None),
    })


def run_experiment(args):
    """Use only outputs from the frozen experiment task lists and policies."""
    from copy import copy

    root, destination = args.experiment_root, args.output / args.stage
    if args.stage == "transfer":
        entries = json.loads((root / "transfer_models.json").read_text(encoding="utf-8"))
        tasks = [entry["task"] for entry in entries]
        cohorts = {"Bintuni": tasks, "Sumatra122": tasks, "Sumatra155": tasks}
        tail_name = "test_high_extrapolation_shots.csv"
    else:
        names = ("south_vietnam", "east_indonesia", "west_indonesia")
        cohorts = {name: json.loads((root / "loro" / name / "tasks.json").read_text(encoding="utf-8"))
                   for name in names}
        tail_name = "test_tail_shots.csv"
    metadata = load_metadata(args.gedi_quality)
    groups_index = []
    for region, cohort in cohorts.items():
        groups = defaultdict(list)
        for task in sorted(cohort, key=lambda row: row["seed"]):
            groups[task["model"], task["init"], task["sensor"]].append(task["task_id"])
        run_root = root / "transfer" / region if args.stage == "transfer" else root / "loro" / region / "runs"
        fusion = ("ResNet", "pretrained", "s1_s2")
        for key, tasks in sorted(groups.items()):
            if len(tasks) != 3:
                raise ValueError(f"Expected three fitted seeds for {args.stage}/{region}/{key}.")
            options = copy(args)
            options.output = destination / region / "_".join(key)
            options.coverage_period = []
            options.predictions = [run_root / task / "test_shots.csv" for task in tasks]
            options.calibration = [run_root / task / "calibration_shots.csv" for task in tasks]
            options.extrapolation = [run_root / task / tail_name for task in tasks]
            available_tail = [path for path in options.extrapolation if path.is_file()]
            if available_tail and len(available_tail) != len(tasks):
                raise ValueError(f"Extrapolation derived from only some of the fitted seeds: {region}/{key}.")
            options.extrapolation = available_tail
            options.reference_predictions = [
                run_root / task / "test_shots.csv" for task in groups[fusion]
            ] if key != fusion else []
            run_analysis(options, metadata)
            groups_index.append({"target": region, "model": key[0], "initialization": key[1], "sensor": key[2],
                                 "path": str(options.output.relative_to(args.output))})
    write_json(destination / "group_index.json", {"stage": args.stage, "groups": groups_index})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("predictions", "reference-predictions", "extrapolation", "calibration", "target-calibration",
                 "gedi-quality", "coverage-period"):
        parser.add_argument(f"--{name}", nargs="+", type=Path, default=[])
    parser.add_argument("--experiment-root", type=Path)
    parser.add_argument("--stage", choices=("transfer", "loro", "all"))
    parser.add_argument("--patch-release-plan", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--retrospective-aoi")
    parser.add_argument("--block-size-m", default=2520, type=float)
    parser.add_argument("--replicates", default=2000, type=int)
    parser.add_argument("--nominal-coverage", default=.9, type=float)
    args = parser.parse_args()
    if not 0 < args.nominal_coverage < 1 or args.block_size_m <= 0 or args.replicates < 100:
        parser.error("Use 0 < coverage < 1, positive block size, and at least 100 replicates.")
    if args.patch_release_plan:
        cases = json.loads(args.patch_release_plan.read_text(encoding="utf-8"))["cases"]
        args.gedi_quality += [Path(row["csv"]) for row in cases]
    if args.experiment_root:
        if not args.stage or args.retrospective_aoi or args.target_calibration:
            parser.error("Automatic experiment groups require --stage and evaluate source-only intervals.")
        stages = ("transfer", "loro") if args.stage == "all" else (args.stage,)
        for stage in stages:
            args.stage = stage
            run_experiment(args)
        if args.coverage_period:
            write_csv(args.output / "input_coverage.csv", audit_input_coverage(args.coverage_period))
        return
    if not args.predictions and not args.coverage_period:
        parser.error("Provide --predictions or --coverage-period, or both.")
    if (args.target_calibration or args.retrospective_aoi) and not args.calibration:
        parser.error("Interval comparison requires --calibration.")
    if args.target_calibration and args.retrospective_aoi:
        parser.error("Choose independent target calibration or retrospective buffering.")
    for paths in (args.extrapolation, args.calibration, args.target_calibration, args.reference_predictions):
        if paths and len(paths) != len(args.predictions):
            parser.error("Prediction groups must contain the same number of fitted seeds.")
    run_analysis(args)


if __name__ == "__main__":
    main()
