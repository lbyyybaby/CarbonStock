"""Equal-weight GEDI-shot metrics and paired shot/spatial-block bootstrap."""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from common.serialization import jsonl, sha256, write_json


METRICS = ("rmse", "mae", "r2", "bias")
BIN_EDGES = (0, 30, 100, 200, np.inf)


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if rows:
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def aggregate_shots(shots, target, prediction, components, coordinates=None) -> list[dict]:
    """One mean target/prediction per exact shot, including repeated periods."""
    shots = np.asarray(shots)
    target, prediction = np.asarray(target, dtype=float), np.asarray(prediction, dtype=float)
    components = np.asarray(components)
    if coordinates is not None:
        coordinates = np.asarray(coordinates, dtype=float)
        if coordinates.shape != (len(shots),2) or not np.isfinite(coordinates).all():
            raise ValueError("Shot coordinates must be aligned finite EPSG:32648 pixel centres.")
    if shots.dtype.kind not in "iu" or shots.dtype.itemsize != 8 or np.any(shots <= 0):
        raise ValueError("GEDI IDs must be positive exact int64/uint64 values.")
    if not (shots.shape == target.shape == prediction.shape == components.shape) or not np.isfinite(target).all() or not np.isfinite(prediction).all():
        raise ValueError("Unaligned or nonfinite prediction arrays.")
    unique, inverse, counts = np.unique(shots, return_inverse=True, return_counts=True)
    truth = np.bincount(inverse, weights=target) / counts
    predicted = np.bincount(inverse, weights=prediction) / counts
    result = []
    order = np.argsort(inverse, kind="stable")
    offset = 0
    for index, shot in enumerate(unique):
        indices = order[offset:offset + counts[index]]
        offset += counts[index]
        groups = np.unique(components[indices])
        if len(groups) != 1:
            raise ValueError(f"Shot {shot} crosses connected-block clusters.")
        centre = coordinates[indices].mean(axis=0) if coordinates is not None else None
        block = f"x{int(np.floor(centre[0]/2520)):+d}|y{int(np.floor(centre[1]/2520)):+d}" if centre is not None else str(groups[0])
        result.append({"shot_number": str(int(shot)), "component_id": str(groups[0]), "block_id": block,
                       "target_agbd": float(truth[index]), "prediction_agbd": float(predicted[index]),
                       "pixel_count": int(counts[index]),
                       "target_range": float(np.ptp(target[indices]))})
    return result


def checkpoint_shots(run: Path, base: Path) -> list[dict]:
    summary = json.loads((run / "data_summary.json").read_text())
    data = Path(summary["config"]["dataset"]["data_root"])
    assignments = {row["patch_id"]: row for row in jsonl(base / "patches.jsonl")}
    cache, ids, target, predicted, components, coordinates = {}, [], [], [], [], []
    with (run / "evaluation-test" / "predictions.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            if row["split"] != "test":
                continue
            patch = row["saved_patch_id"]
            if patch not in cache:
                relative = Path(patch)
                directory, name = data / relative.parent, relative.name
                cache[patch] = (np.load(directory / "shot_number" / name), np.load(directory / "gedi" / name),
                                np.load(directory / "input_valid_mask" / name))
            shot, y, valid = cache[patch]
            index = int(row["patch_row"]), int(row["patch_col"])
            truth = float(row["target_agbd"])
            if not valid[index] or not np.isclose(y[index], truth, rtol=1e-7, atol=1e-6):
                raise ValueError(f"Prediction no longer matches the locked target: {patch}, {index}.")
            ids.append(shot[index])
            target.append(truth)
            predicted.append(float(row["prediction_agbd"]))
            components.append(assignments[patch]["component_id"])
            if row["source_crs"] != "EPSG:32648":
                raise ValueError("Spatial bootstrap requires EPSG:32648 coordinates.")
            coordinates.append((float(row["source_x"]), float(row["source_y"])))
    records = aggregate_shots(np.asarray(ids, dtype=np.int64), target, predicted, components, coordinates)
    experiment = summary["config"]["experiment"]
    region = f"VietNam/{experiment['target_region']}"
    expected = {r["shot_number"]: r["valid_pixel_count"] for r in jsonl(base / "all_shots.jsonl") if r["split"] == "test" and r["region"] == region}
    actual = {r["shot_number"]: r["pixel_count"] for r in records}
    if actual != expected:
        raise ValueError("Checkpoint evaluation does not cover the exact locked test shots/pixels.")
    return records


def _statistics(y, prediction, group_ids):
    y = np.asarray(y, dtype=float)
    p = np.asarray(prediction, dtype=float)
    if p.ndim == 1:
        p = p[:, None]
    if y.ndim != 1 or p.shape[0] != len(y) or not len(y) or not np.isfinite(p).all() or not np.isfinite(y).all():
        raise ValueError("Metrics require finite predictions on a nonempty aligned test set.")
    _, inverse = np.unique(np.asarray(group_ids), return_inverse=True)
    values = [np.ones_like(y), y, y*y]
    for column in p.T:
        error = column-y
        values.extend((error, np.abs(error), error*error))
    return np.stack([np.bincount(inverse, weights=value) for value in values], axis=1), p.shape[1]


def _scores(sums, seeds):
    n, sy, sy2 = sums[:, 0], sums[:, 1], sums[:, 2]
    denominator = sy2-sy*sy/n
    scores = np.empty((len(sums), seeds, 4))
    for seed in range(seeds):
        error, absolute, squared = sums[:, 3+seed*3:6+seed*3].T
        scores[:, seed, 0] = np.sqrt(np.maximum(squared/n, 0))
        scores[:, seed, 1] = absolute/n
        scores[:, seed, 2] = np.divide(squared, denominator, out=np.full_like(n, np.nan), where=denominator > 1e-9)
        scores[:, seed, 2] = 1-scores[:, seed, 2]
        scores[:, seed, 3] = error/n
    return scores


def bootstrap_scores(y, prediction, groups, replicates=2000, seed=20261125):
    if replicates < 100:
        raise ValueError("Use at least 100 bootstrap replicates.")
    statistics, seeds = _statistics(y, prediction, groups)
    point = _scores(statistics.sum(axis=0, keepdims=True), seeds)[0]
    if len(statistics) < 2:
        return point, None, len(statistics)
    rng = np.random.default_rng(seed)
    draws = []
    for start in range(0, replicates, 100):
        counts = rng.multinomial(len(statistics), np.full(len(statistics), 1/len(statistics)), size=min(100, replicates-start))
        draws.append(_scores(counts @ statistics, seeds))
    return point, np.concatenate(draws), len(statistics)


def metric_summary(y, prediction, groups, replicates=2000, seed=20261125) -> dict:
    point, samples, count = bootstrap_scores(y, prediction, groups, replicates, seed)
    result = {"n_shots": len(y), "n_clusters": count, "seed_count": len(point),
              "bootstrap_replicates": replicates, "bootstrap_seed": seed,
              "ci_scope": "test sampling, conditional on the fitted seeds; percentile 95%"}
    for index, metric in enumerate(METRICS):
        values = point[:, index]
        result[f"{metric}_mean"] = float(values.mean()) if np.isfinite(values).all() else None
        result[f"{metric}_sd"] = float(values.std(ddof=1)) if len(values) > 1 and np.isfinite(values).all() else None
        means = samples[:, :, index].mean(axis=1) if samples is not None else np.array([])
        finite = means[np.isfinite(means)]
        result[f"{metric}_ci_low"], result[f"{metric}_ci_high"] = (
            map(float, np.quantile(finite, [.025, .975])) if len(finite) else (None, None))
        result[f"{metric}_valid_replicates"] = len(finite)
    return result


def paired_difference(y, prediction_a, prediction_b, groups, replicates=2000) -> dict:
    a, b = np.asarray(prediction_a), np.asarray(prediction_b)
    if a.ndim == 1:
        a = a[:, None]
    if b.ndim == 1:
        b = b[:, None]
    if a.shape != b.shape:
        raise ValueError("Paired comparisons must use identical seed and shot membership.")
    point, samples, count = bootstrap_scores(y, np.concatenate([a,b], axis=1), groups, replicates)
    size = a.shape[1]
    difference = float(point[:size, 0].mean()-point[size:, 0].mean())
    draws = samples[:, :size, 0].mean(axis=1)-samples[:, size:, 0].mean(axis=1) if samples is not None else None
    lower, upper = map(float, np.quantile(draws, [.025,.975])) if draws is not None else (None,None)
    return {"rmse_delta_a_minus_b": difference, "ci_low": lower, "ci_high": upper,
            "n_shots": len(y), "n_clusters": count, "bootstrap_replicates": replicates}


def collect(runs: Path, baseline: Path | None, full_base: Path) -> list[dict]:
    records = []
    for path in sorted(runs.rglob("data_summary.json")):
        config = json.loads(path.read_text())["config"]
        experiment = config.get("experiment", {})
        if experiment.get("phase") != "full":
            continue
        shot_path = path.parent / "evaluation-test" / "shot_predictions.csv"
        rows = checkpoint_shots(path.parent, full_base)
        write_csv(shot_path, rows)
        model = {"depth_anything": "ViT", "unet": "UNet"}[config["model"]["architecture"]]
        records.append({"regime": experiment.get("data_regime", "full"), "model": model,
                        "scenario": experiment["scenario"], "sensor": experiment["sensor_mode"],
                        "seed": int(experiment["seed"]), "path": str(shot_path)})
    for path in sorted(baseline.rglob("result.json")) if baseline is not None else []:
        result = json.loads(path.read_text())
        records.append({k: result[k] for k in ("regime", "model", "scenario", "sensor", "seed", "path")})
    return records


def summarize_records(records, output: Path, replicates: int) -> None:
    groups = defaultdict(list)
    for record in records:
        key = tuple(record[k] for k in ("regime", "model", "scenario", "sensor"))
        groups[key].append(record)
    summaries, per_seed, tables = [], [], {}
    for key, members in sorted(groups.items()):
        members.sort(key=lambda row: row["seed"])
        if [r["seed"] for r in members] != [42,43,44]:
            raise ValueError(f"Missing/duplicate seeds for {key}.")
        loaded = []
        for member in members:
            with Path(member["path"]).open(newline="") as stream:
                loaded.append(sorted(csv.DictReader(stream), key=lambda row: int(row["shot_number"])))
        ids = [r["shot_number"] for r in loaded[0]]
        y = np.array([float(r["target_agbd"]) for r in loaded[0]])
        components = np.array([r["block_id"] for r in loaded[0]])
        for rows in loaded:
            if ids != [r["shot_number"] for r in rows] or not np.array_equal(y, [float(r["target_agbd"]) for r in rows]) or not np.array_equal(components, [r["block_id"] for r in rows]):
                raise ValueError(f"Seed test observations changed: {key}.")
        predictions = np.array([[float(row["prediction_agbd"]) for row in rows] for rows in loaded]).T
        tables[key] = (ids, y, predictions, components)
        tags = dict(zip(("regime", "model", "scenario", "sensor"), key))
        for column, member in enumerate(members):
            point, _ = _statistics(y, predictions[:, column], ids)
            scores = _scores(point.sum(axis=0, keepdims=True), 1)[0,0]
            per_seed.append({**tags, "seed": member["seed"], "n_shots": len(y), **dict(zip(METRICS, map(float, scores)))})
        bins = [("all", np.ones(len(y), dtype=bool))] + [
            (f"[{lower}, {upper})", (y >= lower) & (y < upper)) for lower,upper in zip(BIN_EDGES[:-1], BIN_EDGES[1:])]
        for label, keep in bins:
            if not keep.any():
                continue
            for unit, clusters in (("shot", np.asarray(ids)), ("block", components)):
                summaries.append({**tags, "agbd_bin": label, "bootstrap_unit": unit,
                                  **metric_summary(y[keep], predictions[keep], clusters[keep], replicates)})
    # A target test must be identical across every model, sensor and data regime.
    targets = {}
    for key, (ids,y,p,c) in tables.items():
        target = "CaMau" if key[2] in ("within_camau", "transfer_cangio_to_camau") else "CanGio"
        signature = (ids, y.tolist(), c.tolist())
        if target in targets and targets[target] != signature:
            raise ValueError("Fixed test membership changed across models/sensors/regimes.")
        targets[target] = signature
    comparisons = []
    def compare(a, b, kind):
        if a not in tables or b not in tables:
            return
        ids,y,p,c = tables[a]
        ids_b,y_b,p_b,c_b = tables[b]
        if ids != ids_b or not np.array_equal(y,y_b) or not np.array_equal(c,c_b):
            raise ValueError("Paired comparison has different test observations.")
        for unit, clusters in (("shot", ids), ("block", c)):
            comparisons.append({"comparison": kind, "a": "/".join(a), "b": "/".join(b), "bootstrap_unit": unit,
                                **paired_difference(y,p,p_b,clusters,replicates)})
    for key in tables:
        regime, model, scenario, sensor = key
        if regime == "full" and model != "ViT":
            compare(key, (regime,"ViT",scenario,sensor), "baseline_vs_vit")
        if regime == "full" and model == "UNet":
            for baseline in ("RF", "XGBoost"):
                compare(key, (regime,baseline,scenario,sensor), "unet_vs_baseline")
            if scenario.startswith("transfer"):
                within = "within_cangio" if scenario.endswith("cangio") else "within_camau"
                compare(key, (regime,model,within,sensor), "full_transfer_minus_within")
        if regime == "matched":
            compare(key, ("full",model,scenario,sensor), "matched_minus_full")
            if scenario.startswith("transfer"):
                within = "within_cangio" if scenario.endswith("cangio") else "within_camau"
                compare(key, (regime,model,within,sensor), "matched_transfer_minus_within")
        if model in {"ViT", "UNet"} and regime == "full" and sensor != "s2":
            compare(key, (regime,model,scenario,"s2"), "sensor_minus_s2")
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "shot_metrics.csv", summaries)
    write_csv(output / "seed_metrics.csv", per_seed)
    write_csv(output / "paired_comparisons.csv", comparisons)
    write_json(output / "results.json", {"groups": summaries, "seed_metrics": per_seed, "paired_comparisons": comparisons,
                                         "protocol": {"replicates": replicates, "block": "2520 m EPSG:32648 block of each unique shot's mean valid pixel centre; shot never split",
                                                      "shot": "one mean target and prediction per exact GEDI ID, all pixels/periods pooled",
                                                      "ci": "percentile 95% for the mean metric over fitted seeds, paired resampling across seeds/models",
                                                      "seed_variation": "sample SD across seeds, reported separately from test-sampling CI"}})
    print(f"Summarized {len(records)} runs into {len(groups)} groups.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-root", required=True, type=Path)
    parser.add_argument("--baseline-root", type=Path)
    parser.add_argument("--reference-index", type=Path, help="Reuse checksummed shot predictions from an earlier run_index.json.")
    parser.add_argument("--expected-evaluations", type=int, default=216)
    parser.add_argument("--base-manifest", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--replicates", type=int, default=2000)
    args = parser.parse_args()
    records = collect(args.runs_root, args.baseline_root, args.base_manifest)
    if args.reference_index:
        for record in json.loads(args.reference_index.read_text()):
            path = Path(record["source"])
            if sha256(path) != record["sha256"]:
                raise ValueError(f"Reference predictions changed: {path}.")
            records.append({**{k:record[k] for k in ("regime", "model", "scenario", "sensor", "seed")}, "path":str(path)})
    if len(records) != args.expected_evaluations:
        raise ValueError(f"Expected {args.expected_evaluations} evaluations, found {len(records)}.")
    summarize_records(records, args.output_dir, args.replicates)
