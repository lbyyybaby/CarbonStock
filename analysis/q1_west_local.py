"""Compare frozen Sumatra and Vietnam fits on the same reserved Sumatra shots."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from itertools import combinations
import math
from pathlib import Path

from analysis.q1_diagnostics import metric_rows, paired_rows, read_table
from analysis.shot_metrics import write_csv
from common.serialization import write_json
from experiments import q1_loro as loro
from experiments.south_vietnam import ARCHES, SEEDS, read
from experiments.q1_transfer import digest


WEST, SOUTH = "west_indonesia", "south_vietnam"
AREAS = loro.DOMAINS[WEST]
FUSION = ("ResNet", "pretrained", "s1_s2")
CONTROLS = {
    "sar_capacity_control": ("ResNetS2x2", "pretrained", "s2"),
    "softcon_initialization": ("ResNet", "random", "s1_s2"),
    "rf_baseline": ("RF", "none", "s1_s2"),
}
RECIPES = (FUSION, *CONTROLS.values())
REPLICATES = 2000
MATCH_FIELDS = ("aoi", "block_id", "period", "pixel_count", "target_agbd", "source_crs")


def recipe_of(spec):
    return spec["model"], spec["init"], spec["sensor"]


def reserve_holdout(west):
    """Lock the earlier calibration role as a point-only, retrospective test."""
    prepared = loro._verify_fit(west)
    selected = {seed: set(read(west / f"selected_p100_seed{seed}.json")) for seed in SEEDS}
    train = selected[SEEDS[0]]
    if any(shots != train for shots in selected.values()):
        raise ValueError("Full-data West fits used different training shots")
    roles = read(west / "validation_roles.json")
    shot_sets = {
        "train": train,
        "tune": {shot for shot, role in roles.items() if role == "tune"},
        "point_test": {shot for shot, role in roles.items() if role == "calibration"},
    }
    reference = {row["shot_number"]: row for row in read(west / "shot_reference.json") if row["domain"] == WEST}
    if any(not shots for shots in shot_sets.values()) or set.union(*shot_sets.values()) != reference.keys():
        raise ValueError("West role sheets do not cover the locked source reference")
    areas, components = {}, {}
    for role, shots in shot_sets.items():
        areas[role] = Counter(reference[shot]["aoi"] for shot in shots)
        components[role] = {reference[shot]["component_id"] for shot in shots}
        if set(areas[role]) != set(AREAS) or "" in components[role]:
            raise ValueError(f"Unexpected Sumatra areas or spatial components in {role}")
    for a, b in combinations(shot_sets, 2):
        if shot_sets[a] & shot_sets[b] or components[a] & components[b]:
            raise ValueError(f"Sumatra roles overlap by shot or spatial component: {a}, {b}")
    return (
        {shot: reference[shot] for shot in sorted(shot_sets["point_test"], key=int)},
        shot_sets["tune"],
        {
            "roles_by_aoi": {role: dict(counts) for role, counts in areas.items()},
            "spatial_components_by_role": {role: len(groups) for role, groups in components.items()},
            "source_fit_manifest_sha256": prepared["base_lock_sha256"],
        },
    )


def match_predictions(paths_by_seed, reference, *, exact):
    predictions = {
        shot: ((row["aoi"], row["component_id"], row["period"]), row["target_agbd"], [])
        for shot, row in reference.items()
    }
    for paths in paths_by_seed:
        seen = set()
        for path in paths:
            for row in read_table(path):
                shot = row["shot_number"]
                expected = reference.get(shot)
                if expected is None and not exact:
                    continue
                if expected is None or shot in seen or any(row[key] != str(expected[key]) for key in MATCH_FIELDS):
                    raise ValueError(f"Prediction roster or pixel support changed for {shot}: {path}")
                value = float(row["prediction_agbd"])
                if not math.isfinite(value):
                    raise ValueError(f"Nonfinite prediction for {shot}: {path}")
                seen.add(shot)
                predictions[shot][2].append(value)
        if seen != reference.keys():
            raise ValueError(f"Prediction files do not cover the same Sumatra holdout: {paths}")
    return predictions


def frozen_inputs(west_root, transfer_root, tune):
    west = west_root / "west_only"
    completed = read(west_root / "results/complete.json")
    local = read(west / "tasks.json")
    if completed["arms"] != ["west_only"] or completed["completed_fits"] != len(local):
        raise ValueError("The single-source West fit panel is not complete")
    if len(local) != len(RECIPES) * len(SEEDS):
        raise ValueError("Expected four Sumatra recipes with three seeds each")
    transfers = {(recipe_of(item["task"]), item["task"]["seed"]): item
                 for item in read(transfer_root / "transfer_models.json")}
    if not (transfer_root / "results/regional_transfer/regional_transfer_complete.json").is_file():
        raise ValueError("The archived zero-shot panel is not complete")
    target_digest = digest(transfer_root / "transfer_target.json")
    paths, receipts = {}, []
    for spec in local:
        recipe, seed = recipe_of(spec), spec["seed"]
        key = recipe, seed
        run = west / "runs" / spec["task_id"]
        fit = read(run / "complete.json")
        evaluation = read(run / "evaluation_complete.json")
        if key in paths or fit["spec"] != spec or fit.get("smoke") or evaluation["spec"] != spec:
            raise ValueError(f"Invalid archived Sumatra fit/assessment: {run}")
        if {row["shot_number"] for row in read_table(run / "validation_shots.csv")} != tune:
            raise ValueError(f"Tuning validation used a different roster: {run}")
        if spec["model"] in ARCHES:
            config = read(run / "config.json")
            if config["calibration_used_for_selection"] is not False or config["test_used_for_selection"] is not False:
                raise ValueError(f"Reserved labels influenced checkpoint selection: {run}")
        archive = transfers[key]
        other = archive["task"]
        west_paths = [run / "calibration_shots.csv"]
        transfer_paths = []
        for aoi in AREAS:
            path = transfer_root / "transfer" / aoi / other["task_id"]
            marker = read(path / "complete.json")
            if (marker["spec"] != other or marker["aoi"] != aoi
                    or marker["target_lock_sha256"] != target_digest
                    or marker["model_sha256"] != archive["model_sha256"]):
                raise ValueError(f"Invalid archived Vietnam prediction: {path}")
            transfer_paths.append(path / "test_shots.csv")
        paths[key] = {WEST: west_paths, SOUTH: transfer_paths}
        receipts.append({
            "recipe": "_".join(recipe), "seed": seed,
            "sources": {
                WEST: {"task": spec, "train_shots": fit["train_shots"],
                       "checkpoint_sha256": fit.get("checkpoint_sha256"),
                       "fit_receipt_sha256": digest(run / "complete.json")},
                SOUTH: {"task": other, "train_shots": read(Path(archive["run"]) / "complete.json")["train_shots"],
                        "checkpoint_sha256": archive["model_sha256"]},
            },
            "prediction_sha256": {str(path): digest(path) for path in [*west_paths, *transfer_paths]},
        })
    if paths.keys() != {(recipe, seed) for recipe in RECIPES for seed in SEEDS}:
        raise ValueError("Paired model/seed matrix is incomplete")
    return paths, receipts


def compare(predictions):
    pair_specs = [("transfer_minus_local", SOUTH, recipe, WEST, recipe) for recipe in RECIPES]
    pair_specs += [(name, source, FUSION, source, recipe)
                   for source in (WEST, SOUTH) for name, recipe in CONTROLS.items()]
    paired = []
    for name, source_a, a, source_b, b in pair_specs:
        first, second = predictions[source_a, a], predictions[source_b, b]
        for lower in (0, 200):
            ids = [shot for shot, (_, truth, _) in first.items() if truth >= lower]
            if not ids:
                continue
            rows = paired_rows({shot: first[shot] for shot in ids}, {shot: second[shot] for shot in ids}, REPLICATES)
            paired.extend({
                "contrast": name, "source_a": source_a, "recipe_a": "_".join(a),
                "source_b": source_b, "recipe_b": "_".join(b), "agbd_range": f"{lower}\u2013500", **row,
            } for row in rows)
    return paired


def evaluate(west_root, transfer_root, output):
    reference, tune, protocol = reserve_holdout(west_root / "west_only")
    paths, receipts = frozen_inputs(west_root, transfer_root, tune)
    predictions, metrics = {}, []
    for source in (WEST, SOUTH):
        for recipe in RECIPES:
            rows = match_predictions([paths[recipe, seed][source] for seed in SEEDS], reference, exact=source == WEST)
            predictions[source, recipe] = rows
            summaries, _ = metric_rows(rows, {}, {}, REPLICATES)
            metrics.extend({"source": source, "recipe": "_".join(recipe), **row} for row in summaries)

    output.mkdir(parents=True, exist_ok=True)
    roster = [{"shot_number": shot, **{field: row[field] for field in (*MATCH_FIELDS, "component_id")}}
              for shot, row in reference.items()]
    write_csv(output / "holdout_shots.csv", roster)
    write_csv(output / "metrics.csv", metrics)
    write_csv(output / "paired_rmse.csv", compare(predictions))
    write_json(output / "protocol.json", {
        **protocol, "west_run": str(west_root), "transfer_run": str(transfer_root),
        "design": ("Retrospective point assessment on the fixed Sumatra calibration-role split. "
                   "Test components are disjoint from fitting and tuning. Input normalization uses only training patches. "
                   "Predictions were archived after checkpoint selection."),
        "pairing": "Exact shot number, area, acquisition period, spatial block, GEDI target and common-input pixel count",
        "bootstrap": "Paired resampling of native 2.52 km spatial components (connected across repeat shots), conditional on three fitted seeds",
        "uses_calibrated_intervals": False, "replicates": REPLICATES, "models": receipts,
        "analysis_sha256": digest(Path(__file__)),
    })
    files = ("protocol.json", "holdout_shots.csv", "metrics.csv", "paired_rmse.csv")
    write_json(output / "complete.json", {
        "test_shots": len(reference), "paired_seed_fits": len(paths),
        "sha256": {name: digest(output / name) for name in files},
    })
    print(f"Scored {len(reference):,} matched Sumatra shots for {len(paths)} paired fits", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--west-run", type=Path, required=True)
    parser.add_argument("--transfer-run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    evaluate(args.west_run.resolve(), args.transfer_run.resolve(), args.output.resolve())


if __name__ == "__main__":
    main()
