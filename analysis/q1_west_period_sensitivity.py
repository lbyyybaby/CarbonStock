"""Re-score archived SAR contrasts after excluding the sparsely covered Sumatra B period."""
from __future__ import annotations

import argparse
from pathlib import Path

from analysis.q1_diagnostics import paired_rows, read_predictions, read_table
from analysis.q1_regional_transfer import REPLICATES, TARGETS, pooled_shots
from analysis.shot_metrics import write_csv
from common.serialization import write_json
from experiments.q1_transfer import digest
from experiments.south_vietnam import SEEDS, read


AREA, PERIOD = "Sumatra155", "2022_2023"
FUSION = "ResNet_pretrained_s1_s2"
CONTROL = "ResNetS2x2_pretrained_s2"


def matched_only(predictions, roster):
    matched = {}
    for shot, row in roster.items():
        position, target, estimates = predictions[shot]
        if (position, target) != ((row["aoi"], row["block_id"], row["period"]), float(row["target_agbd"])):
            raise ValueError(f"Prediction differs from the frozen matched test at shot {shot}")
        matched[shot] = ((row["aoi"], row["component_id"], row["period"]), target, estimates)
    return matched


def scores(fusion, control, cohort):
    original = paired_rows(fusion, control, REPLICATES)
    excluded = {shot for shot, ((aoi, _, periods), _, _) in fusion.items()
                if aoi == AREA and PERIOD in periods.split(",")}
    remaining = paired_rows({s: v for s, v in fusion.items() if s not in excluded},
                            {s: v for s, v in control.items() if s not in excluded}, REPLICATES)
    result = [{"cohort": cohort, "selection": selection, **row}
              for selection, rows in (("original", original), ("exclude_period", remaining)) for row in rows]
    return result, {
        "original_shots": len(fusion),
        "excluded_shots": len(excluded),
        "excluded_shots_in_multiple_periods": sum("," in fusion[s][0][2] for s in excluded),
    }


def verify_original(rows, matched_path, full_path):
    expected = {(f"matched_{r['source_a']}", r["aoi"]): r for r in read_table(matched_path)
                if r["contrast"] == "sar_capacity_control" and r["agbd_range"] == "0\u2013500"}
    expected["full_south_vietnam", "all"] = next(
        r for r in read_table(full_path)
        if (r["domain"], r["model_a"], r["model_b"]) == ("west_indonesia", FUSION, CONTROL)
    )
    for r in rows:
        key = r["cohort"], r["aoi"]
        if r["selection"] == "original" and key in expected:
            fields = ("n_shots", "n_clusters", "rmse_delta_a_minus_b", "ci_low", "ci_high")
            if any(abs(float(r[f]) - float(expected[key][f])) > 1e-8 for f in fields):
                raise ValueError(f"Archived original contrast did not reproduce: {key}")


def evaluate(baseline, output):
    results = baseline / "results"
    for name, expected in read(results / "complete.json")["sha256"].items():
        if digest(results / name) != expected:
            raise ValueError(f"Modified archived baseline output: {name}")
    protocol = read(results / "protocol.json")
    roster = {row["shot_number"]: row for row in read_table(results / "holdout_shots.csv")}
    transfer = Path(protocol["transfer_run"])
    west = Path(protocol["west_run"]) / "west_only"
    data = {cohort: {} for cohort in ("matched_west_indonesia", "matched_south_vietnam", "full_south_vietnam")}
    for recipe in (FUSION, CONTROL):
        runs = {r["seed"]: r for r in protocol["models"] if r["recipe"] == recipe}
        if runs.keys() != set(SEEDS):
            raise ValueError(f"Missing frozen seed for {recipe}")
        for run in runs.values():
            if any(digest(Path(path)) != expected for path, expected in run["prediction_sha256"].items()):
                raise ValueError(f"Modified source predictions for {recipe}")
        ids = [runs[s]["sources"]["south_vietnam"]["task"]["task_id"] for s in SEEDS]
        full = pooled_shots(transfer, TARGETS["west_indonesia"], ids, "test_shots.csv")
        paths = [west / "runs" / runs[s]["sources"]["west_indonesia"]["task"]["task_id"] / "calibration_shots.csv"
                 for s in SEEDS]
        local = read_predictions(paths)
        if local.keys() != roster.keys():
            raise ValueError("Local predictions do not cover the exact archived holdout")
        data["matched_west_indonesia"][recipe] = matched_only(local, roster)
        data["matched_south_vietnam"][recipe] = matched_only(full, roster)
        data["full_south_vietnam"][recipe] = full

    rows, counts = [], {}
    for cohort, records in data.items():
        comparisons, counts[cohort] = scores(records[FUSION], records[CONTROL], cohort)
        rows.extend(comparisons)
    verify_original(rows, results / "paired_rmse.csv",
                    transfer / "results/regional_transfer/regional_transfer_paired_rmse.csv")
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "paired_rmse.csv", rows)
    write_json(output / "complete.json", {
        "baseline": str(baseline), "analysis_sha256": digest(Path(__file__)),
        "excluded_aoi": AREA, "excluded_period": PERIOD,
        "exclusion_unit": "whole GEDI shot with any archived occurrence in that AOI and period",
        "cohort_counts": counts, "bootstrap_replicates": REPLICATES,
        "paired_rmse_sha256": digest(output / "paired_rmse.csv"),
    })
    print(f"Reproduced archived contrasts and computed {len(rows)} CPU sensitivity results.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    evaluate(arguments.baseline.resolve(), arguments.output.resolve())
