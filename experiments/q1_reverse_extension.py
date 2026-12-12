"""Evaluate existing Western Indonesia fits on the fixed Vietnam test set."""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from analysis.shot_metrics import write_csv
from common.serialization import write_json
from experiments import q1_loro as loro
from experiments import q1_transfer as transfer
from experiments import south_vietnam as base


def predict(root, index):
    plan = base.read(root / "plan.json")
    entry = plan["entries"][index]
    spec = entry["task"]
    output = root / "reverse" / spec["task_id"]
    output.mkdir(parents=True, exist_ok=True)
    if (output / "complete.json").is_file():
        marker = base.read(output / "complete.json")
        assert marker["prediction_sha256"] == transfer.digest(output / "test_shots.csv")
        return
    target = Path(plan["target"])
    for name, expected in plan["target_sha256"].items():
        if transfer.digest(target / name) != expected:
            raise ValueError(f"Changed fixed evaluation asset: {name}")
    pairs, table, reference = loro._load_pack(target)
    assert len(reference) == 3209
    assert dict(Counter(row["aoi"] for row in reference.values())) == {"CaMau": 2597, "CanGio": 612}
    run = Path(entry["run"])
    model, stats = loro._load_model(run, spec)
    if stats is not None:
        import torch

        torch.set_num_threads(4)
        torch.set_float32_matmul_precision("medium")
        dataset = loro.shot_dataset(pairs, stats["normalization_mean"], stats["normalization_std"],
                                    stats["selected_band_indices"], reference)
        rows = base.predict_deep(model, dataset, reference, reference, "cuda")
    else:
        values = model.predict(table["x"][:, base.SENSORS[spec["sensor"]]])
        rows = base.aggregate_predictions(table["shot"], table["y"], values, reference, reference)
    assert {row["shot_number"] for row in rows} == reference.keys()
    write_csv(output / "test_shots.csv", rows)
    fitted = base.read(run / "complete.json")
    checkpoint = Path(fitted["checkpoint"]) if stats is not None else run / "model.joblib"
    write_json(output / "complete.json", {"task": spec, "run": str(run), "n_shots": len(rows),
               "checkpoint": str(checkpoint), "checkpoint_sha256": transfer.digest(checkpoint),
               "prediction_sha256": transfer.digest(output / "test_shots.csv")})
    print("REVERSE_COMPLETE", spec["task_id"], len(rows), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("predict",))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--index", type=int, required=True)
    args = parser.parse_args()
    predict(args.root, args.index)
