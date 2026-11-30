"""RF/XGBoost on the same locked pixels; validation-only model selection."""
from __future__ import annotations

import argparse
import importlib.metadata
import time
from pathlib import Path

import numpy as np

from analysis.shot_metrics import aggregate_shots, write_csv
from common.serialization import jsonl, sha256, write_json
from experiments.scenarios import SCENARIOS


SENSORS = {"s1": [12,13], "s2": list(range(12)), "s1_s2": list(range(14))}


def extract(data: Path, manifest: Path, output: Path) -> None:
    parts = {key: [] for key in ("x", "y", "shot", "component", "split", "region", "coordinates")}
    for row in jsonl(manifest / "patches.jsonl"):
        if not row["valid_pixel_count"]:
            continue
        relative = Path(row["patch_id"])
        directory, name = data / relative.parent, relative.name
        x = np.load(directory / "input" / name, mmap_mode="r")
        y = np.load(directory / "gedi" / name)
        shot = np.load(directory / "shot_number" / name)
        valid = np.load(directory / "input_valid_mask" / name) & np.isfinite(x).all(axis=0) & np.isfinite(y) & (y >= 0) & (y <= 500) & (shot > 0)
        n = int(valid.sum())
        if n != row["valid_pixel_count"]:
            raise ValueError(f"Changed label membership in {relative}.")
        parts["x"].append(x[:,valid].T.copy())
        parts["y"].append(y[valid])
        parts["shot"].append(shot[valid])
        import json
        metadata = json.loads((directory / "metadata" / relative.with_suffix(".json").name).read_text())
        if metadata["crs"]["value"] != "EPSG:32648":
            raise ValueError("Spatial bootstrap requires EPSG:32648 coordinates.")
        rows, cols = np.nonzero(valid)
        a,b,c,d,e,f = metadata["transform"]
        parts["coordinates"].append(np.stack([a*(cols+.5)+b*(rows+.5)+c, d*(cols+.5)+e*(rows+.5)+f], axis=1))
        for key, value in (("component", row["component_id"]), ("split", row["split"]), ("region", row["region"].split("/")[-1])):
            parts[key].append(np.full(n, value))
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, **{key: np.concatenate(values) for key, values in parts.items()})
    write_json(output.with_suffix(".json"), {"base_lock_sha256": sha256(manifest / "manifest.lock.json"), "data": str(data),
                                           "n_pixels": sum(map(len, parts["y"])), "bands": SENSORS})


def fit(cache: Path, source: str, sensor: str, seed: int, regime: str, output: Path, threads: int) -> None:
    import joblib
    from sklearn.ensemble import RandomForestRegressor
    from xgboost import XGBRegressor

    table = dict(np.load(cache))
    train = (table["region"] == source) & (table["split"] == "train")
    val = (table["region"] == source) & (table["split"] == "val")
    indices = SENSORS[sensor]
    x_train, y_train = table["x"][train][:,indices], table["y"][train]
    x_val, y_val = table["x"][val][:,indices], table["y"][val]
    started = time.perf_counter()
    for model_name in ("RF", "XGBoost"):
        candidates, chosen, best = [], None, np.inf
        for value in ((1,5) if model_name == "RF" else (3,6)):
            if model_name == "RF":
                model = RandomForestRegressor(n_estimators=300, min_samples_leaf=value, max_features=1.0,
                                              n_jobs=threads, random_state=seed)
                model.fit(x_train, y_train)
            else:
                model = XGBRegressor(n_estimators=1500, max_depth=value, learning_rate=.05,
                                     min_child_weight=5, subsample=.8, colsample_bytree=1.,
                                     objective="reg:squarederror", tree_method="hist", early_stopping_rounds=50,
                                     eval_metric="rmse", n_jobs=threads, random_state=seed)
                model.fit(x_train, y_train, eval_set=[(x_val,y_val)], verbose=False)
            score = float(np.sqrt(np.mean((model.predict(x_val).astype(float)-y_val)**2)))
            candidates.append({"min_samples_leaf" if model_name == "RF" else "max_depth": value,
                               "validation_pixel_rmse": score,
                               "best_iteration": getattr(model, "best_iteration", None)})
            if score < best:
                best, chosen = score, model
        model_dir = output / regime / f"{source}__{sensor}__seed{seed}__{model_name}"
        model_dir.mkdir(parents=True, exist_ok=False)
        if model_name == "RF":
            joblib.dump(chosen, model_dir / "model.joblib", compress=3)
        else:
            chosen.save_model(model_dir / "model.ubj")
        write_json(model_dir / "training.json", {"source": source, "sensor": sensor, "seed": seed, "regime": regime,
                   "train_pixels": int(train.sum()), "train_shots": len(np.unique(table["shot"][train])),
                   "validation_pixels": int(val.sum()), "selection": "lowest source-validation pixel RMSE; no refit on validation",
                   "candidates": candidates, "chosen_parameters": {k: ("NaN" if isinstance(v, float) and not np.isfinite(v) else v)
                                                                          for k,v in chosen.get_params().items()},
                   "cache_sha256": sha256(cache), "versions": {name: importlib.metadata.version(name) for name in ("numpy", "scikit-learn", "xgboost")}})
        for scenario, (train_source,target) in SCENARIOS.items():
            if train_source != source:
                continue
            keep = (table["region"] == target) & (table["split"] == "test")
            prediction = chosen.predict(table["x"][keep][:,indices]).astype(float)
            rows = aggregate_shots(table["shot"][keep], table["y"][keep], prediction, table["component"][keep], table["coordinates"][keep])
            directory = model_dir / scenario
            directory.mkdir()
            path = directory / "shot_predictions.csv"
            write_csv(path, rows)
            np.savez_compressed(directory / "pixel_predictions.npz", shot=table["shot"][keep], target=table["y"][keep], prediction=prediction)
            write_json(directory / "result.json", {"regime": regime, "model": model_name, "scenario": scenario,
                       "sensor": sensor, "seed": seed, "path": str(path), "n_test_pixels": int(keep.sum()),
                       "n_test_shots": len(rows), "pixel_rmse": float(np.sqrt(np.mean((prediction-table["y"][keep])**2))),
                       "baseline_features": "raw Sentinel values per common valid labeled pixel; no coordinates or GEDI context",
                       "elapsed_seconds": time.perf_counter()-started})
        print(model_name, source, sensor, seed, regime, 'val RMSE', best, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    cache = commands.add_parser("extract")
    cache.add_argument("--data-root", required=True, type=Path)
    cache.add_argument("--base-manifest", required=True, type=Path)
    cache.add_argument("--output", required=True, type=Path)
    train = commands.add_parser("fit")
    train.add_argument("--cache", required=True, type=Path)
    train.add_argument("--source", required=True, choices=("CaMau", "CanGio"))
    train.add_argument("--sensor", required=True, choices=tuple(SENSORS))
    train.add_argument("--seed", required=True, type=int)
    train.add_argument("--regime", required=True, choices=("full", "matched"))
    train.add_argument("--output-dir", required=True, type=Path)
    train.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.command == "extract":
        extract(args.data_root, args.base_manifest, args.output)
    else:
        fit(args.cache, args.source, args.sensor, args.seed, args.regime, args.output_dir, args.threads)
