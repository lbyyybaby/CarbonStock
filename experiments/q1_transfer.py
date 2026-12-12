"""Locked Vietnam-only controls and zero-shot Indonesia evaluation."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
from pathlib import Path

import numpy as np

from analysis.shot_metrics import write_csv
from common.serialization import write_json
from experiments import south_vietnam as south


INDONESIA = ("east_indonesia", "west_indonesia")
AOIS = ("Bintuni", "Sumatra122", "Sumatra155")
SOURCE_MODELS = (
    ("RF", "none", "s1_s2"),
    ("XGBoost", "none", "s1_s2"),
    ("ResNet", "random", "s1_s2"),
    ("ResNet", "pretrained", "s1_s2"),
    ("ResNet", "pretrained", "s2"),
)
ASSETS = ("inventory.json", "normalization.json", "pixels.npz", "prepared.json",
          "shot_reference.json", "validation_roles.json",
          *(f"selected_p100_seed{seed}.json" for seed in south.SEEDS))


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def source_plan(root, source):
    """Freeze source recipes and data before target predictions are accessible."""
    source = source.resolve()
    south_root = root / "south_control"
    south_root.mkdir(parents=True, exist_ok=True)
    output = root / "transfer_plan.json"
    if output.is_file():
        if str(source) != south.read(output)["source"]:
            raise ValueError("Existing transfer plan was frozen against another source")
        return south.read(output)
    data_lock = south.read(source / "data_lock.json")["sha256"]
    for name in ASSETS:
        src = source / name
        if digest(src) != data_lock[name]:
            raise ValueError(f"Locked Vietnam input changed: {name}")
        dest = south_root / name
        if not dest.is_symlink():
            dest.symlink_to(src)
        if dest.resolve() != src.resolve():
            raise ValueError(f"Unexpected existing source link: {dest}")
    plan_lock = south.read(source / "plan_lock.json")
    if digest(source / "tasks.json") != plan_lock["tasks.json"]:
        raise ValueError("Vietnam task plan changed")
    for row in south.read(source / "inventory.json"):
        for key in ("sentinel_path", "gedi_path", "input_valid_mask_path", "metadata_path"):
            if not Path(row[key]).is_file():
                raise FileNotFoundError(row[key])
    tasks = [spec for spec in south.read(source / "tasks.json")
             if spec["fraction"] == 1.0 and spec["encoder_mode"] == "full"
             and (spec["model"], spec["init"], spec["sensor"]) in SOURCE_MODELS]
    expected = {(*config, seed) for config in SOURCE_MODELS for seed in south.SEEDS}
    actual = {(r["model"], r["init"], r["sensor"], r["seed"]) for r in tasks}
    if len(tasks) != len(expected) or actual != expected:
        raise ValueError("Frozen Vietnam panel does not have every planned model and seed")
    existing = [model_receipt(source, spec) for spec in tasks]
    lr = {r["lr"] for r in tasks if (r["model"], r["init"], r["sensor"]) == ("ResNet", "pretrained", "s1_s2")}
    if len(lr) != 1:
        raise ValueError("Capacity control requires the same fixed SoftCon fusion LR")
    new = [south.task("ResNetS2x2", "s2", seed, init="pretrained", lr=next(iter(lr)),
                      save_weights_only=True) for seed in south.SEEDS]
    write_json(south_root / "tasks.json", new)
    plan = {
        "source": str(source), "capacity_control": new, "existing_models": existing,
        "south_tasks_sha256": digest(south_root / "tasks.json"),
        "source_plan_sha256": digest(source / "plan_lock.json"),
        "source_manifest_hash": south.read(source / "prepared.json")["base_lock_sha256"],
        "primary_contrast": "SoftCon S1+S2 minus SoftCon two independent S2 encoders",
        "endpoint": "AOI equal-shot RMSE, block-paired differences; common valid input and 0–500 Mg/ha",
    }
    write_json(output, plan)
    return plan


def model_receipt(root, spec):
    run = root / "runs" / spec["task_id"]
    info = south.read(run / "complete.json")
    if info["spec"] != spec or info.get("smoke"):
        raise ValueError(f"Wrong source fit: {run}")
    locked = run / "artifact_lock.json"
    if locked.is_file():
        lock = south.read(locked)
        for name, expected in lock["sha256"].items():
            if digest(run / name) != expected:
                raise ValueError(f"Source artifact failed its integrity lock: {run / name}")
    model = Path(info["checkpoint"]) if "checkpoint" in info else run / "model.joblib"
    model_hash = digest(model)
    if info.get("checkpoint_sha256", model_hash) != model_hash:
        raise ValueError(f"Checkpoint changed: {model}")
    inputs = {"complete.json": digest(run / "complete.json")}
    for name in ("config.json", "training_statistics.json"):
        if (run / name).is_file():
            inputs[name] = digest(run / name)
    return {"task": spec, "run": str(run), "model": str(model), "model_sha256": model_hash, "inputs": inputs}


def lock_models(root):
    plan = south.read(root / "transfer_plan.json")
    control = root / "south_control"
    if digest(control / "tasks.json") != plan["south_tasks_sha256"]:
        raise ValueError("Capacity-control tasks changed")
    entries = plan["existing_models"] + [model_receipt(control, spec) for spec in plan["capacity_control"]]
    if len(entries) != 18:
        raise ValueError("Expected precisely 18 source models")
    write_json(root / "transfer_models.json", entries)


def pair_json(pair):
    return {key: str(value) if isinstance(value, Path) else value for key, value in asdict(pair).items()}


def prepare_target(root, data, source):
    from experiments.q1_loro import evaluation_assets, scan_panel

    release = data.resolve().parent
    if not (release / "PATCH_RELEASE_COMPLETE").is_file():
        raise ValueError(f"Unverified patch release: {release}")
    previous = root / "transfer_target.json"
    if previous.is_file():
        if south.read(previous)["patch_release_sha256"] != digest(release / "completion.json"):
            raise ValueError("Patch release changed since the test lock")
        return
    expected_source = {str(row["shot_number"]) for row in south.read(source / "shot_reference.json")}
    completed = south.read(release / "completion.json")
    audit_counts = {(row["aoi"], row["period"]): row["eligible_unique_shots"] for row in completed["periods"]}
    panel = scan_panel(data, domains=INDONESIA)
    result = {}
    seen = set()
    for aoi in AOIS:
        folder = root / "transfer_targets" / aoi
        folder.mkdir(parents=True, exist_ok=True)
        patches = [patch for patch in panel if patch.aoi.rsplit("/", 1)[-1] == aoi]
        for name, minimum, maximum in (("test", 0., 500.), ("extrapolation", 500., None)):
            pairs, table, reference = evaluation_assets(
                patches, minimum=minimum, maximum=maximum, lower_inclusive=name == "test",
            )
            if set(reference) & (expected_source | seen):
                raise ValueError("Test shots overlap source, another AOI, or another AGBD stratum")
            seen.update(reference)
            if not reference:
                raise ValueError(f"Empty evaluation stratum: {aoi}/{name}")
            if name == "test":
                for period in {patch.period for patch in patches}:
                    ids = {str(int(shot)) for patch in patches if patch.period == period
                           for shot in patch.shots[patch.y <= 500.]}
                    if len(ids) != audit_counts[aoi, period]:
                        raise ValueError(f"Patch audit and evaluation disagree for {aoi}/{period}")
            write_json(folder / f"{name}_pairs.json", [pair_json(pair) for pair in pairs])
            write_json(folder / f"{name}_reference.json", reference)
            np.savez(folder / f"{name}_pixels.npz", x=table["x"], y=table["y"], shot=table["shot"])
            result[f"{aoi}/{name}"] = {
                "shots": len(reference), "patches": len(pairs),
                "sha256": {f.name: digest(f) for f in folder.glob(f"{name}_*") if f.is_file()},
            }
    write_json(previous, {"patch_release_sha256": digest(release / "completion.json"),
                          "source_reference_sha256": digest(source / "shot_reference.json"), "sets": result})


def predict_one(root, index, *, existing=False):
    from dataset.sentinel_gedi import PatchPair
    from experiments.q1_loro import shot_dataset

    lock_name = "transfer_plan.json" if existing else "transfer_models.json"
    lock_path = root / lock_name
    lock = south.read(lock_path)
    entry = (lock["existing_models"] if existing else lock)[index]
    spec = entry["task"]
    run = Path(entry["run"])
    model_path = Path(entry["model"])
    if digest(model_path) != entry["model_sha256"]:
        raise ValueError(f"Source model changed: {model_path}")
    for file, expected in entry["inputs"].items():
        if digest(run / file) != expected:
            raise ValueError(f"Source model input changed: {run / file}")
    target_lock = south.read(root / "transfer_target.json")
    if spec["model"] in south.ARCHES:
        import torch
        from lightning_model import DepthAnythingV2Module

        device = "cuda"
        torch.set_num_threads(4)
        torch.set_float32_matmul_precision("medium")
        config = south.read(run / "config.json")
        stats = south.read(run / "training_statistics.json")
        if stats != config["statistics"] or stats["selected_band_indices"] != south.SENSORS[spec["sensor"]]:
            raise ValueError(f"Source preprocessing changed: {run}")
        model = DepthAnythingV2Module(**{**config["model_kwargs"], "pretrained": False})
        state = torch.load(model_path, map_location="cpu", weights_only=True)
        model.load_state_dict(state["state_dict"], strict=True)
        del state
    else:
        import joblib

        model = joblib.load(model_path)
    for aoi in AOIS:
        data = root / "transfer_targets" / aoi
        output = root / "transfer" / aoi / spec["task_id"]
        output.mkdir(parents=True, exist_ok=True)
        marker = output / "complete.json"
        if marker.is_file():
            if south.read(marker)["model_sha256"] != entry["model_sha256"]:
                raise ValueError(f"Different checkpoint already evaluated: {output}")
            continue
        results = {}
        for name, maximum in (("test", 500.), ("extrapolation", None)):
            for file, expected in target_lock["sets"][f"{aoi}/{name}"]["sha256"].items():
                if digest(data / file) != expected:
                    raise ValueError(f"Test lock failed for {data / file}")
            reference = south.read(data / f"{name}_reference.json")
            if spec["model"] in south.ARCHES:
                pairs = []
                for row in south.read(data / f"{name}_pairs.json"):
                    for key in ("sentinel_path", "gedi_path", "input_valid_mask_path", "metadata_path"):
                        row[key] = Path(row[key])
                    row["bounds"] = tuple(row["bounds"])
                    pairs.append(PatchPair(**row))
                dataset = shot_dataset(
                    pairs, stats["normalization_mean"], stats["normalization_std"],
                    stats["selected_band_indices"], set(reference), maximum=maximum,
                    minimum=500. if name == "extrapolation" else None,
                )
                rows = south.predict_deep(model, dataset, reference, set(reference), device)
            else:
                with np.load(data / f"{name}_pixels.npz", allow_pickle=False) as table:
                    values = model.predict(table["x"][:, south.SENSORS[spec["sensor"]]])
                    rows = south.aggregate_predictions(table["shot"], table["y"], values, reference, set(reference))
            filename = "test_shots.csv" if name == "test" else "test_high_extrapolation_shots.csv"
            write_csv(output / filename, rows)
            results[name] = south.scores(rows)
        calibration = output / "calibration_shots.csv"
        if (run / "calibration_shots.csv").is_file() and not calibration.is_symlink():
            calibration.symlink_to(run / "calibration_shots.csv")
        write_json(marker, {"spec": spec, "model_sha256": entry["model_sha256"], "aoi": aoi,
                            "target_lock_sha256": digest(root / "transfer_target.json"), "metrics": results})
        print(f"TRANSFER_COMPLETE {aoi} {spec['task_id']}", flush=True)


def summarize(root):
    entries = south.read(root / "transfer_models.json")
    rows = []
    target_digest = digest(root / "transfer_target.json")
    for aoi in AOIS:
        for entry in entries:
            spec = entry["task"]
            directory = root / "transfer" / aoi / spec["task_id"]
            result = south.read(directory / "complete.json")
            if result["model_sha256"] != entry["model_sha256"] or result["target_lock_sha256"] != target_digest:
                raise ValueError(f"Attempt to summarize stale zero-shot output: {directory}")
            for name, metrics in result["metrics"].items():
                rows.append({"aoi": aoi, "subset": name, "task_id": spec["task_id"],
                             **{key: spec[key] for key in ("model", "sensor", "init", "seed")}, **metrics})
    output = root / "results"
    output.mkdir(exist_ok=True)
    write_csv(output / "zero_shot_metrics.csv", rows)
    write_json(output / "zero_shot_complete.json",
               {"primary_evaluations": len(AOIS) * len(entries), "target_lock_sha256": target_digest})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("source", "target", "lock", "fit", "smoke", "control-eval", "transfer", "existing", "summarize"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--index", type=int, default=0)
    args = parser.parse_args()
    if args.stage == "source":
        source_plan(args.root, args.source)
    elif args.stage == "target":
        prepare_target(args.root, args.data_root, args.source)
    elif args.stage == "lock":
        lock_models(args.root)
    elif args.stage in ("fit", "smoke", "control-eval"):
        directory = args.root / "south_control"
        spec = south.read(directory / "tasks.json")[args.index]
        if args.stage == "control-eval":
            south.evaluate_one(directory, spec)
        else:
            south.fit_one(directory, spec, smoke=args.stage == "smoke")
    elif args.stage in ("transfer", "existing"):
        predict_one(args.root, args.index, existing=args.stage == "existing")
    else:
        summarize(args.root)


if __name__ == "__main__":
    main()
