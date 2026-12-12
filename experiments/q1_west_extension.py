"""Complete the frozen Western Indonesia benchmark and sensor-ablation matrix."""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from analysis.q1_diagnostics import _interval_row, metric_rows, paired_rows, read_predictions
from analysis.q1_west_local import match_predictions, recipe_of, reserve_holdout
from analysis.shot_metrics import write_csv
from common.serialization import write_json
from experiments import q1_loro as loro
from experiments import q1_transfer as transfer
from experiments import south_vietnam as base


AREAS = loro.DOMAINS["west_indonesia"]
BENCHMARK = (("RF", "none", "s1_s2"), ("XGBoost", "none", "s1_s2"),
             ("ResNet", "random", "s1_s2"), ("ResNet", "pretrained", "s1_s2"),
             ("ViT", "random", "s1_s2"), ("ViT", "pretrained", "s1_s2"))
ABLATION = (("RF", "none"), ("ResNet", "pretrained"), ("ViT", "pretrained"))
ASSETS = ("inventory.json", "pixels.npz", "shot_reference.json", "validation_roles.json", "normalization.json",
          *(f"selected_p100_seed{s}.json" for s in base.SEEDS))
REPLICATES = 2000


def task_specs(south_tasks):
    selected = {(t["model"], t["init"]): t["lr"] for t in south_tasks
                if t["seed"] == 42 and t["sensor"] == "s1_s2" and t["fraction"] == 1
                and t["encoder_mode"] == "full"}
    recipes = (("XGBoost", "none", "s1_s2"), ("ViT", "random", "s1_s2"),
               ("ViT", "pretrained", "s1_s2"),
               *((model, init, sensor) for model, init in ABLATION for sensor in ("s1", "s2")))
    return [base.task(model, sensor, seed, init=init, lr=selected[model, init] or .0003,
                      save_weights_only=model in base.ARCHES)
            for seed in base.SEEDS for model, init, sensor in recipes]


def prepare(root, west_root, prior, south):
    if (root / "plan.json").is_file():
        return
    west = west_root / "west_only"
    loro._verify_fit(west)
    roster, _, receipt = reserve_holdout(west)
    tasks = task_specs(base.read(south / "tasks.json"))
    assert len(tasks) == 27 and len({t["task_id"] for t in tasks}) == 27
    local = root / "local"
    local.mkdir(parents=True, exist_ok=True)
    for name in ASSETS:
        path = local / name
        if not path.exists():
            path.symlink_to(west / name)
        if path.resolve() != (west / name).resolve():
            raise ValueError(f"Different existing local data link: {path}")
    base.write_json(local / "tasks.json", tasks)
    lock = {name: transfer.digest(local / name) for name in (*ASSETS, "tasks.json")}
    write_json(local / "fit_manifest.json", lock)
    write_json(local / "prepared.json", {"base_lock_sha256": transfer.digest(local / "fit_manifest.json"),
                                          "source_domains": ["west_indonesia"], **receipt})
    local_entries = [{"task": spec, "run": str(west / "runs" / spec["task_id"]),
                      "prediction": "calibration_shots.csv"} for spec in base.read(west / "tasks.json")]
    local_entries += [{"task": spec, "run": str(local / "runs" / spec["task_id"]),
                       "prediction": "point_test_shots.csv"} for spec in tasks]
    south_specs = [spec for spec in base.read(south / "tasks.json")
                   if spec["model"] == "ViT" and spec["encoder_mode"] == "full"
                   and spec["fraction"] == 1 and spec["sensor"] == "s1_s2"]
    if len(south_specs) != 6:
        raise ValueError("Expected six archived Vietnam ViT fusion fits")
    viit = [transfer.model_receipt(south, spec) for spec in south_specs]
    write_json(root / "transfer_models.json", viit)
    for name in ("transfer_target.json", "transfer_targets"):
        path = root / name
        if not path.exists():
            path.symlink_to(prior / name, target_is_directory=(prior / name).is_dir())
        if path.resolve() != (prior / name).resolve():
            raise ValueError(f"Unexpected transfer input link: {path}")
    old_models = base.read(prior / "transfer_models.json")
    transfer_entries = [{"root": str(prior), **entry} for entry in old_models]
    transfer_entries += [{"root": str(root), **entry} for entry in viit]
    write_json(root / "holdout_shots.json", roster)
    write_json(root / "plan.json", {
        "new_fits": 27, "cpu_fits": 9, "gpu_fits": 18, "new_vietnam_vit_fits_evaluated": 6,
        "west_run": str(west_root), "prior": str(prior), "south_run": str(south),
        "local_entries": local_entries, "transfer_entries": transfer_entries, **receipt,
        "learning_rates": "Vietnam tuning-selected rates per architecture and initialization, fixed across sensors",
        "source_assets_sha256": lock, "holdout_sha256": transfer.digest(root / "holdout_shots.json"),
    })
    print("Prepared 27 new fits, 6 Vietnam ViT evaluations and the archived common holdout", flush=True)


def evaluate_local(root, index):
    path = root / "local"
    loro._verify_fit(path)
    base.require_all_fits(path)
    spec = base.read(path / "tasks.json")[index]
    output = path / "runs" / spec["task_id"]
    if (output / "point_test_complete.json").is_file():
        return
    model, statistics = loro._load_model(output, spec)
    if statistics is not None:
        import torch

        torch.set_num_threads(4)
        torch.set_float32_matmul_precision("medium")
        datasets, _, reference, allowed = base.make_datasets(path, spec)
        rows = base.predict_deep(model, datasets["calibration"], reference, allowed["calibration"], "cuda")
    else:
        table, _, roles, reference, _, _ = base.load_context(path, spec)
        ids = {shot for shot, role in roles.items() if role == "calibration"}
        mask = np.isin(table["shot"], np.asarray(sorted(ids), dtype=np.int64))
        values = model.predict(table["x"][mask][:, base.SENSORS[spec["sensor"]]])
        rows = base.aggregate_predictions(table["shot"][mask], table["y"][mask], values, reference, ids)
    expected = base.read(root / "holdout_shots.json")
    if {r["shot_number"] for r in rows} != expected.keys():
        raise ValueError("Local predictions do not cover exactly the sealed point test")
    write_csv(output / "point_test_shots.csv", rows)
    write_json(output / "point_test_complete.json", {"task": spec, "n_shots": len(rows),
               "sha256": transfer.digest(output / "point_test_shots.csv")})


def grouped(entries):
    groups = defaultdict(dict)
    for entry in entries:
        spec = entry["task"]
        key = recipe_of(spec)
        if spec["seed"] in groups[key]:
            raise ValueError(f"Duplicate model/seed in plan: {key}")
        groups[key][spec["seed"]] = entry
    if any(set(runs) != set(base.SEEDS) for runs in groups.values()):
        raise ValueError("Every configuration must contain the same three seeds")
    return groups


def summarize(root):
    plan = base.read(root / "plan.json")
    roster = base.read(root / "holdout_shots.json")
    if transfer.digest(root / "holdout_shots.json") != plan["holdout_sha256"]:
        raise ValueError("Common test roster changed")
    local, matched, full, metrics, full_metrics, differences, intervals = {}, {}, {}, [], [], [], []
    prediction_hashes = {}
    for recipe, seeds in grouped(plan["local_entries"]).items():
        paths = []
        for seed in base.SEEDS:
            entry = seeds[seed]
            run = Path(entry["run"])
            spec = entry["task"]
            if base.read(run / "complete.json")["spec"] != spec:
                raise ValueError(f"Fit settings changed: {run}")
            if spec["model"] in base.ARCHES:
                config = base.read(run / "config.json")
                if config["calibration_used_for_selection"] or config["test_used_for_selection"]:
                    raise ValueError("Local test labels influenced model selection")
            paths.append([run / entry["prediction"]])
        data = match_predictions(paths, roster, exact=True)
        local[recipe] = data
        rows, _ = metric_rows(data, {}, {}, REPLICATES)
        metrics.extend({"source": "west_indonesia", "recipe": "_".join(recipe), **r} for r in rows)
        prediction_hashes.update({str(path): transfer.digest(path) for paths_ in paths for path in paths_})
    for recipe, seeds in grouped(plan["transfer_entries"]).items():
        paths = [[Path(seeds[s]["root"]) / "transfer" / aoi / seeds[s]["task"]["task_id"] / "test_shots.csv"
                  for aoi in AREAS] for s in base.SEEDS]
        matched[recipe] = match_predictions(paths, roster, exact=False)
        rows, _ = metric_rows(matched[recipe], {}, {}, REPLICATES)
        metrics.extend({"source": "south_vietnam", "recipe": "_".join(recipe), **r} for r in rows)
        data = {}
        for pos in range(len(AREAS)):
            area_data = read_predictions([by_area[pos] for by_area in paths])
            if data.keys() & area_data.keys():
                raise ValueError("GEDI shots overlap across transfer areas")
            data.update(area_data)
        if len(data) != 57209:
            raise ValueError("Unexpected full transfer shot count")
        full[recipe] = data
        rows, _ = metric_rows(data, {}, {}, REPLICATES)
        full_metrics.extend({"recipe": "_".join(recipe), **r} for r in rows
                            if r["stratification"] == "range")
        prediction_hashes.update({str(path): transfer.digest(path) for paths_ in paths for path in paths_})
        calibration = read_predictions([Path(seeds[s]["run"]) / "calibration_shots.csv" for s in base.SEEDS])
        intervals.append({"recipe": "_".join(recipe), **_interval_row(
            "vietnam_pooled", "full_zero_shot", "west_indonesia", calibration, data, .9, REPLICATES)})
    for recipe in BENCHMARK:
        differences.extend({"contrast": "transfer_minus_local", "recipe": "_".join(recipe), **r}
                           for r in paired_rows(matched[recipe], local[recipe], REPLICATES))
    for model, init in ABLATION:
        recipe = model, init, "s1_s2"
        control = model, init, "s2"
        differences.extend({"contrast": "fusion_minus_s2", "recipe": "_".join(recipe), **r}
                           for r in paired_rows(local[recipe], local[control], REPLICATES))
    output = root / "results"
    output.mkdir(exist_ok=True)
    write_csv(output / "metrics.csv", metrics)
    write_csv(output / "full_transfer_metrics.csv", full_metrics)
    write_csv(output / "paired_rmse.csv", differences)
    write_csv(output / "full_transfer_intervals.csv", intervals)
    write_json(output / "provenance.json", {"plan_sha256": transfer.digest(root / "plan.json"),
               "prediction_sha256": prediction_hashes, "replicates": REPLICATES})
    names = ("metrics.csv", "full_transfer_metrics.csv", "paired_rmse.csv", "full_transfer_intervals.csv", "provenance.json")
    write_json(output / "complete.json", {"new_fits": len(base.read(root / "local/tasks.json")),
               "local_configurations": len(local), "transfer_configurations": len(matched),
               "matched_test_shots": len(roster), "full_test_shots": 57209,
               "summary_sha256": {name: transfer.digest(output / name) for name in names}})
    print("Completed the extended benchmark, ablation and common-shot transfer comparison", flush=True)


def control(root, west, prior, south):
    import fcntl

    from experiments.q1_controller import Stage, monitor

    module = "experiments.q1_west_extension"
    extra = ("--west-run", str(west), "--prior", str(prior), "--south-run", str(south))
    stages = [Stage("prepare", module, "prepare", (), extra, memory="8G", minutes=15),
              Stage("smoke_vit", module, "smoke", ("prepare",), ("--index", "2"),
                    gpu=True, memory="24G", minutes=20)]
    fits, evaluations, transfers = [], [], []
    for i, spec in enumerate(task_specs(base.read(south / "tasks.json"))):
        tree = spec["model"] not in base.ARCHES
        key = f"fit_{i}"
        stages.append(Stage(key, module, "fit", ("prepare",) if tree else ("smoke_vit",),
                            ("--index", str(i)), gpu=not tree, memory="24G", minutes=180, tree=tree))
        fits.append(key)
    for i in range(27):
        tree = i % 9 in (0, 3, 4)
        key = f"evaluate_{i}"
        stages.append(Stage(key, module, "evaluate", tuple(fits), ("--index", str(i)),
                            gpu=not tree, memory="24G", minutes=45, tree=tree))
        evaluations.append(key)
    for i in range(6):
        key = f"transfer_vit_{i}"
        stages.append(Stage(key, module, "transfer", ("prepare",), ("--index", str(i)),
                            gpu=True, memory="24G", minutes=45))
        transfers.append(key)
    stages.append(Stage("summarize", module, "summarize", (*evaluations, *transfers), memory="12G", minutes=45))
    with (root / ".controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        monitor(root, Path(__file__).resolve().parents[1], schedule=stages)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("prepare", "smoke", "fit", "evaluate", "transfer", "summarize", "control"))
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--west-run", type=Path)
    p.add_argument("--prior", type=Path)
    p.add_argument("--south-run", type=Path)
    p.add_argument("--index", type=int)
    args = p.parse_args()
    root = args.root.resolve()
    if args.stage in ("prepare", "control"):
        if not all((args.west_run, args.prior, args.south_run)):
            p.error("This stage requires the three archived experiment roots")
        (prepare if args.stage == "prepare" else control)(root, args.west_run.resolve(), args.prior.resolve(), args.south_run.resolve())
    elif args.stage == "summarize":
        summarize(root)
    elif args.stage == "transfer":
        transfer.AOIS = AREAS
        transfer.predict_one(root, args.index)
    elif args.stage == "evaluate":
        evaluate_local(root, args.index)
    else:
        loro._verify_fit(root / "local")
        spec = base.read(root / "local/tasks.json")[args.index]
        base.fit_one(root / "local", spec, smoke=args.stage == "smoke")


if __name__ == "__main__":
    main()
