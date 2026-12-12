"""Controlled Indonesia-to-Vietnam transfer on the frozen Vietnamese test shots."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from analysis.q1_diagnostics import paired_rows, read_predictions
from analysis.shot_metrics import metric_summary, write_csv
from common.serialization import write_json
from experiments import q1_loro as loro
from experiments import south_vietnam as base
from experiments.q1_transfer import digest


ARMS = ("west_only", "mixed_large", "mixed_count", "mixed_count_agbd")
EAST, WEST = "east_indonesia", "west_indonesia"
BIN_WIDTH = 5
FULL_RECIPE = ("ResNet", "pretrained", "s1_s2")
COMPARE = (
    ("mixed_large", "mixed_count", "training_shot_count"),
    ("mixed_count_agbd", "mixed_count", "source_agbd_balancing"),
    ("west_only", "mixed_count_agbd", "source_geography_at_matched_count_and_agbd"),
    ("west_only", "mixed_large", "operational_source_choice"),
)


def tasks(arm):
    plans = loro._task_specs()
    if arm == "west_only":
        return plans
    return [row for row in plans if (row["model"], row["init"], row["sensor"]) == FULL_RECIPE]


def active_arms(root):
    scope = root / "scope.json"
    arms = tuple(base.read(scope)["arms"]) if scope.is_file() else ARMS
    if not arms or len(set(arms)) != len(arms) or any(arm not in ARMS for arm in arms):
        raise ValueError("Invalid source-control scope")
    return arms


def _bin(row):
    return int(row["target_agbd"] // BIN_WIDTH)


def _stratified(rows, count, rng):
    """Preserve source AOI and AGBD-bin proportions up to integer rounding."""
    cells = defaultdict(list)
    for row in rows:
        cells[row["aoi"], _bin(row)].append(row["shot_number"])
    keys = sorted(cells)
    if not 0 < count <= len(rows):
        raise ValueError("Invalid stratum sample count")
    expected = np.asarray([count * len(cells[key]) / len(rows) for key in keys])
    quotas = np.floor(expected).astype(int)
    residual = count - int(quotas.sum())
    for position in np.argsort(quotas - expected, kind="stable")[:residual]:
        quotas[position] += 1
    return [str(shot) for key, n in zip(keys, quotas)
            for shot in rng.choice(sorted(cells[key]), int(n), replace=False)]


def select_cohorts(east, west):
    """Lock a source-size contrast and an AGBD-distribution contrast."""
    buckets = {domain: defaultdict(list) for domain in (EAST, WEST)}
    for domain, rows in ((EAST, east), (WEST, west)):
        for row in rows:
            buckets[domain][_bin(row)].append(row["shot_number"])
    n_west = len(west)
    overlap = sum(min(len(buckets[EAST][cell]), len(ids)) for cell, ids in buckets[WEST].items())
    east_count = min(round(n_west * len(east) / (len(east) + n_west)), overlap)
    if not 0 < east_count < n_west:
        raise ValueError("The sources do not support a matched mixed cohort")
    large_east = min(len(east), round(east_count * n_west / (n_west - east_count)))
    if large_east + n_west <= n_west:
        raise ValueError("Empty larger training arm")
    east_by_id = {row["shot_number"]: _bin(row) for row in east}
    full_west = [row["shot_number"] for row in west]
    cohorts = {arm: {} for arm in ARMS}
    for seed in base.SEEDS:
        rng = np.random.default_rng(20261207 + seed)
        cohorts["west_only"][seed] = sorted(full_west)
        cohorts["mixed_large"][seed] = sorted(full_west + _stratified(east, large_east, rng))
        cohorts["mixed_count"][seed] = sorted(_stratified(east, east_count, rng) +
                                              _stratified(west, n_west - east_count, rng))
        eligible_east = [
            str(shot) for cell in sorted(buckets[WEST])
            for shot in rng.choice(sorted(buckets[EAST][cell]),
                                   min(len(buckets[EAST][cell]), len(buckets[WEST][cell])),
                                   replace=False)
        ]
        matched_east = [str(shot) for shot in rng.choice(sorted(eligible_east), east_count, replace=False)]
        quotas = Counter(east_by_id[shot] for shot in matched_east)
        matched_west = [
            str(shot) for cell, candidates in sorted(buckets[WEST].items())
            for shot in rng.choice(sorted(candidates), len(candidates) - quotas[cell], replace=False)
        ]
        cohorts["mixed_count_agbd"][seed] = sorted(matched_east + matched_west)
    return cohorts, {"west_shots": n_west, "east_shots_large": large_east,
                     "east_shots_matched": east_count, "available_matched_east": overlap}


def _link(source, destination):
    if not destination.is_symlink():
        destination.symlink_to(source, target_is_directory=source.is_dir())
    if destination.resolve() != source.resolve() or not destination.exists():
        raise ValueError(f"Invalid archived input link: {destination}")


def _west_normalization(inventory):
    pairs = [SimpleNamespace(pair=SimpleNamespace(
        sentinel_path=Path(row["sentinel_path"]), input_valid_mask_path=Path(row["input_valid_mask_path"]),
    )) for row in inventory if row["region"].split("/", 1)[0] == WEST and row["manifest"]["split"] == "train"]
    total, square, count = loro._norm_moments(pairs)
    mean = total / count
    std = np.sqrt(np.maximum(square / count - np.square(mean), 1e-12))
    return {"mean": mean.tolist(), "std": std.tolist(), "pixels": count,
            "scope": "common inputs from West Indonesia source-training patches only",
            "patches": len(pairs)}


def _cohort_receipt(rows, ids):
    values = [rows[shot] for shot in ids]
    if len(ids) != len(set(ids)) or any(row["split"] != "train" for row in values):
        raise ValueError("Invalid selected shot inventory")
    return {"shots": len(ids), "mean_agbd": float(np.mean([r["target_agbd"] for r in values])),
            "domain_counts": dict(Counter(row["domain"] for row in values)),
            "agbd_bins": dict(Counter(str(_bin(row) * BIN_WIDTH) for row in values))}


def prepare(root, parent):
    if (root / "prepared.json").is_file():
        print("Already prepared", flush=True)
        return
    original = parent / "loro/south_vietnam"
    previous = loro._verify_fit(original)
    if previous["target_aoi_shots"] != {"CaMau": 2597, "CanGio": 612}:
        raise ValueError("Unexpected historical target cohort")
    for name, expected in previous["lock_target"].items():
        if digest(original / name) != expected:
            raise ValueError(f"The archived target asset changed: {name}")
    rows = {row["shot_number"]: row for row in base.read(original / "shot_reference.json")}
    source = {domain: [row for row in rows.values() if row["domain"] == domain and row["split"] == "train"]
              for domain in (EAST, WEST)}
    if {domain: len(value) for domain, value in source.items()} != {EAST: 30799, WEST: 40047}:
        raise ValueError("Archived training dataset no longer matches the source imbalance audit")
    cohorts, budget = select_cohorts(source[EAST], source[WEST])
    archived_roles = base.read(original / "validation_roles.json")
    west_roles = {shot: role for shot, role in archived_roles.items() if rows[shot]["domain"] == WEST}
    if set(west_roles.values()) != {"tune", "calibration"}:
        raise ValueError("West Indonesia must supply both locked validation roles")
    common = root / "common"
    common.mkdir(parents=True, exist_ok=True)
    write_json(common / "validation_roles.json", west_roles)
    write_json(common / "normalization.json", _west_normalization(base.read(original / "inventory.json")))
    report = {}
    for arm in ARMS:
        path = root / arm
        path.mkdir(exist_ok=True)
        for file in ("inventory.json", "pixels.npz", "shot_reference.json", "target", "target_tail"):
            _link(original / file, path / file)
        for file in ("validation_roles.json", "normalization.json"):
            _link(common / file, path / file)
        write_json(path / "tasks.json", tasks(arm))
        report[arm] = {}
        for seed, selected in cohorts[arm].items():
            write_json(path / f"selected_p100_seed{seed}.json", selected)
            report[arm][seed] = _cohort_receipt(rows, selected)
        protected = ("inventory.json", "shot_reference.json", "pixels.npz", "validation_roles.json",
                     "normalization.json", "tasks.json", *(f"selected_p100_seed{s}.json" for s in base.SEEDS))
        write_json(path / "fit_manifest.json", {name: digest(path / name) for name in protected})
        write_json(path / "prepared.json", {**previous, "arm": arm,
                                           "base_lock_sha256": digest(path / "fit_manifest.json")})
    for seed in base.SEEDS:
        if report["west_only"][seed]["agbd_bins"] != report["mixed_count_agbd"][seed]["agbd_bins"]:
            raise ValueError("Matched arm did not reproduce the West Indonesia AGBD histogram")
        if report["mixed_count"][seed]["domain_counts"] != report["mixed_count_agbd"][seed]["domain_counts"]:
            raise ValueError("The two mixed controls must contain identical counts by source")
    write_json(root / "prepared.json",
               {"parent": str(parent), "target": previous["target_aoi_shots"],
                "total_fits": sum(len(tasks(arm)) for arm in ARMS), "agbd_bin_width_mg_ha": BIN_WIDTH,
                "budget": budget, "cohorts": report,
                "shared_selection": "West Indonesia tuning and calibration shots, no Vietnamese labels",
                "shared_normalization": digest(common / "normalization.json"),
                "target_test_policy": "historical Vietnam Q2 test; retrospective assessment"})
    print("LOCKED", budget, flush=True)


def _predictions(root, arm, recipe):
    recipes = tasks(arm)
    matching = [row for row in recipes if (row["model"], row["init"], row["sensor"]) == recipe]
    filename = "test_shots.csv"
    return read_predictions([root / arm / "runs" / spec["task_id"] / filename for spec in matching])


def summarize(root):
    plan = base.read(root / "prepared.json")
    arms = active_arms(root)
    if any(not (root / arm / "runs" / spec["task_id"] / "evaluation_complete.json").is_file()
           for arm in arms for spec in tasks(arm)):
        raise ValueError("Expected every fit and Vietnam assessment before summarizing")
    primary, paired, locked = [], [], {}
    for arm in arms:
        specs = tasks(arm)
        for recipe in sorted({(r["model"], r["init"], r["sensor"]) for r in specs}):
            data = _predictions(root, arm, recipe)
            locked[arm, recipe] = data
            for aoi in ("all", "CaMau", "CanGio"):
                rows = [(target, forecast, f"{pos[0]}|{pos[1]}") for pos, target, forecast in data.values()
                        if aoi == "all" or pos[0] == aoi]
                y, predictions, blocks = zip(*rows)
                primary.append({"arm": arm, "recipe": "_".join(recipe), "aoi": aoi,
                                **metric_summary(np.asarray(y), np.asarray(predictions), np.asarray(blocks))})
    if "west_only" in arms:
        reference = locked["west_only", FULL_RECIPE]
        for recipe, question in (
            (("ResNetS2x2", "pretrained", "s2"), "sar_capacity_control"),
            (("RF", "none", "s1_s2"), "rf_baseline"),
            (("ResNet", "random", "s1_s2"), "softcon_initialization"),
        ):
            paired.extend({"contrast": question, "arm_a": "west_only", "arm_b": "west_only",
                           "recipe_a": "_".join(FULL_RECIPE), "recipe_b": "_".join(recipe), **row}
                          for row in paired_rows(reference, locked["west_only", recipe], 2000))
    for a, b, question in COMPARE:
        if a in arms and b in arms:
            paired.extend({"contrast": question, "arm_a": a, "arm_b": b,
                           "recipe_a": "_".join(FULL_RECIPE), "recipe_b": "_".join(FULL_RECIPE), **row}
                          for row in paired_rows(locked[a, FULL_RECIPE], locked[b, FULL_RECIPE], 2000))
    output = root / "results"
    output.mkdir(exist_ok=True)
    write_csv(output / "vietnam_metrics.csv", primary)
    write_csv(output / "controlled_rmses.csv", paired)
    completed = sum(len(tasks(arm)) for arm in arms)
    write_json(output / "complete.json",
               {"completed_fits": completed, "arms": list(arms), "test": plan["target"],
                "plan_sha256": digest(root / "prepared.json"),
                "scope_sha256": digest(root / "scope.json") if (root / "scope.json").is_file() else None,
                "metrics_sha256": digest(output / "vietnam_metrics.csv"),
                "paired_sha256": digest(output / "controlled_rmses.csv")})
    print("COMPLETED", completed, "Vietnam assessments", flush=True)


def control(root, parent):
    import fcntl

    from experiments.q1_controller import Stage, monitor

    module = "experiments.q1_source_shift"
    schedule = [
        Stage("prepare_sources", module, "prepare", (), ("--parent", str(parent)), memory="18G", minutes=35),
        Stage("smoke_west", module, "smoke", ("prepare_sources",), ("--arm", "west_only", "--index", "2"),
              gpu=True, memory="24G", minutes=15),
    ]
    fits = []
    for arm in active_arms(root):
        for index, spec in enumerate(tasks(arm)):
            key = f"fit_{arm}_{index}"
            tree = spec["model"] == "RF"
            arguments = ("--arm", arm, "--index", str(index))
            schedule.append(Stage(key, module, "fit", ("prepare_sources",) if tree else ("smoke_west",),
                                  arguments, gpu=not tree, memory="24G", minutes=80, tree=tree))
            fits.append((key, arguments, tree))
    frozen = tuple(item[0] for item in fits)
    evaluations = []
    for key, arguments, tree in fits:
        name = key.replace("fit_", "eval_", 1)
        schedule.append(Stage(name, module, "evaluate", frozen, arguments, gpu=not tree,
                              memory="12G" if tree else "24G", minutes=25, tree=tree))
        evaluations.append(name)
    schedule.append(Stage("summarize_sources", module, "summarize", tuple(evaluations), memory="8G", minutes=25))
    with (root / ".controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        monitor(root, Path(__file__).resolve().parents[1], schedule=schedule)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "smoke", "fit", "evaluate", "summarize", "control"))
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--parent", type=Path)
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--index", type=int)
    args = parser.parse_args()
    root = args.root.resolve()
    if args.stage in ("prepare", "control"):
        if not args.parent:
            parser.error("--parent required for preparation and control")
        (prepare if args.stage == "prepare" else control)(root, args.parent.resolve())
    elif args.stage == "summarize":
        summarize(root)
    else:
        if not args.arm or args.index is None or args.arm not in active_arms(root):
            parser.error("--arm must be in the active scope and --index is required")
        path = root / args.arm
        prepared = loro._verify_fit(path)
        spec = base.read(path / "tasks.json")[args.index]
        if args.stage == "evaluate":
            loro.evaluate(path, spec, prepared)
        else:
            base.fit_one(path, spec, smoke=args.stage == "smoke")


if __name__ == "__main__":
    main()
