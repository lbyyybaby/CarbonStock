"""Prepare a versioned data release with repaired edges and locked full/matched views."""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from common.serialization import jsonl, sha256, write_json
from dataset import build_split_manifests as splits
from dataset.compose_scenarios import build_scenario_directory
from dataset.prepare_shots import prepare
from dataset.tif_to_npy import DATA_ROOT, convert_tif
from experiments.scenarios import SCENARIOS


BINS = (0, 30, 100, 200, np.inf)


def link_period(source: Path, target: Path) -> None:
    target.mkdir(parents=True)
    for name in ("input", "gedi", "input_valid_mask", "metadata", "shot_number", "manifest.json"):
        (target / name).symlink_to(source / name, target_is_directory=(source / name).is_dir())


def compose(base: Path, root: Path) -> None:
    for name, (source, target) in SCENARIOS.items():
        if source == target:
            build_scenario_directory(base, root / name, "within", region=f"VietNam/{source}")
        else:
            build_scenario_directory(base, root / name, "transfer",
                                     source_region=f"VietNam/{source}", target_region=f"VietNam/{target}")


def repair(raw: Path, original: Path, output: Path, manifest: Path) -> dict:
    if output.exists() or manifest.exists():
        raise FileExistsError("Repair requires new versioned output and manifest directories.")
    for path in sorted(original.rglob("manifest.json")):
        relative = path.parent.relative_to(original)
        if relative.parts[0] != "CanGio":
            link_period(path.parent, output / relative)
    for source in sorted(raw.rglob("VietNam_CanGio_*_S1_S2_GEDI.tif")):
        convert_tif(source, output.parent, pad_edges=True)
    # Shot preparation also verifies every reused full patch against its source.
    prepare(raw, output)
    summary = splits.build_manifest_directory(output, manifest, split_crs="EPSG:32648",
                                             block_size_m=2520, split_seed=20260101, max_agbd=500)
    compose(manifest, manifest.parent / "scenarios_q2")
    old_counts, new_counts = Counter(), Counter()
    for root, counts in ((original, old_counts), (output, new_counts)):
        for path in sorted(root.rglob("metadata")):
            for meta in sorted(path.glob("*.json")):
                target = np.load(path.parent / "gedi" / meta.with_suffix(".npy").name, mmap_mode="r")
                valid = np.load(path.parent / "input_valid_mask" / meta.with_suffix(".npy").name, mmap_mode="r")
                counts[path.parent.relative_to(root).parts[0]] += int((np.isfinite(target) & (target >= 0) & (target <= 500) & valid).sum())
    report = {"old_valid_pixels": dict(old_counts), "final_valid_pixels": dict(new_counts),
              "recovered_valid_pixels": {k: new_counts[k] - old_counts[k] for k in new_counts},
              "base_lock_sha256": sha256(manifest / "manifest.lock.json"), "summary": summary}
    write_json(manifest.parent / "edge_audit.json", report)
    return report


def training_shot_targets(data: Path, manifest: Path) -> dict[str, dict[int, float]]:
    parts = defaultdict(lambda: defaultdict(list))
    for row in jsonl(manifest / "patches.jsonl"):
        if row["split"] != "train" or not row["valid_pixel_count"]:
            continue
        relative = Path(row["patch_id"])
        directory, name = data / relative.parent, relative.name
        y = np.load(directory / "gedi" / name)
        shot = np.load(directory / "shot_number" / name)
        valid = np.load(directory / "input_valid_mask" / name) & np.isfinite(y) & (y >= 0) & (y <= 500) & (shot > 0)
        for value in np.unique(shot[valid]):
            parts[row["region"]][int(value)].extend(y[valid & (shot == value)].tolist())
    return {region: {shot: float(np.mean(values)) for shot, values in shots.items()} for region, shots in parts.items()}


def select_matched(targets: dict[str, dict[int, float]], seed: int) -> tuple[dict[str, list[int]], list[int]]:
    """Match exact independent-shot counts and the four prespecified AGBD bins."""
    regions = sorted(targets)
    if len(regions) != 2:
        raise ValueError("Matched-data protocol requires exactly two training regions.")
    selected = {region: [] for region in regions}
    sizes = []
    rng = np.random.default_rng(seed)
    for lower, upper in zip(BINS[:-1], BINS[1:]):
        pools = {region: sorted(shot for shot, y in targets[region].items() if lower <= y < upper) for region in regions}
        count = min(map(len, pools.values()))
        sizes.append(count)
        for region in regions:
            # Draw each region separately; never inspect validation/test labels.
            selected[region].extend(int(v) for v in rng.choice(np.asarray(pools[region], dtype=np.int64), count, replace=False))
    if not sum(sizes):
        raise ValueError("No overlapping training-label support for matching.")
    return {region: sorted(values) for region, values in selected.items()}, sizes


def matched(data: Path, base: Path, output: Path, manifest: Path, seed: int) -> dict:
    splits.validate_manifest_directory(base)
    if output.exists() or manifest.exists():
        raise FileExistsError("Matched-data outputs are immutable; select a new directory.")
    targets = training_shot_targets(data, base)
    selected, sizes = select_matched(targets, seed)
    selected_sets = {region: np.asarray(values, dtype=np.int64) for region, values in selected.items()}
    assignments = {row["patch_id"]: row for row in jsonl(base / "patches.jsonl")}
    for path in sorted(data.rglob("manifest.json")):
        relative = path.parent.relative_to(data)
        directory = output / relative
        directory.mkdir(parents=True)
        for name in ("input", "input_valid_mask", "shot_number", "manifest.json"):
            (directory / name).symlink_to(path.parent / name, target_is_directory=(path.parent / name).is_dir())
        for folder in ("gedi", "metadata"):
            (directory / folder).mkdir()
        for source in sorted((path.parent / "gedi").glob("*.npy")):
            patch = (relative / source.name).as_posix()
            row = assignments[patch]
            metadata = source.parent.parent / "metadata" / source.with_suffix(".json").name
            if row["split"] == "train" and row["valid_pixel_count"]:
                y = np.load(source).copy()
                shots = np.load(path.parent / "shot_number" / source.name)
                y[~np.isin(shots, selected_sets[row["region"]])] = np.nan
                np.save(directory / "gedi" / source.name, y)
                info = json.loads(metadata.read_text())
                count = int(np.isfinite(y).sum())
                info["pixel_counts"].update(gedi_valid=count, gedi_invalid=y.size-count)
                write_json(directory / "metadata" / metadata.name, info)
            else:
                (directory / "gedi" / source.name).symlink_to(source)
                (directory / "metadata" / metadata.name).symlink_to(metadata)
    config = json.loads((base / "summary.json").read_text())["configuration"]
    records, scan = splits.scan_processed_data(output, split_crs=config["split_crs"], block_size_m=config["block_size_m"],
                                             max_agbd=config["max_agbd"])
    components, shot_component, block_component = splits.build_components(records)
    component_splits = {}
    for component in components:
        names = {assignments[patch]["split"] for patch in component.patches}
        if len(names) != 1:
            raise ValueError("Matched view merged original splits.")
        component_splits[component.component_id] = names.pop()
    shot_rows, patch_rows = splits._manifest_rows(records, components, shot_component, block_component, component_splits)
    checks = splits.assert_no_leakage(shot_rows, patch_rows)
    summary = json.loads((base / "summary.json").read_text())
    summary.update(source=scan, counts=splits._counts(shot_rows, patch_rows), checks=checks)
    protocol = {"seed": seed, "base_lock_sha256": sha256(base / "manifest.lock.json"),
                "matched_agbd_bin_counts_per_region": sizes, "selected_train_shots": {k: list(map(str, v)) for k,v in selected.items()},
                "train_shots_per_region": sum(sizes), "validation_test_membership_changed": False,
                "matching_uses": "training shots and training AGBD bins only"}
    summary["matched_data"] = protocol
    manifest.mkdir(parents=True)
    splits._write_jsonl(manifest / "all_shots.jsonl", shot_rows)
    splits._write_jsonl(manifest / "patches.jsonl", patch_rows)
    for name, filename in splits.SPLIT_FILENAMES.items():
        splits._write_jsonl(manifest / filename, [row for row in shot_rows if row["split"] == name])
    write_json(manifest / "summary.json", summary)
    names = ["all_shots.jsonl", "patches.jsonl", *splits.SPLIT_FILENAMES.values(), "summary.json"]
    write_json(manifest / "manifest.lock.json", {"schema_version": splits.SCHEMA_VERSION, "sha256": {name: sha256(manifest / name) for name in names}})
    splits.verify_against_source(manifest, output)
    # Ensure exact target observations and complete val/test patch membership.
    for name in ("val", "test"):
        old = {r["shot_number"]: (r["region"], r["valid_pixel_count"]) for r in jsonl(base / "all_shots.jsonl") if r["split"] == name}
        new = {r["shot_number"]: (r["region"], r["valid_pixel_count"]) for r in shot_rows if r["split"] == name}
        if old != new:
            raise ValueError("Matched-data view changed validation/test observations.")
    compose(manifest, manifest.parent / f"scenarios_matched_seed{seed}")
    return protocol


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--original-data", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument(
        "--manifest-root", type=Path,
        help="Manifest release directory; defaults to data/CarbonStock/manifests/<output-root name>.",
    )
    args = parser.parse_args(argv)
    root = args.output_root.expanduser().resolve()
    manifest_root = (
        args.manifest_root.expanduser().resolve()
        if args.manifest_root is not None
        else DATA_ROOT / "manifests" / root.name
    )
    if manifest_root.exists() and (not manifest_root.is_dir() or any(manifest_root.iterdir())):
        raise FileExistsError(
            f"Manifest release already exists: {manifest_root}. "
            "Reuse its locked manifests or choose a new --manifest-root."
        )
    final = root / "processed" / "VietNam"
    # convert_tif writes <output_root>/VietNam/province/period.
    report = repair(args.raw_root.expanduser().resolve(), args.original_data.expanduser().resolve(),
                    final, manifest_root / "base_q2")
    print(json.dumps(report), flush=True)
    for seed in (42, 43, 44):
        report = matched(final, manifest_root / "base_q2", root / f"matched_seed{seed}" / "VietNam",
                         manifest_root / f"base_matched_seed{seed}", seed)
        print('MATCHED', seed, report['train_shots_per_region'], report['matched_agbd_bin_counts_per_region'], flush=True)


if __name__ == "__main__":
    main()
