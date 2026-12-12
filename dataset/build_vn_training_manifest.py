"""Derive a locked Vietnam train/validation protocol without resampling validation.

Old train and test become train. Old validation and exclusions remain unchanged.
The former Vietnam test is therefore no longer an independent test. Indonesia
must be evaluated later with a separate, test-only manifest and frozen VN stats.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import rasterio
from rasterio.warp import transform_bounds

from .build_split_manifests import (
    _read_jsonl, _sha256, _write_json, _write_jsonl, assert_no_leakage,
    scan_processed_data,
)
from .split_manifest import load_patch_assignments


VIETNAM_REGIONS = {"VietNam/CaMau", "VietNam/CanGio"}


def _remap(row: Mapping) -> dict:
    if row["split"] in {"val", "excluded"}:
        return dict(row)
    return {**row, "source_split": row["split"], "split": "train"}


def audit_footprints(
    patches: Sequence[Mapping], data_root: str | Path, *, split_crs: str = "EPSG:32648",
) -> dict:
    """Report full input-footprint overlap and gap, including unlabeled patches.

    Same-CRS source rectangles are compared directly. Reprojected bounding boxes
    are conservative for differing source CRSs; this is recorded in the report.
    No buffer is silently invented and no immutable validation patch is removed.
    """
    root = Path(data_root).expanduser().resolve()
    boxes: dict[str, list] = defaultdict(list)
    transformed = 0
    for row in patches:
        if row["split"] not in {"train", "val"}:
            continue
        relative = Path(row["patch_id"])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"Unsafe patch ID: {row['patch_id']}")
        metadata_path = root / relative.parent / "metadata" / relative.with_suffix(".json").name
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        region = f"{metadata['country_id']}/{metadata.get('aoi_id') or metadata['province_id']}"
        if region != row["region"]:
            raise ValueError(f"Metadata region mismatch: {row['patch_id']}")
        crs = metadata["crs"]
        source_crs = rasterio.crs.CRS.from_user_input(crs["value"] if isinstance(crs, dict) else crs)
        bounds = tuple(float(metadata["bounds"][name]) for name in ("left", "bottom", "right", "top"))
        if source_crs != rasterio.crs.CRS.from_user_input(split_crs):
            bounds = transform_bounds(source_crs, split_crs, *bounds, densify_pts=21)
            transformed += 1
        if not all(np.isfinite(bounds)) or bounds[0] >= bounds[2] or bounds[1] >= bounds[3]:
            raise ValueError(f"Invalid footprint: {metadata_path}")
        boxes[row["split"]].append((row["patch_id"], bounds))
    train = np.asarray([item[1] for item in boxes["train"]], dtype=np.float64)
    if not train.size or not boxes["val"]:
        raise ValueError("Footprint audit needs train and validation patches.")
    overlap_pairs = touching_pairs = 0
    minimum_gap = float("inf")
    examples = []
    for patch_id, bounds in boxes["val"]:
        overlap_x = np.minimum(train[:, 2], bounds[2]) - np.maximum(train[:, 0], bounds[0])
        overlap_y = np.minimum(train[:, 3], bounds[3]) - np.maximum(train[:, 1], bounds[1])
        # A micrometre tolerance avoids classifying floating point boundary noise
        # as overlap. Genuine positive-area overlap remains visible.
        positive = (overlap_x > 1e-6) & (overlap_y > 1e-6)
        touching = (overlap_x >= -1e-6) & (overlap_y >= -1e-6) & ~positive
        overlap_pairs += int(positive.sum())
        touching_pairs += int(touching.sum())
        distance = np.hypot(np.maximum(-overlap_x, 0), np.maximum(-overlap_y, 0))
        minimum_gap = min(minimum_gap, float(distance.min()))
        for index in np.flatnonzero(positive)[:max(0, 10 - len(examples))]:
            examples.append({"train_patch_id": boxes["train"][int(index)][0], "val_patch_id": patch_id,
                             "overlap_area_m2": float(overlap_x[index] * overlap_y[index])})
    return {
        "status": "passed" if overlap_pairs == 0 else "overlap_detected",
        "method": "full_input_rectangles_in_projected_crs",
        "split_crs": split_crs, "reprojected_bounding_boxes": transformed,
        "train_patches": len(train), "val_patches": len(boxes["val"]),
        "positive_area_overlap_pairs": overlap_pairs, "boundary_touching_pairs": touching_pairs,
        "minimum_train_val_footprint_gap_m": minimum_gap, "imposed_buffer_m": 0.0,
        "examples": examples,
        "interpretation": "Shot/block disjointness does not imply a positive spatial buffer.",
    }


def build_vn_training_manifest(
    base_manifest_dir: str | Path, output_dir: str | Path, *,
    data_root: str | Path | None = None, require_no_footprint_overlap: bool = False,
) -> dict:
    base = Path(base_manifest_dir).expanduser().resolve()
    output = Path(output_dir).expanduser().resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Refusing to overwrite versioned manifest: {output}")
    assignments, source_audit = load_patch_assignments(base)
    if source_audit["assignment_file"] != "patches.jsonl":
        raise ValueError("Derive VN protocol from a complete base manifest, not a scenario subset.")
    old_patches = list(assignments.values())
    regions = {row["region"] for row in old_patches}
    if regions != VIETNAM_REGIONS:
        raise ValueError(f"Require exactly CaMau and CanGio in Vietnam, got {regions}.")
    source_lock = json.loads((base / "manifest.lock.json").read_text(encoding="utf-8"))
    for name in ("all_shots.jsonl", "validation.jsonl", "train.jsonl", "test.jsonl", "summary.json"):
        if name not in source_lock["sha256"]:
            raise ValueError(f"Required source file is not locked: {name}")
    old_shots = _read_jsonl(base / "all_shots.jsonl")
    old_validation = _read_jsonl(base / "validation.jsonl")
    for split, name in (("train", "train.jsonl"), ("val", "validation.jsonl"), ("test", "test.jsonl")):
        if _read_jsonl(base / name) != [row for row in old_shots if row["split"] == split]:
            raise ValueError(f"Source {name} disagrees with all_shots.")
    patches = [_remap(row) for row in old_patches]
    shots = [_remap(row) for row in old_shots]
    active_patches = [row for row in patches if row["split"] != "excluded"]
    active_shots = [row for row in shots if row["split"] != "excluded"]
    checks = assert_no_leakage(active_shots, active_patches)
    if len({row["patch_id"] for row in patches}) != len(patches):
        raise ValueError("Duplicate patch IDs.")
    checks["validation_membership_preserved"] = (
        [row for row in shots if row["split"] == "val"] == old_validation
        and {row["patch_id"] for row in patches if row["split"] == "val"}
        == {row["patch_id"] for row in old_patches if row["split"] == "val"}
    )
    checks["train_equals_old_train_union_test"] = (
        {row["patch_id"] for row in patches if row["split"] == "train"}
        == {row["patch_id"] for row in old_patches if row["split"] in {"train", "test"}}
    )
    checks["exclusions_preserved"] = (
        [row for row in patches if row["split"] == "excluded"]
        == [row for row in old_patches if row["split"] == "excluded"]
    )
    if not all(checks[name] for name in ("validation_membership_preserved", "train_equals_old_train_union_test", "exclusions_preserved")):
        raise ValueError("Protocol membership changed unexpectedly.")
    configuration = json.loads((base / "summary.json").read_text(encoding="utf-8"))["configuration"]
    footprint = {"status": "not_checked", "reason": "Processed metadata required; rerun audit on training server."}
    if data_root is not None:
        records, _ = scan_processed_data(
            data_root, split_crs=configuration["split_crs"],
            block_size_m=configuration["block_size_m"],
            block_origin_x_m=configuration.get("block_origin_x_m", 0),
            block_origin_y_m=configuration.get("block_origin_y_m", 0),
            max_agbd=configuration.get("max_agbd"), allow_missing_shot_ids=False,
        )
        if {record.patch_id for record in records} != set(assignments):
            raise ValueError("Processed data inventory differs from base manifest.")
        for record in records:
            row = assignments[record.patch_id]
            if (list(map(str, record.shots)) != row["shot_numbers"]
                    or record.valid_label_pixels != row["valid_pixel_count"]
                    or record.block_id != row["block_id"]):
                raise ValueError(f"Processed shot IDs/counts/block changed: {record.patch_id}")
        checks["processed_shot_arrays_verified"] = len(records)
        footprint = audit_footprints(patches, data_root, split_crs=configuration["split_crs"])
    if require_no_footprint_overlap and footprint["status"] != "passed":
        raise ValueError(f"Full input-footprint audit has not passed: {footprint}")
    counts = {}
    for region in sorted(regions):
        counts[region] = {}
        for split in ("train", "val", "test", "excluded"):
            selected = [row for row in patches if row["region"] == region and row["split"] == split]
            counts[region][split] = {
                "patches": len(selected),
                "labeled_patches": sum(row["valid_pixel_count"] > 0 for row in selected),
                "valid_label_pixels": sum(row["valid_pixel_count"] for row in selected),
                "unique_shots": len({shot for row in selected for shot in row["shot_numbers"]}),
            }
    summary = {
        "schema_version": 2, "protocol": "vn_trainval_old_train_test_merged_v1",
        "source": {"base_assignment_sha256": source_audit["assignment_sha256"],
                   "base_lock_sha256": _sha256(base / "manifest.lock.json"),
                   "base_file_sha256": source_lock["sha256"]},
        "policy": {"required_splits": ["train", "val"], "statistics_scope": "Vietnam train only",
                   "validation": "unchanged", "training": "old train union old test",
                   "independent_test": "deferred East Indonesia; separate locked test-only manifest",
                   "former_vietnam_test_is_no_longer_independent": True,
                   "excluded": "unchanged", "existing_manifest_overwrite": "forbidden"},
        "configuration": configuration, "counts": counts, "checks": checks,
        "footprint_audit": footprint,
    }
    output.mkdir(parents=True, exist_ok=True)
    _write_jsonl(output / "patches.jsonl", patches)
    _write_jsonl(output / "all_shots.jsonl", shots)
    _write_jsonl(output / "train.jsonl", [row for row in shots if row["split"] == "train"])
    # Copy bytes so even serialization/ordering of immutable validation is retained.
    (output / "validation.jsonl").write_bytes((base / "validation.jsonl").read_bytes())
    (output / "test.jsonl").write_bytes(b"")
    _write_json(output / "summary.json", summary)
    names = ("patches.jsonl", "all_shots.jsonl", "train.jsonl", "validation.jsonl", "test.jsonl", "summary.json")
    _write_json(output / "manifest.lock.json", {
        "schema_version": 2, "required_splits": ["train", "val"],
        "purpose": "Vietnam fit protocol; old validation fixed, old train+test merged. No independent test yet.",
        "sha256": {name: _sha256(output / name) for name in names},
    })
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-manifest-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--require-no-footprint-overlap", action="store_true")
    args = parser.parse_args()
    summary = build_vn_training_manifest(**vars(args))
    print(json.dumps({"counts": summary["counts"], "checks": summary["checks"],
                      "footprint_audit": summary["footprint_audit"]}, indent=2))


if __name__ == "__main__":
    main()
