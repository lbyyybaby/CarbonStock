"""Build immutable, shot- and spatial-block-safe train/val/test manifests.

The model consumes complete image patches, so a patch is the smallest assignable
unit. Every labeled patch is attached to one projected spatial block. Blocks are
joined when they share an exact int64/uint64 GEDI ``shot_number``; connected
components are assigned wholly to one split. Thus patches, blocks, and shots
cannot occur in more than one split.

Shot IDs are stored as decimal strings because JSON numbers cannot represent
every 64-bit integer exactly.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np
import rasterio
from rasterio.warp import transform


SCHEMA_VERSION = 1
SPLITS = ("train", "val", "test")
SPLIT_FILENAMES = {"train": "train.jsonl", "val": "validation.jsonl", "test": "test.jsonl"}


def _canonical_json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _stable_digest(*parts: object) -> str:
    return hashlib.sha256("\x1f".join(str(part) for part in parts).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class PatchRecord:
    patch_id: str
    region: str
    block_id: str
    shots: tuple[int, ...]
    shot_pixel_counts: tuple[int, ...]
    valid_label_pixels: int
    missing_shot_pixels: int

    def fingerprint_row(self) -> dict:
        return {
            "patch_id": self.patch_id,
            "region": self.region,
            "block_id": self.block_id,
            "shots": [str(value) for value in self.shots],
            "shot_pixel_counts": list(self.shot_pixel_counts),
            "valid_label_pixels": self.valid_label_pixels,
            "missing_shot_pixels": self.missing_shot_pixels,
        }


@dataclass(frozen=True)
class Component:
    component_id: str
    region: str
    blocks: tuple[str, ...]
    shots: tuple[int, ...]
    patches: tuple[str, ...]

    @property
    def weight(self) -> int:
        return len(self.shots)


class _UnionFind:
    def __init__(self) -> None:
        self.parent: dict[str, str] = {}

    def add(self, value: str) -> None:
        self.parent.setdefault(value, value)

    def find(self, value: str) -> str:
        parent = self.parent[value]
        while parent != self.parent[parent]:
            parent = self.parent[parent]
        while value != parent:
            next_value = self.parent[value]
            self.parent[value] = parent
            value = next_value
        return parent

    def union(self, left: str, right: str) -> None:
        self.add(left)
        self.add(right)
        root_left, root_right = self.find(left), self.find(right)
        if root_left == root_right:
            return
        if root_left > root_right:  # lexical rooting removes input-order dependence
            root_left, root_right = root_right, root_left
        self.parent[root_right] = root_left


def _metadata_crs(metadata: Mapping, path: Path) -> rasterio.crs.CRS:
    value = metadata.get("crs")
    if isinstance(value, Mapping):
        value = value.get("value")
    try:
        return rasterio.crs.CRS.from_user_input(value)
    except (rasterio.errors.CRSError, TypeError, ValueError) as exc:
        raise ValueError(f"{path}: missing or invalid CRS metadata.") from exc


def _region_id(metadata: Mapping, path: Path) -> str:
    country = metadata.get("country_id")
    aoi = metadata.get("aoi_id") or metadata.get("province_id")
    if not isinstance(country, str) or not country or not isinstance(aoi, str) or not aoi:
        raise ValueError(f"{path}: require non-empty country_id and aoi_id/province_id.")
    return f"{country}/{aoi}"


def _block_id(
    metadata: Mapping, path: Path, region: str, split_crs: rasterio.crs.CRS,
    block_size_m: float, origin_x_m: float, origin_y_m: float,
) -> str:
    bounds = metadata.get("bounds")
    if not isinstance(bounds, Mapping):
        raise ValueError(f"{path}: require patch bounds metadata.")
    try:
        center_x = (float(bounds["left"]) + float(bounds["right"])) / 2
        center_y = (float(bounds["bottom"]) + float(bounds["top"])) / 2
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"{path}: invalid patch bounds metadata.") from exc
    if not math.isfinite(center_x) or not math.isfinite(center_y):
        raise ValueError(f"{path}: non-finite patch center.")
    try:
        projected_x, projected_y = transform(_metadata_crs(metadata, path), split_crs, [center_x], [center_y])
    except Exception as exc:
        raise ValueError(f"{path}: could not project patch center into {split_crs}.") from exc
    x, y = projected_x[0], projected_y[0]
    if not math.isfinite(x) or not math.isfinite(y):
        raise ValueError(f"{path}: projected patch center is non-finite.")
    column = math.floor((x - origin_x_m) / block_size_m)
    row = math.floor((y - origin_y_m) / block_size_m)
    return f"{region}|x{column:+d}|y{row:+d}"


def scan_processed_data(
    data_root: str | Path, *, split_crs: str = "EPSG:32648",
    block_size_m: float = 10_000.0, block_origin_x_m: float = 0.0,
    block_origin_y_m: float = 0.0, max_agbd: float | None = 500.0,
    allow_missing_shot_ids: bool = False,
) -> tuple[list[PatchRecord], dict]:
    """Read aligned arrays and return deterministic labeled patch records."""
    root = Path(data_root).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Processed data root does not exist: {root}")
    try:
        metric_crs = rasterio.crs.CRS.from_user_input(split_crs)
    except (rasterio.errors.CRSError, TypeError, ValueError) as exc:
        raise ValueError(f"Invalid split_crs: {split_crs}") from exc
    if not metric_crs.is_projected or not np.isclose(metric_crs.linear_units_factor[1], 1.0):
        raise ValueError("split_crs must be projected with metre units.")
    if not math.isfinite(block_size_m) or block_size_m <= 0:
        raise ValueError("block_size_m must be finite and positive.")
    if not all(math.isfinite(value) for value in (block_origin_x_m, block_origin_y_m)):
        raise ValueError("Spatial-block origins must be finite.")
    if max_agbd is not None and (not math.isfinite(max_agbd) or max_agbd < 0):
        raise ValueError("max_agbd must be finite and nonnegative, or None.")

    metadata_directories = sorted(
        path for path in root.rglob("metadata") if path.is_dir() and any(path.glob("*.json"))
    )
    if not metadata_directories:
        raise ValueError(f"No processed metadata directories found below {root}.")

    records: list[PatchRecord] = []
    seen_patch_ids: set[str] = set()
    shot_regions: dict[int, set[str]] = defaultdict(set)
    scanned_patches = labeled_patches = eligible_pixels = missing_shot_pixels = 0
    for metadata_directory in metadata_directories:
        directory = metadata_directory.parent
        for required in ("gedi", "input_valid_mask", "shot_number"):
            if not (directory / required).is_dir():
                raise FileNotFoundError(f"Expected processed folder {directory / required}.")
        for metadata_path in sorted(metadata_directory.glob("*.json")):
            scanned_patches += 1
            name = metadata_path.with_suffix(".npy").name
            paths = {
                "gedi": directory / "gedi" / name,
                "input_valid_mask": directory / "input_valid_mask" / name,
                "shot_number": directory / "shot_number" / name,
            }
            missing = [str(path) for path in paths.values() if not path.is_file()]
            if missing:
                raise FileNotFoundError("Missing aligned processed arrays: " + ", ".join(missing))
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            # Match PatchPair.patch_id exactly so the manifest can be consumed
            # without lossy stem heuristics in training/evaluation.
            patch_id = metadata_path.relative_to(root).with_suffix(".npy").as_posix().replace("/metadata/", "/")
            if patch_id in seen_patch_ids:
                raise ValueError(f"Duplicate patch ID: {patch_id}")
            seen_patch_ids.add(patch_id)
            region = _region_id(metadata, metadata_path)
            block = _block_id(metadata, metadata_path, region, metric_crs, block_size_m,
                              block_origin_x_m, block_origin_y_m)

            target = np.load(paths["gedi"], mmap_mode="r", allow_pickle=False)
            input_valid = np.load(paths["input_valid_mask"], mmap_mode="r", allow_pickle=False)
            shots = np.load(paths["shot_number"], mmap_mode="r", allow_pickle=False)
            if target.ndim != 2 or input_valid.shape != target.shape or shots.shape != target.shape:
                raise ValueError(
                    f"{patch_id}: require aligned 2-D GEDI, input-valid, and shot-number arrays; "
                    f"got {target.shape}, {input_valid.shape}, {shots.shape}."
                )
            if input_valid.dtype != np.bool_:
                raise ValueError(f"{paths['input_valid_mask']}: expected boolean dtype.")
            if shots.dtype.kind not in "iu" or shots.dtype.itemsize != 8:
                raise ValueError(f"{paths['shot_number']}: shot IDs must be exact int64/uint64 values.")
            valid = np.isfinite(target) & (target >= 0) & input_valid
            if max_agbd is not None:
                valid &= target <= max_agbd
            patch_missing = int((valid & (shots <= 0)).sum())
            missing_shot_pixels += patch_missing
            if patch_missing and not allow_missing_shot_ids:
                raise ValueError(
                    f"{patch_id}: {patch_missing} valid AGBD pixels have missing/nonpositive shot IDs. "
                    "Repair the shot raster or explicitly allow their exclusion."
                )
            eligible = valid & (shots > 0)
            labeled_patches += int(eligible.any())
            values, counts = np.unique(shots[eligible], return_counts=True)
            shot_values = tuple(int(value) for value in values)
            count_values = tuple(int(value) for value in counts)
            for shot in shot_values:
                shot_regions[shot].add(region)
            count = int(eligible.sum())
            eligible_pixels += count
            records.append(PatchRecord(patch_id, region, block, shot_values, count_values, count, patch_missing))

    if not records or not any(record.valid_label_pixels for record in records):
        raise ValueError("No valid AGBD pixels with positive exact shot IDs were found.")
    cross_region = {shot: sorted(regions) for shot, regions in shot_regions.items() if len(regions) > 1}
    if cross_region:
        examples = list(sorted(cross_region.items()))[:10]
        raise ValueError(
            "GEDI shot IDs occur in more than one region, which would leak direct-transfer tests. "
            f"Examples: {examples}"
        )
    records.sort(key=lambda row: row.patch_id)
    fingerprint = hashlib.sha256()
    for record in records:
        fingerprint.update((_canonical_json(record.fingerprint_row()) + "\n").encode("utf-8"))
    return records, {
        "scanned_patches": scanned_patches,
        "labeled_patches": labeled_patches,
        "eligible_label_pixels": eligible_pixels,
        "missing_shot_pixels_excluded": missing_shot_pixels,
        "unique_shots": len(shot_regions),
        "regions": sorted({record.region for record in records}),
        "source_fingerprint_sha256": fingerprint.hexdigest(),
    }


def build_components(records: Sequence[PatchRecord]) -> tuple[list[Component], dict[int, str], dict[str, str]]:
    """Join spatial blocks connected by a repeated shot ID."""
    union = _UnionFind()
    for record in records:
        block_node = "block\x00" + record.block_id
        union.add(block_node)
        for shot in record.shots:
            union.union(block_node, "shot\x00" + str(shot))

    blocks_by_root: dict[str, set[str]] = defaultdict(set)
    shots_by_root: dict[str, set[int]] = defaultdict(set)
    patches_by_root: dict[str, set[str]] = defaultdict(set)
    regions_by_root: dict[str, set[str]] = defaultdict(set)
    for record in records:
        root = union.find("block\x00" + record.block_id)
        blocks_by_root[root].add(record.block_id)
        patches_by_root[root].add(record.patch_id)
        regions_by_root[root].add(record.region)
        shots_by_root[root].update(record.shots)

    components: list[Component] = []
    shot_to_component: dict[int, str] = {}
    block_to_component: dict[str, str] = {}
    for root in sorted(blocks_by_root):
        regions = regions_by_root[root]
        if len(regions) != 1:
            raise ValueError(f"A connected shot/block component spans regions: {sorted(regions)}")
        region = next(iter(regions))
        blocks = tuple(sorted(blocks_by_root[root]))
        shots = tuple(sorted(shots_by_root[root]))
        patches = tuple(sorted(patches_by_root[root]))
        component_id = _stable_digest(
            "component-v1", region, ",".join(blocks), ",".join(str(value) for value in shots)
        )
        component = Component(component_id, region, blocks, shots, patches)
        components.append(component)
        for shot in shots:
            if shot in shot_to_component:
                raise AssertionError(f"Internal error: shot {shot} belongs to multiple components.")
            shot_to_component[shot] = component_id
        for block in blocks:
            if block in block_to_component:
                raise AssertionError(f"Internal error: block {block} belongs to multiple components.")
            block_to_component[block] = component_id
    components.sort(key=lambda row: (row.region, row.component_id))
    return components, shot_to_component, block_to_component


def _assignment_penalty(counts: Mapping[str, int], targets: Mapping[str, float]) -> float:
    # Use one common scale. Normalizing each term by its own target makes an
    # early large component look artificially cheaper in a 20% split than in
    # the 60% training split, which can strand a small region with one giant
    # validation/test component.
    scale = max(sum(targets.values()), 1.0)
    return sum(((counts[name] - targets[name]) / scale) ** 2 for name in SPLITS)


def _assign_one_region(
    components: Sequence[Component], train_fraction: float, val_fraction: float, split_seed: int
) -> dict[str, str]:
    fractions = {"train": train_fraction, "val": val_fraction,
                 "test": 1.0 - train_fraction - val_fraction}
    total = sum(component.weight for component in components)
    targets = {name: total * value for name, value in fractions.items()}
    counts = dict.fromkeys(SPLITS, 0)
    patch_total = sum(len(component.patches) for component in components)
    patch_targets = {name: patch_total * value for name, value in fractions.items()}
    patch_counts = dict.fromkeys(SPLITS, 0)
    assigned: dict[str, str] = {}
    ordered = sorted(
        components,
        key=lambda row: (-row.weight, _stable_digest("order-v1", split_seed, row.component_id)),
    )
    for component in ordered:
        candidates = []
        for name in SPLITS:
            proposed = dict(counts)
            proposed[name] += component.weight
            proposed_patches = dict(patch_counts)
            proposed_patches[name] += len(component.patches)
            candidates.append((
                _assignment_penalty(proposed, targets),
                _assignment_penalty(proposed_patches, patch_targets),
                _stable_digest("tie-v1", split_seed, component.component_id, name),
                name,
            ))
        name = min(candidates)[3]
        assigned[component.component_id] = name
        counts[name] += component.weight
        patch_counts[name] += len(component.patches)

    # With at least three components, ensure every requested split is present.
    by_id = {component.component_id: component for component in components}
    for empty in [name for name in SPLITS if counts[name] == 0]:
        moves = []
        for component_id, donor in assigned.items():
            if sum(value == donor for value in assigned.values()) <= 1:
                continue
            component = by_id[component_id]
            proposed = dict(counts)
            proposed[donor] -= component.weight
            proposed[empty] += component.weight
            proposed_patches = dict(patch_counts)
            proposed_patches[donor] -= len(component.patches)
            proposed_patches[empty] += len(component.patches)
            moves.append((
                _assignment_penalty(proposed, targets),
                _assignment_penalty(proposed_patches, patch_targets),
                _stable_digest("repair-v1", split_seed, component_id, empty),
                component_id, donor,
            ))
        if not moves:
            break
        _, _, _, component_id, donor = min(moves)
        weight = by_id[component_id].weight
        assigned[component_id] = empty
        counts[donor] -= weight
        counts[empty] += weight
        patch_counts[donor] -= len(by_id[component_id].patches)
        patch_counts[empty] += len(by_id[component_id].patches)
    return assigned


def assign_components(
    components: Sequence[Component], *, train_fraction: float = 0.6,
    val_fraction: float = 0.2, split_seed: int = 20_260_101,
) -> dict[str, str]:
    """Assign whole components, stratified by arbitrary region, with a fixed seed."""
    if not (0 < train_fraction < 1 and 0 < val_fraction < 1 and train_fraction + val_fraction < 1):
        raise ValueError("Require positive train/val/test fractions whose sum is one.")
    if isinstance(split_seed, bool) or not isinstance(split_seed, int) or not 0 <= split_seed < 2**64:
        raise ValueError("split_seed must be an unsigned 64-bit integer.")
    grouped: dict[str, list[Component]] = defaultdict(list)
    for component in components:
        grouped[component.region].append(component)
    assigned: dict[str, str] = {}
    for region in sorted(grouped):
        regional = grouped[region]
        if len(regional) < len(SPLITS):
            raise ValueError(
                f"{region} has only {len(regional)} independent shot/block components. "
                "At least three are required; use smaller blocks or broader spatial coverage."
            )
        regional_assignment = _assign_one_region(regional, train_fraction, val_fraction, split_seed)
        missing = [name for name in SPLITS if name not in regional_assignment.values()]
        if missing:
            raise ValueError(f"{region} has empty split(s) after grouped assignment: {missing}")
        assigned.update(regional_assignment)
    return assigned


def _manifest_rows(
    records: Sequence[PatchRecord], components: Sequence[Component],
    shot_to_component: Mapping[int, str], block_to_component: Mapping[str, str],
    assignments: Mapping[str, str],
) -> tuple[list[dict], list[dict]]:
    component_by_id = {component.component_id: component for component in components}
    shot_pixels: Counter[int] = Counter()
    shot_patches: dict[int, set[str]] = defaultdict(set)
    shot_blocks: dict[int, set[str]] = defaultdict(set)
    shot_regions: dict[int, set[str]] = defaultdict(set)
    patch_rows = []
    for record in records:
        component_id = block_to_component[record.block_id]
        split = assignments[component_id]
        for shot, count in zip(record.shots, record.shot_pixel_counts):
            if shot_to_component[shot] != component_id:
                raise AssertionError("Internal shot/block component mismatch.")
            shot_pixels[shot] += count
            shot_patches[shot].add(record.patch_id)
            shot_blocks[shot].add(record.block_id)
            shot_regions[shot].add(record.region)
        patch_rows.append({
            "schema_version": SCHEMA_VERSION,
            "patch_id": record.patch_id,
            "region": record.region,
            "block_id": record.block_id,
            "component_id": component_id,
            "split": split,
            "shot_numbers": [str(value) for value in record.shots],
            "valid_pixel_count": record.valid_label_pixels,
        })
    shot_rows = []
    for shot in sorted(shot_pixels):
        component_id = shot_to_component[shot]
        component = component_by_id[component_id]
        if shot_regions[shot] != {component.region}:
            raise AssertionError("Internal shot region mismatch.")
        shot_rows.append({
            "schema_version": SCHEMA_VERSION,
            "shot_number": str(shot),
            "region": component.region,
            "split": assignments[component_id],
            "component_id": component_id,
            "block_ids": sorted(shot_blocks[shot]),
            "patch_ids": sorted(shot_patches[shot]),
            "valid_pixel_count": shot_pixels[shot],
        })
    patch_rows.sort(key=lambda row: row["patch_id"])
    return shot_rows, patch_rows


def assert_no_leakage(shot_rows: Sequence[Mapping], patch_rows: Sequence[Mapping]) -> dict:
    """Raise on cross-split shot, block, component, or full-patch overlap."""
    valid_splits = set(SPLITS)
    shot_splits: dict[str, set[str]] = defaultdict(set)
    shot_regions: dict[str, set[str]] = defaultdict(set)
    component_splits: dict[str, set[str]] = defaultdict(set)
    block_splits: dict[str, set[str]] = defaultdict(set)
    patch_splits: dict[str, set[str]] = defaultdict(set)
    shot_row_by_id: dict[str, Mapping] = {}
    for row in shot_rows:
        shot = str(row["shot_number"])
        split = str(row["split"])
        if split not in valid_splits or not shot.isdecimal() or int(shot) <= 0:
            raise ValueError(f"Invalid shot manifest row: {row}")
        if shot in shot_row_by_id:
            raise ValueError(f"Duplicate shot manifest row: {shot}")
        shot_row_by_id[shot] = row
        shot_splits[shot].add(split)
        shot_regions[shot].add(str(row["region"]))
        component_splits[str(row["component_id"])].add(split)
        for block in row["block_ids"]:
            block_splits[str(block)].add(split)
    for row in patch_rows:
        patch = str(row["patch_id"])
        split = str(row["split"])
        if split not in valid_splits:
            raise ValueError(f"Invalid patch manifest row: {row}")
        patch_splits[patch].add(split)
        component_splits[str(row["component_id"])].add(split)
        block_splits[str(row["block_id"])].add(split)
        for shot_value in row["shot_numbers"]:
            shot = str(shot_value)
            if shot not in shot_row_by_id:
                raise ValueError(f"Patch {patch} references missing shot {shot}.")
            shot_row = shot_row_by_id[shot]
            if str(shot_row["split"]) != split or str(shot_row["region"]) != str(row["region"]):
                raise ValueError(f"Patch {patch} and shot {shot} disagree on split or region.")
    overlaps = {
        "shots": sorted(key for key, names in shot_splits.items() if len(names) > 1),
        "cross_region_shots": sorted(key for key, names in shot_regions.items() if len(names) > 1),
        "components": sorted(key for key, names in component_splits.items() if len(names) > 1),
        "blocks": sorted(key for key, names in block_splits.items() if len(names) > 1),
        "patches": sorted(key for key, names in patch_splits.items() if len(names) > 1),
    }
    bad = {key: values[:10] for key, values in overlaps.items() if values}
    if bad:
        raise ValueError(f"Leakage detected: {bad}")
    return {
        "shot_overlap": 0,
        "cross_region_shot_overlap": 0,
        "component_overlap": 0,
        "spatial_block_overlap": 0,
        "patch_overlap": 0,
        "checked_shots": len(shot_rows),
        "checked_patches": len(patch_rows),
    }


def _write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True,
                               allow_nan=False) + "\n", encoding="utf-8")


def _write_jsonl(path: Path, rows: Iterable[Mapping]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(_canonical_json(dict(row)) + "\n")


def _read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON in {path}:{line_number}") from exc
    return rows


def _counts(shot_rows: Sequence[Mapping], patch_rows: Sequence[Mapping]) -> dict:
    result: dict[str, dict] = {}
    regions = sorted({str(row["region"]) for row in shot_rows})
    for region in regions:
        result[region] = {}
        for split in SPLITS:
            regional_shots = [row for row in shot_rows if row["region"] == region and row["split"] == split]
            regional_patches = [row for row in patch_rows if row["region"] == region and row["split"] == split]
            result[region][split] = {
                "unique_shots": len(regional_shots),
                "patches": len(regional_patches),
                "valid_label_pixels": sum(int(row["valid_pixel_count"]) for row in regional_shots),
                "components": len({row["component_id"] for row in regional_shots}),
                "spatial_blocks": len({block for row in regional_shots for block in row["block_ids"]}),
            }
    return result


def plan_manifests(
    data_root: str | Path, *, split_crs: str = "EPSG:32648",
    block_size_m: float = 10_000.0, block_origin_x_m: float = 0.0,
    block_origin_y_m: float = 0.0, train_fraction: float = 0.6,
    val_fraction: float = 0.2, split_seed: int = 20_260_101,
    max_agbd: float | None = 500.0, allow_missing_shot_ids: bool = False,
) -> tuple[list[dict], list[dict], dict]:
    """Compute and validate assignments in memory; used by build and dry-run."""
    records, scan_summary = scan_processed_data(
        data_root, split_crs=split_crs, block_size_m=block_size_m,
        block_origin_x_m=block_origin_x_m, block_origin_y_m=block_origin_y_m,
        max_agbd=max_agbd, allow_missing_shot_ids=allow_missing_shot_ids,
    )
    components, shot_to_component, block_to_component = build_components(records)
    assignments = assign_components(
        components, train_fraction=train_fraction, val_fraction=val_fraction,
        split_seed=split_seed,
    )
    shot_rows, patch_rows = _manifest_rows(
        records, components, shot_to_component, block_to_component, assignments
    )
    checks = assert_no_leakage(shot_rows, patch_rows)
    summary = {
        "schema_version": SCHEMA_VERSION,
        "policy": {
            "assignment_unit": "complete_input_patch",
            "grouping": ["exact_uint64_shot_number", "projected_spatial_block"],
            "cross_region_duplicate_shots": "fatal",
            "existing_manifest_overwrite": "forbidden",
            "model_seed_independent": True,
        },
        "configuration": {
            "split_crs": rasterio.crs.CRS.from_user_input(split_crs).to_string(),
            "block_size_m": block_size_m,
            "block_origin_x_m": block_origin_x_m,
            "block_origin_y_m": block_origin_y_m,
            "train_fraction": train_fraction,
            "val_fraction": val_fraction,
            "test_fraction": 1.0 - train_fraction - val_fraction,
            "split_seed": split_seed,
            "max_agbd": max_agbd,
            "allow_missing_shot_ids": allow_missing_shot_ids,
        },
        "source": scan_summary,
        "counts": _counts(shot_rows, patch_rows),
        "checks": checks,
    }
    return shot_rows, patch_rows, summary


def build_manifest_directory(
    data_root: str | Path, output_dir: str | Path, *, split_crs: str = "EPSG:32648",
    block_size_m: float = 10_000.0, block_origin_x_m: float = 0.0,
    block_origin_y_m: float = 0.0, train_fraction: float = 0.6,
    val_fraction: float = 0.2, split_seed: int = 20_260_101,
    max_agbd: float | None = 500.0, allow_missing_shot_ids: bool = False,
) -> dict:
    """Create deterministic manifests; existing files are never overwritten."""
    output = Path(output_dir).expanduser().resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(
            f"Manifest directory is not empty: {output}. Validation/test membership is immutable; "
            "run check or choose a new versioned directory."
        )
    shot_rows, patch_rows, summary = plan_manifests(
        data_root, split_crs=split_crs, block_size_m=block_size_m,
        block_origin_x_m=block_origin_x_m, block_origin_y_m=block_origin_y_m,
        train_fraction=train_fraction, val_fraction=val_fraction, split_seed=split_seed,
        max_agbd=max_agbd, allow_missing_shot_ids=allow_missing_shot_ids,
    )
    output.mkdir(parents=True, exist_ok=True)
    _write_jsonl(output / "all_shots.jsonl", shot_rows)
    _write_jsonl(output / "patches.jsonl", patch_rows)
    for split, filename in SPLIT_FILENAMES.items():
        _write_jsonl(output / filename, (row for row in shot_rows if row["split"] == split))
    _write_json(output / "summary.json", summary)
    immutable = ["all_shots.jsonl", "patches.jsonl", *SPLIT_FILENAMES.values(), "summary.json"]
    _write_json(output / "manifest.lock.json", {
        "schema_version": SCHEMA_VERSION,
        "purpose": "Locks fixed validation/test membership and all supporting assignments.",
        "sha256": {name: _sha256(output / name) for name in sorted(immutable)},
    })
    validate_manifest_directory(output)
    return summary


def validate_manifest_directory(manifest_dir: str | Path) -> dict:
    """Verify checksums, exact split subsets, and every leakage invariant."""
    directory = Path(manifest_dir).expanduser().resolve()
    lock_path = directory / "manifest.lock.json"
    if not lock_path.is_file():
        raise FileNotFoundError(f"Missing manifest lock: {lock_path}")
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    for name, expected in lock.get("sha256", {}).items():
        path = directory / name
        if not path.is_file():
            raise FileNotFoundError(f"Locked manifest file is missing: {path}")
        actual = _sha256(path)
        if actual != expected:
            raise ValueError(f"Locked manifest changed: {path} (expected {expected}, got {actual})")
    shot_rows = _read_jsonl(directory / "all_shots.jsonl")
    patch_rows = _read_jsonl(directory / "patches.jsonl")
    checks = assert_no_leakage(shot_rows, patch_rows)
    for split, filename in SPLIT_FILENAMES.items():
        subset = _read_jsonl(directory / filename)
        expected = [row for row in shot_rows if row["split"] == split]
        if subset != expected:
            raise ValueError(f"{filename} does not exactly match the locked {split} subset.")
    summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    if summary.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"Unsupported manifest schema: {summary.get('schema_version')}")
    if summary.get("checks") != checks:
        raise ValueError("Saved leakage-check summary does not match the manifests.")
    actual_counts = _counts(shot_rows, patch_rows)
    if summary.get("counts") != actual_counts:
        raise ValueError("Saved split counts do not match the manifests.")
    return {"status": "ok", "checks": checks, "counts": actual_counts}


def verify_against_source(manifest_dir: str | Path, data_root: str | Path) -> dict:
    """Prove that current arrays still match the immutable manifest source."""
    directory = Path(manifest_dir).expanduser().resolve()
    validation = validate_manifest_directory(directory)
    summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    config = summary["configuration"]
    _, scan_summary = scan_processed_data(
        data_root, split_crs=config["split_crs"], block_size_m=config["block_size_m"],
        block_origin_x_m=config["block_origin_x_m"], block_origin_y_m=config["block_origin_y_m"],
        max_agbd=config["max_agbd"], allow_missing_shot_ids=config["allow_missing_shot_ids"],
    )
    expected = summary["source"]["source_fingerprint_sha256"]
    actual = scan_summary["source_fingerprint_sha256"]
    if actual != expected:
        raise ValueError(f"Processed source changed since manifest creation: expected {expected}, got {actual}")
    validation["source_fingerprint_sha256"] = actual
    return validation


def _add_planning_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--split-crs", default="EPSG:32648")
    parser.add_argument("--block-size-m", type=float, default=10_000.0)
    parser.add_argument("--block-origin-x-m", type=float, default=0.0)
    parser.add_argument("--block-origin-y-m", type=float, default=0.0)
    parser.add_argument("--train-fraction", type=float, default=0.6)
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--split-seed", type=int, default=20_260_101)
    parser.add_argument("--max-agbd", type=float, default=500.0)
    parser.add_argument("--no-max-agbd", action="store_true")
    parser.add_argument(
        "--allow-missing-shot-ids", action="store_true",
        help="Exclude valid labels with nonpositive shot IDs instead of failing (not recommended).",
    )


def _planning_kwargs(args: argparse.Namespace) -> dict:
    return {
        "split_crs": args.split_crs,
        "block_size_m": args.block_size_m,
        "block_origin_x_m": args.block_origin_x_m,
        "block_origin_y_m": args.block_origin_y_m,
        "train_fraction": args.train_fraction,
        "val_fraction": args.val_fraction,
        "split_seed": args.split_seed,
        "max_agbd": None if args.no_max_agbd else args.max_agbd,
        "allow_missing_shot_ids": args.allow_missing_shot_ids,
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    build = subparsers.add_parser("build", help="Create a new immutable manifest directory.")
    _add_planning_arguments(build)
    build.add_argument("--output-dir", required=True, type=Path)
    dry_run = subparsers.add_parser("dry-run", help="Compute and validate assignments without writing files.")
    _add_planning_arguments(dry_run)
    check = subparsers.add_parser("check", help="Validate a lock and optionally current source arrays.")
    check.add_argument("--manifest-dir", required=True, type=Path)
    check.add_argument("--data-root", type=Path, help="Also verify the processed-source fingerprint.")
    return parser


def main() -> None:
    args = _parser().parse_args()
    if args.command == "build":
        result = build_manifest_directory(args.data_root, args.output_dir, **_planning_kwargs(args))
    elif args.command == "dry-run":
        _, _, result = plan_manifests(args.data_root, **_planning_kwargs(args))
    else:
        result = (verify_against_source(args.manifest_dir, args.data_root)
                  if args.data_root is not None else validate_manifest_directory(args.manifest_dir))
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
