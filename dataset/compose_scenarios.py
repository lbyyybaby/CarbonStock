"""Compose the fixed within-region and direct-transfer paper scenarios.

The input is a locked directory produced by ``dataset.build_split_manifests``.
This module never creates a new split: it retains fixed base membership for
used rows and marks every unused base row ``excluded``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Mapping, Sequence

from .build_split_manifests import SCHEMA_VERSION as BASE_SCHEMA_VERSION
from .build_split_manifests import validate_manifest_directory


SCENARIO_SCHEMA_VERSION = 1
SCENARIO_TYPES = ("within", "transfer")
ACTIVE_SPLITS = ("train", "val", "test")
SCENARIO_SPLITS = (*ACTIVE_SPLITS, "excluded")


def _canonical_json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON in {path}:{line_number}") from exc
            if not isinstance(value, dict):
                raise ValueError(f"Expected an object in {path}:{line_number}")
            rows.append(value)
    return rows


def _write_json(path: Path, value: object) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _write_jsonl(path: Path, rows: Sequence[Mapping]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(_canonical_json(dict(row)) + "\n")


def _base_lock_sha256(manifest_dir: Path) -> str:
    lock = manifest_dir / "manifest.lock.json"
    if not lock.is_file():
        raise FileNotFoundError(f"Missing base manifest lock: {lock}")
    return _sha256(lock)


def _safe_locked_path(directory: Path, name: str) -> Path:
    relative = Path(name)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"Unsafe path in scenario lock: {name!r}.")
    path = (directory / relative).resolve()
    path.relative_to(directory)
    return path


def _normalise_region(value: str | None, available: set[str], option: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{option} must be a non-empty region ID.")
    region = value.strip()
    if region not in available:
        raise ValueError(f"Unknown {option} {region!r}; available regions are {sorted(available)}.")
    return region


def _scenario_spec(
    available: set[str], scenario_type: str, *, region: str | None,
    source_region: str | None, target_region: str | None,
) -> dict:
    if scenario_type not in SCENARIO_TYPES:
        raise ValueError(f"scenario_type must be one of {SCENARIO_TYPES}.")
    if scenario_type == "within":
        selected = _normalise_region(region, available, "region")
        return {
            "type": "within", "train_regions": [selected],
            "validation_regions": [selected], "test_regions": [selected],
        }
    source = _normalise_region(source_region, available, "source region")
    target = _normalise_region(target_region, available, "target region")
    if source == target:
        raise ValueError("Direct transfer requires distinct source and target regions.")
    return {
        "type": "transfer", "source_region": source, "target_region": target,
        "train_regions": [source], "validation_regions": [source],
        "test_regions": [target],
    }


def _compose_rows(base_rows: Sequence[Mapping], spec: Mapping) -> list[dict]:
    allowed = {
        "train": set(spec["train_regions"]),
        "val": set(spec["validation_regions"]),
        "test": set(spec["test_regions"]),
    }
    rows: list[dict] = []
    for base in base_rows:
        base_split = str(base.get("split"))
        region = str(base.get("region"))
        scenario_split = base_split if base_split in ACTIVE_SPLITS and region in allowed[base_split] else "excluded"
        row = dict(base)
        row["base_schema_version"] = row.pop("schema_version", BASE_SCHEMA_VERSION)
        row.pop("split", None)
        row["scenario_schema_version"] = SCENARIO_SCHEMA_VERSION
        row["base_split"] = base_split
        row["scenario_split"] = scenario_split
        rows.append(row)
    rows.sort(key=lambda item: str(item["patch_id"]))
    return rows


def assert_scenario_no_leakage(rows: Sequence[Mapping]) -> dict:
    """Check active scenario splits for shot, block, component, and patch overlap."""
    memberships: dict[str, dict[str, set[str]]] = {
        name: defaultdict(set) for name in ("shots", "blocks", "components", "patches")
    }
    seen_patch_rows: set[str] = set()
    for row in rows:
        split = str(row.get("scenario_split"))
        base_split = str(row.get("base_split"))
        if split not in SCENARIO_SPLITS or base_split not in ACTIVE_SPLITS:
            raise ValueError(f"Invalid base/scenario split in row: {row}")
        if split != "excluded" and split != base_split:
            raise ValueError(f"Scenario row changes fixed base membership: {row}")
        patch = str(row.get("patch_id"))
        if not patch or patch in seen_patch_rows:
            raise ValueError(f"Duplicate or empty scenario patch ID: {patch!r}")
        seen_patch_rows.add(patch)
        shots = row.get("shot_numbers")
        if not isinstance(shots, list):
            raise ValueError(f"Scenario patch has invalid shot_numbers: {patch}")
        valid_pixel_count = int(row.get("valid_pixel_count", -1))
        if valid_pixel_count < 0 or (valid_pixel_count > 0 and not shots):
            raise ValueError(f"Scenario patch has inconsistent labels/shot_numbers: {patch}")
        if split == "excluded":
            continue
        memberships["patches"][patch].add(split)
        memberships["blocks"][str(row.get("block_id"))].add(split)
        memberships["components"][str(row.get("component_id"))].add(split)
        for shot in shots:
            value = str(shot)
            if not value.isdecimal() or int(value) <= 0:
                raise ValueError(f"Invalid shot number {shot!r} in {patch}.")
            memberships["shots"][value].add(split)
    overlaps = {
        name: sorted(key for key, values in groups.items() if len(values) > 1)
        for name, groups in memberships.items()
    }
    bad = {name: values[:10] for name, values in overlaps.items() if values}
    if bad:
        raise ValueError(f"Scenario leakage detected: {bad}")
    return {
        "shot_overlap": 0, "spatial_block_overlap": 0,
        "component_overlap": 0, "patch_overlap": 0,
        "checked_active_shots": len(memberships["shots"]),
        "checked_base_patches": len(rows),
        "checked_active_patches": len(memberships["patches"]),
    }


def _counts(rows: Sequence[Mapping]) -> dict:
    result: dict[str, dict] = {}
    regions = sorted({str(row["region"]) for row in rows})
    for region in regions:
        result[region] = {}
        for split in SCENARIO_SPLITS:
            subset = [row for row in rows if row["region"] == region and row["scenario_split"] == split]
            result[region][split] = {
                "patches": len(subset),
                "unique_shots": len({str(shot) for row in subset for shot in row["shot_numbers"]}),
                "valid_label_pixels": sum(int(row["valid_pixel_count"]) for row in subset),
                "spatial_blocks": len({str(row["block_id"]) for row in subset}),
                "components": len({str(row["component_id"]) for row in subset}),
            }
    return result


def plan_scenario(
    manifest_dir: str | Path, scenario_type: str, *, region: str | None = None,
    source_region: str | None = None, target_region: str | None = None,
) -> tuple[list[dict], dict]:
    """Compose one scenario from every row of an immutable base manifest."""
    base = Path(manifest_dir).expanduser().resolve()
    validate_manifest_directory(base)
    base_rows = _read_jsonl(base / "patches.jsonl")
    if not base_rows:
        raise ValueError("The base patch manifest is empty.")
    available = {str(row.get("region")) for row in base_rows}
    if "None" in available or "" in available:
        raise ValueError("Every base manifest row must have a region.")
    spec = _scenario_spec(
        available, scenario_type, region=region, source_region=source_region,
        target_region=target_region,
    )
    rows = _compose_rows(base_rows, spec)
    checks = assert_scenario_no_leakage(rows)
    split_counts = {split: sum(row["scenario_split"] == split for row in rows) for split in ACTIVE_SPLITS}
    missing = [split for split, count in split_counts.items() if count == 0]
    if missing:
        raise ValueError(f"Scenario has no patch rows for split(s) {missing}.")
    summary = {
        "scenario_schema_version": SCENARIO_SCHEMA_VERSION,
        "base_schema_version": BASE_SCHEMA_VERSION,
        "base_manifest_lock_sha256": _base_lock_sha256(base),
        "specification": spec,
        "policy": {
            "membership": "select_or_exclude_locked_base_rows",
            "all_base_patch_rows_present": True,
            "validation_membership_changed": False,
            "test_membership_changed": False,
            "model_seed_independent": True,
        },
        "counts": _counts(rows),
        "checks": checks,
    }
    return rows, summary


def build_scenario_directory(
    manifest_dir: str | Path, output_dir: str | Path, scenario_type: str, **kwargs: object,
) -> dict:
    """Write a deterministic, checksum-locked scenario without overwriting files."""
    output = Path(output_dir).expanduser().resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Scenario directory is not empty: {output}")
    rows, summary = plan_scenario(manifest_dir, scenario_type, **kwargs)
    output.mkdir(parents=True, exist_ok=True)
    _write_jsonl(output / "scenario.jsonl", rows)
    _write_json(output / "summary.json", summary)
    _write_json(output / "scenario.lock.json", {
        "scenario_schema_version": SCENARIO_SCHEMA_VERSION,
        "sha256": {
            "scenario.jsonl": _sha256(output / "scenario.jsonl"),
            "summary.json": _sha256(output / "summary.json"),
        },
    })
    validate_scenario_directory(output, manifest_dir)
    return summary


def validate_scenario_directory(
    scenario_dir: str | Path, manifest_dir: str | Path | None = None,
) -> dict:
    """Validate scenario checksums and optionally prove its exact base selection."""
    directory = Path(scenario_dir).expanduser().resolve()
    lock_path = directory / "scenario.lock.json"
    if not lock_path.is_file():
        raise FileNotFoundError(f"Missing scenario lock: {lock_path}")
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    if lock.get("scenario_schema_version") != SCENARIO_SCHEMA_VERSION:
        raise ValueError("Unsupported scenario lock schema.")
    hashes = lock.get("sha256")
    if not isinstance(hashes, Mapping) or not hashes:
        raise ValueError("Scenario lock requires a nonempty sha256 mapping.")
    for name, expected in hashes.items():
        if not isinstance(name, str) or not isinstance(expected, str) or len(expected) != 64:
            raise ValueError(f"Invalid scenario checksum entry: {name!r}.")
        path = _safe_locked_path(directory, name)
        if not path.is_file():
            raise FileNotFoundError(f"Locked scenario file is missing: {path}")
        actual = _sha256(path)
        if actual != expected:
            raise ValueError(f"Locked scenario changed: {path}")
    rows = _read_jsonl(directory / "scenario.jsonl")
    summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    if summary.get("scenario_schema_version") != SCENARIO_SCHEMA_VERSION:
        raise ValueError("Unsupported scenario summary schema.")
    checks = assert_scenario_no_leakage(rows)
    if summary.get("checks") != checks or summary.get("counts") != _counts(rows):
        raise ValueError("Saved scenario counts/checks disagree with its rows.")
    if manifest_dir is not None:
        spec = summary.get("specification", {})
        expected_rows, expected_summary = plan_scenario(
            manifest_dir, str(spec.get("type")),
            region=(spec.get("train_regions") or [None])[0] if spec.get("type") == "within" else None,
            source_region=spec.get("source_region"), target_region=spec.get("target_region"),
        )
        if rows != expected_rows or summary != expected_summary:
            raise ValueError("Scenario is not the exact selection from the supplied base manifest.")
    return {"status": "ok", "checks": checks, "counts": _counts(rows)}


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    build = subparsers.add_parser("build", help="Compose and lock one scenario.")
    build.add_argument("--manifest-dir", required=True, type=Path)
    build.add_argument("--output-dir", required=True, type=Path)
    build.add_argument("--type", required=True, choices=SCENARIO_TYPES)
    build.add_argument("--region")
    build.add_argument("--source-region")
    build.add_argument("--target-region")
    check = subparsers.add_parser("check", help="Validate a scenario and optional base proof.")
    check.add_argument("--scenario-dir", required=True, type=Path)
    check.add_argument("--manifest-dir", type=Path)
    return parser


def main() -> None:
    args = _parser().parse_args()
    if args.command == "build":
        result = build_scenario_directory(
            args.manifest_dir, args.output_dir, args.type, region=args.region,
            source_region=args.source_region, target_region=args.target_region,
        )
    else:
        result = validate_scenario_directory(args.scenario_dir, args.manifest_dir)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
