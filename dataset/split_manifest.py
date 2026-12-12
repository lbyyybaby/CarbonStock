"""Load immutable patch assignments for the training data module."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Mapping, Sequence


SPLITS = ("train", "val", "test", "excluded")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _safe_locked_path(directory: Path, name: str) -> Path:
    relative = Path(name)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"Unsafe path in manifest lock: {name!r}.")
    path = (directory / relative).resolve()
    path.relative_to(directory)
    return path


def _validate_lock(directory: Path) -> tuple[Path, dict]:
    locks = [
        path for path in (directory / "scenario.lock.json", directory / "manifest.lock.json")
        if path.is_file()
    ]
    if len(locks) != 1:
        raise ValueError(
            f"Expected exactly one scenario.lock.json or manifest.lock.json in {directory}; "
            f"found {len(locks)}."
        )
    lock_path = locks[0]
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    hashes = lock.get("sha256")
    if not isinstance(hashes, Mapping) or not hashes:
        raise ValueError(f"{lock_path}: require a nonempty sha256 mapping.")
    for name, expected in hashes.items():
        if not isinstance(name, str) or not isinstance(expected, str) or len(expected) != 64:
            raise ValueError(f"{lock_path}: invalid checksum entry {name!r}.")
        path = _safe_locked_path(directory, name)
        if not path.is_file():
            raise FileNotFoundError(f"Locked manifest file is missing: {path}")
        actual = _sha256(path)
        if actual != expected:
            raise ValueError(
                f"Locked manifest changed: {path} (expected {expected}, got {actual})"
            )
    return lock_path, lock


def _read_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON in {path}:{line_number}.") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number}: expected a JSON object.")
            rows.append(row)
    if not rows:
        raise ValueError(f"Patch assignment manifest is empty: {path}")
    return rows


def load_patch_assignments(
    manifest_dir: str | Path, *, required_splits: Sequence[str] = ("train", "val", "test"),
) -> tuple[dict[str, dict], dict]:
    """Verify a lock and return exact patch-to-split assignments.

    Base manifests use ``patches.jsonl`` and ``split``. Composed experiment
    scenarios use ``scenario.jsonl`` and ``scenario_split`` while retaining
    the immutable base split in a separate field.
    """
    directory = Path(manifest_dir).expanduser().resolve()
    if not directory.is_dir():
        raise FileNotFoundError(f"Split manifest directory not found: {directory}")
    lock_path, lock = _validate_lock(directory)
    candidates = [
        path for path in (directory / "scenario.jsonl", directory / "patches.jsonl")
        if path.is_file()
    ]
    if len(candidates) != 1:
        raise ValueError(
            f"Expected exactly one scenario.jsonl or patches.jsonl in {directory}; "
            f"found {len(candidates)}."
        )
    rows_path = candidates[0]
    if rows_path.name not in lock["sha256"]:
        raise ValueError(f"Patch assignment file is not protected by {lock_path.name}: {rows_path.name}")
    assignments: dict[str, dict] = {}
    split_key = "scenario_split" if rows_path.name == "scenario.jsonl" else "split"
    for line_number, row in enumerate(_read_jsonl(rows_path), start=1):
        patch_id = row.get("patch_id")
        split = row.get(split_key)
        if not isinstance(patch_id, str) or not patch_id.endswith(".npy"):
            raise ValueError(f"{rows_path}:{line_number}: invalid patch_id {patch_id!r}.")
        if split not in SPLITS:
            raise ValueError(f"{rows_path}:{line_number}: invalid {split_key} {split!r}.")
        if patch_id in assignments:
            raise ValueError(f"Duplicate patch assignment: {patch_id}")
        assignments[patch_id] = {**row, "split": split}
    counts = {
        name: sum(row["split"] == name for row in assignments.values())
        for name in SPLITS
    }
    if any(name not in SPLITS for name in required_splits):
        raise ValueError(f"Unknown required split: {required_splits!r}.")
    for required in required_splits:
        if counts[required] == 0:
            raise ValueError(f"Manifest scenario has no {required} patches.")
    return assignments, {
        "manifest_dir": str(directory),
        "assignment_file": rows_path.name,
        "assignment_sha256": _sha256(rows_path),
        "lock_file": lock_path.name,
        "patch_counts": counts,
        "required_splits": list(required_splits),
    }


def split_patch_pairs(
    pairs: Sequence[object], manifest_dir: str | Path,
    *, required_splits: Sequence[str] = ("train", "val", "test"),
) -> tuple[dict[str, list], dict]:
    """Match a complete discovered patch inventory to locked assignments."""
    assignments, audit = load_patch_assignments(manifest_dir, required_splits=required_splits)
    by_id = {}
    for pair in pairs:
        patch_id = getattr(pair, "patch_id", None)
        if not isinstance(patch_id, str) or patch_id in by_id:
            raise ValueError(f"Discovered invalid or duplicate patch ID: {patch_id!r}.")
        by_id[patch_id] = pair
    missing_from_data = sorted(set(assignments) - set(by_id))
    missing_from_manifest = sorted(set(by_id) - set(assignments))
    if missing_from_data or missing_from_manifest:
        raise ValueError(
            "Manifest/data patch inventory mismatch: "
            f"missing_from_data={missing_from_data[:10]}, "
            f"missing_from_manifest={missing_from_manifest[:10]}."
        )
    split = {name: [] for name in SPLITS}
    count_mismatches = []
    for patch_id, pair in by_id.items():
        row = assignments[patch_id]
        expected = row.get("valid_pixel_count")
        current = int(getattr(pair, "valid_pixels"))
        if expected is not None and int(expected) != current:
            count_mismatches.append((patch_id, int(expected), current))
        split[row["split"]].append(pair)
    if count_mismatches:
        raise ValueError(
            "Manifest label counts disagree with current masks/max_agbd; "
            f"examples={count_mismatches[:10]}."
        )
    return split, {
        "axis": "immutable_shot_spatial_block_manifest",
        "split_scope": "manifest",
        "buffer_m": None,
        "manifest": audit,
    }
