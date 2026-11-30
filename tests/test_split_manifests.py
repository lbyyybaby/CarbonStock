"""Regression tests for immutable shot/spatial-block manifests."""
from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from dataset.build_split_manifests import (
    Component,
    assign_components,
    build_manifest_directory,
    validate_manifest_directory,
    verify_against_source,
)


def _write_patch(root: Path, region: str, index: int, shots: tuple[int, int]) -> None:
    directory = root / "VietNam" / region / "2021_2022"
    for folder in ("gedi", "input_valid_mask", "shot_number", "metadata"):
        (directory / folder).mkdir(parents=True, exist_ok=True)
    name = f"p{index:03d}"
    target = np.array([[10 + index, 20 + index], [np.nan, np.nan]], dtype=np.float32)
    valid = np.ones((2, 2), dtype=np.bool_)
    shot_array = np.array([[shots[0], shots[1]], [0, 0]], dtype=np.int64)
    np.save(directory / "gedi" / f"{name}.npy", target)
    np.save(directory / "input_valid_mask" / f"{name}.npy", valid)
    np.save(directory / "shot_number" / f"{name}.npy", shot_array)
    left = index * 100.0
    metadata = {
        "country_id": "VietNam",
        "province_id": region,
        "crs": {"value": "EPSG:32648"},
        "bounds": {"left": left, "right": left + 20, "bottom": 0, "top": 20},
    }
    (directory / "metadata" / f"{name}.json").write_text(json.dumps(metadata), encoding="utf-8")


def _populate(root: Path, region: str = "CaMau", count: int = 9) -> None:
    for index in range(count):
        # Shot 999 bridges the first two otherwise distinct 100 m blocks.
        first = 999 if index in (0, 1) else 10_000 + index
        _write_patch(root, region, index, (first, 20_000 + index))


def _write_unlabeled_patch(root: Path, region: str, index: int) -> None:
    directory = root / "VietNam" / region / "2021_2022"
    for folder in ("gedi", "input_valid_mask", "shot_number", "metadata"):
        (directory / folder).mkdir(parents=True, exist_ok=True)
    name = f"p{index:03d}"
    np.save(directory / "gedi" / f"{name}.npy", np.full((2, 2), np.nan, dtype=np.float32))
    np.save(directory / "input_valid_mask" / f"{name}.npy", np.ones((2, 2), dtype=np.bool_))
    np.save(directory / "shot_number" / f"{name}.npy", np.zeros((2, 2), dtype=np.int64))
    left = index * 100.0
    metadata = {
        "country_id": "VietNam", "province_id": region,
        "crs": {"value": "EPSG:32648"},
        "bounds": {"left": left, "right": left + 20, "bottom": 0, "top": 20},
    }
    (directory / "metadata" / f"{name}.json").write_text(
        json.dumps(metadata), encoding="utf-8"
    )


class SplitManifestTest(unittest.TestCase):
    def test_largest_component_is_allocated_to_majority_training_split(self):
        components = [
            Component(f"c{index}", "VietNam/Small", (f"b{index}",),
                      tuple(range(offset, offset + size)), (f"p{index}.npy",))
            for index, (offset, size) in enumerate(((1, 60), (100, 20), (200, 20)))
        ]
        assigned = assign_components(
            components, train_fraction=0.6, val_fraction=0.2, split_seed=42
        )
        self.assertEqual(assigned["c0"], "train")
        self.assertEqual(set(assigned.values()), {"train", "val", "test"})

    def test_reproducible_locked_manifests_and_no_overlap(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            data = root / "processed"
            _populate(data)
            _write_unlabeled_patch(data, "CaMau", 9)
            first, second = root / "m1", root / "m2"
            kwargs = dict(block_size_m=100, split_seed=1234, max_agbd=500)
            summary = build_manifest_directory(data, first, **kwargs)
            build_manifest_directory(data, second, **kwargs)

            self.assertEqual(validate_manifest_directory(first)["status"], "ok")
            self.assertEqual(verify_against_source(first, data)["status"], "ok")
            self.assertEqual(summary["checks"]["shot_overlap"], 0)
            self.assertEqual(summary["checks"]["spatial_block_overlap"], 0)
            self.assertEqual(summary["checks"]["patch_overlap"], 0)
            for name in (
                "all_shots.jsonl", "patches.jsonl", "train.jsonl",
                "validation.jsonl", "test.jsonl", "summary.json", "manifest.lock.json",
            ):
                self.assertEqual((first / name).read_bytes(), (second / name).read_bytes())

            rows = [json.loads(line) for line in (first / "patches.jsonl").read_text().splitlines()]
            split_by_patch = {row["patch_id"]: row["split"] for row in rows}
            self.assertEqual(
                split_by_patch["VietNam/CaMau/2021_2022/p000.npy"],
                split_by_patch["VietNam/CaMau/2021_2022/p001.npy"],
            )
            self.assertIn("VietNam/CaMau/2021_2022/p009.npy", split_by_patch)
            unlabeled = next(row for row in rows if row["patch_id"].endswith("p009.npy"))
            self.assertEqual(unlabeled["valid_pixel_count"], 0)
            self.assertEqual(unlabeled["shot_numbers"], [])

    def test_lock_detects_changed_validation_membership(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            data, output = root / "processed", root / "manifests"
            _populate(data)
            build_manifest_directory(data, output, block_size_m=100)
            validation = output / "validation.jsonl"
            validation.write_text(validation.read_text(encoding="utf-8") + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Locked manifest changed"):
                validate_manifest_directory(output)

    def test_cross_region_duplicate_shot_is_fatal(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            data = root / "processed"
            _populate(data, "CaMau")
            _populate(data, "CanGio")
            with self.assertRaisesRegex(ValueError, "more than one region"):
                build_manifest_directory(data, root / "manifests", block_size_m=100)

    def test_missing_shot_id_is_fatal_by_default(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            data = root / "processed"
            _populate(data)
            path = data / "VietNam" / "CaMau" / "2021_2022" / "shot_number" / "p002.npy"
            shots = np.load(path)
            shots[0, 0] = 0
            np.save(path, shots)
            with self.assertRaisesRegex(ValueError, "missing/nonpositive shot IDs"):
                build_manifest_directory(data, root / "manifests", block_size_m=100)


if __name__ == "__main__":
    unittest.main()
