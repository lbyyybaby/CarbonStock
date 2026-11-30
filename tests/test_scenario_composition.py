"""Tests for fixed within-region and direct-transfer scenario composition."""
from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from dataset.build_split_manifests import build_manifest_directory
from dataset.compose_scenarios import (
    build_scenario_directory,
    plan_scenario,
    validate_scenario_directory,
)


def _write_region(root: Path, region: str, shot_offset: int) -> None:
    directory = root / "VietNam" / region / "2021_2022"
    for folder in ("gedi", "input_valid_mask", "shot_number", "metadata"):
        (directory / folder).mkdir(parents=True, exist_ok=True)
    for index in range(9):
        name = f"p{index:03d}"
        np.save(directory / "gedi" / f"{name}.npy", np.array([[10, 20]], dtype=np.float32))
        np.save(directory / "input_valid_mask" / f"{name}.npy", np.ones((1, 2), dtype=np.bool_))
        np.save(
            directory / "shot_number" / f"{name}.npy",
            np.array([[shot_offset + index * 2 + 1, shot_offset + index * 2 + 2]], dtype=np.int64),
        )
        left = index * 100.0
        metadata = {
            "country_id": "VietNam", "province_id": region,
            "crs": {"value": "EPSG:32648"},
            "bounds": {"left": left, "right": left + 20, "bottom": 0, "top": 20},
        }
        (directory / "metadata" / f"{name}.json").write_text(json.dumps(metadata), encoding="utf-8")
    # Retain an unlabeled input patch for training-only normalization.
    name = "p999"
    np.save(directory / "gedi" / f"{name}.npy", np.full((1, 2), np.nan, dtype=np.float32))
    np.save(directory / "input_valid_mask" / f"{name}.npy", np.ones((1, 2), dtype=np.bool_))
    np.save(directory / "shot_number" / f"{name}.npy", np.zeros((1, 2), dtype=np.int64))
    metadata = {
        "country_id": "VietNam", "province_id": region,
        "crs": {"value": "EPSG:32648"},
        "bounds": {"left": 900.0, "right": 920.0, "bottom": 0, "top": 20},
    }
    (directory / "metadata" / f"{name}.json").write_text(json.dumps(metadata), encoding="utf-8")


def _base(root: Path, regions: tuple[str, ...]) -> Path:
    data = root / "processed"
    for index, region in enumerate(regions, start=1):
        _write_region(data, region, index * 100_000)
    manifest = root / "base"
    build_manifest_directory(data, manifest, block_size_m=100, split_seed=1234)
    return manifest


class ScenarioCompositionTest(unittest.TestCase):
    def test_within_region_is_locked_and_byte_reproducible(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            base = _base(root, ("CaMau", "CanGio"))
            first, second = root / "within1", root / "within2"
            summary = build_scenario_directory(base, first, "within", region="VietNam/CaMau")
            build_scenario_directory(base, second, "within", region="VietNam/CaMau")
            self.assertEqual(validate_scenario_directory(first, base)["status"], "ok")
            self.assertEqual((first / "scenario.jsonl").read_bytes(), (second / "scenario.jsonl").read_bytes())
            self.assertEqual((first / "summary.json").read_bytes(), (second / "summary.json").read_bytes())
            self.assertEqual(summary["specification"]["test_regions"], ["VietNam/CaMau"])
            rows = [json.loads(line) for line in (first / "scenario.jsonl").read_text().splitlines()]
            self.assertEqual(len(rows), 20)
            self.assertTrue(all(row["scenario_split"] == row["base_split"]
                                for row in rows if row["region"] == "VietNam/CaMau"))
            self.assertTrue(all(row["scenario_split"] == "excluded"
                                for row in rows if row["region"] == "VietNam/CanGio"))
            (first / "scenario.jsonl").write_text(
                (first / "scenario.jsonl").read_text(encoding="utf-8") + "\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "Locked scenario changed"):
                validate_scenario_directory(first, base)

    def test_direct_transfer_uses_source_train_val_and_target_test(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            base = _base(root, ("CaMau", "CanGio"))
            rows, summary = plan_scenario(
                base, "transfer", source_region="VietNam/CaMau", target_region="VietNam/CanGio"
            )
            roles = {(row["region"], row["scenario_split"]) for row in rows
                     if row["scenario_split"] != "excluded"}
            self.assertEqual(roles, {
                ("VietNam/CaMau", "train"), ("VietNam/CaMau", "val"),
                ("VietNam/CanGio", "test"),
            })
            self.assertEqual(summary["checks"]["shot_overlap"], 0)
            with self.assertRaisesRegex(ValueError, "distinct"):
                plan_scenario(base, "transfer", source_region="VietNam/CaMau", target_region="VietNam/CaMau")
            with self.assertRaisesRegex(ValueError, "Unknown"):
                plan_scenario(base, "within", region="VietNam/Unknown")

if __name__ == "__main__":
    unittest.main()
