"""Checks for fixed Vietnam validation and deferred Indonesia statistics isolation."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from dataset.build_independent_test_manifest import build_independent_test_manifest
from dataset.build_vn_training_manifest import audit_footprints, build_vn_training_manifest
from dataset.sentinel_gedi import (
    GediSentinelDataModule, IndependentGediDataModule, load_training_statistics,
)
from dataset.split_manifest import load_patch_assignments


BANDS = [f"S2_{name}" for name in ("B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B9", "B11", "B12")]
BANDS += ["S1_VV", "S1_VH"]


def write_json(path, payload):
    path.write_text(json.dumps(payload, sort_keys=True) + "\n", encoding="utf-8")


def lock(directory):
    paths = sorted(path for path in directory.iterdir() if path.name != "manifest.lock.json")
    write_json(directory / "manifest.lock.json", {"sha256": {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in paths
    }})


def write_patch(root, province, name, value, target, shot, x, country="VietNam", crs="EPSG:32648"):
    folder = root / province / "2021_2022"
    for kind in ("input", "gedi", "input_valid_mask", "metadata", "shot_number"):
        (folder / kind).mkdir(parents=True, exist_ok=True)
    np.save(folder / "input" / f"{name}.npy", np.full((14, 2, 2), value, dtype=np.float32))
    np.save(folder / "gedi" / f"{name}.npy", np.full((2, 2), target, dtype=np.float32))
    np.save(folder / "input_valid_mask" / f"{name}.npy", np.ones((2, 2), dtype=np.bool_))
    np.save(folder / "shot_number" / f"{name}.npy", np.full((2, 2), shot, dtype=np.uint64))
    write_json(folder / "metadata" / f"{name}.json", {
        "country_id": country, "province_id": province, "bands": {"input": BANDS},
        "crs": crs, "bounds": {"left": x, "bottom": 1000000, "right": x+20, "top": 1000020},
        "target": "agbd", "target_units": "Mg/ha", "label_product": "GEDI_L4A",
    })
    return f"{province}/2021_2022/{name}.npy"


def make_base(root):
    base = root / "base"
    base.mkdir()
    processed = root / "vn"
    rows, shots = [], []
    for region_index, region in enumerate(("CaMau", "CanGio")):
        for index, split in enumerate(("train", "val", "test")):
            shot = 1000 + 10*region_index + index
            x = 500000 + 10000*index + 100000*region_index
            patch_id = write_patch(processed, region, split, (1, 999, 3)[index], (10, 100, 30)[index], shot, x)
            block = f"VietNam/{region}|x{int((x+10)//2520):+d}|y{int(1000010//2520):+d}"
            component = f"component-{shot}"
            rows.append({"schema_version": 1, "patch_id": patch_id, "region": f"VietNam/{region}",
                         "block_id": block, "component_id": component, "shot_numbers": [str(shot)],
                         "valid_pixel_count": 4, "split": split})
            shots.append({"schema_version": 1, "shot_number": str(shot), "region": f"VietNam/{region}",
                          "block_ids": [block], "component_id": component, "patch_ids": [patch_id],
                          "valid_pixel_count": 4, "split": split})
    for name, values in (("patches.jsonl", rows), ("all_shots.jsonl", shots),
                         ("train.jsonl", [r for r in shots if r["split"] == "train"]),
                         ("validation.jsonl", [r for r in shots if r["split"] == "val"]),
                         ("test.jsonl", [r for r in shots if r["split"] == "test"])):
        (base / name).write_text("".join(json.dumps(row) + "\n" for row in values), encoding="utf-8")
    write_json(base / "summary.json", {"configuration": {"split_crs": "EPSG:32648", "block_size_m": 2520,
                                                        "max_agbd": 500}})
    lock(base)
    return base, processed


class VietnamTrainingProtocolTest(unittest.TestCase):
    def test_merge_preserves_exact_validation_and_checks_raw_inventory(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            base, processed = make_base(root)
            original = {p.name: p.read_bytes() for p in base.iterdir()}
            output = root / "combined"
            summary = build_vn_training_manifest(base, output, data_root=processed, require_no_footprint_overlap=True)
            self.assertEqual(original, {p.name: p.read_bytes() for p in base.iterdir()})
            self.assertEqual((output / "validation.jsonl").read_bytes(), original["validation.jsonl"])
            assignments, audit = load_patch_assignments(output, required_splits=("train", "val"))
            self.assertEqual(audit["patch_counts"], {"train": 4, "val": 2, "test": 0, "excluded": 0})
            self.assertEqual(summary["checks"]["processed_shot_arrays_verified"], 6)
            self.assertEqual(summary["checks"]["shot_overlap"], 0)
            self.assertEqual(summary["footprint_audit"]["positive_area_overlap_pairs"], 0)
            self.assertEqual(assignments["CaMau/2021_2022/test.npy"]["source_split"], "test")
            with self.assertRaisesRegex(ValueError, "no test patches"):
                load_patch_assignments(output)
            with self.assertRaises(FileExistsError):
                build_vn_training_manifest(base, output)

    def test_trainval_fit_never_uses_validation_and_export_is_reusable(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            base, processed = make_base(root)
            output = root / "combined"
            build_vn_training_manifest(base, output)
            module = GediSentinelDataModule(
                str(processed), expected_input_bands=BANDS, split_manifest_dir=output,
                allow_empty_test=True, max_agbd=500,
            )
            module.setup("fit")
            np.testing.assert_allclose(module.normalization_mean, 2)
            np.testing.assert_allclose(module.normalization_std, 1)
            self.assertEqual(module.train_target_mean, 20)
            self.assertEqual(module.target_scale, 30)
            with self.assertRaisesRegex(ValueError, "No independent test"):
                module.setup("test")
            with self.assertRaisesRegex(ValueError, "No independent test"):
                module.test_dataloader()
            statistics_path = root / "training_statistics.json"
            module.export_training_statistics(statistics_path)
            stats = load_training_statistics(statistics_path)
            self.assertEqual(stats["training_region_ids"], ["VietNam/CaMau", "VietNam/CanGio"])
            self.assertEqual(stats["training_shot_numbers"], ["1000", "1002", "1010", "1012"])
            self.assertEqual(stats["validation_shot_numbers"], ["1001", "1011"])
            indonesia = root / "id"
            write_patch(indonesia, "Papua", "test", 5000, 40, 9000, 500000,
                        country="Indonesia", crs="EPSG:32752")
            independent_manifest = root / "independent"
            metadata_path = indonesia / "Papua/2021_2022/metadata/test.json"
            metadata = json.loads(metadata_path.read_text())
            metadata["bands"]["input"] = list(reversed(BANDS))
            write_json(metadata_path, metadata)
            with self.assertRaisesRegex(ValueError, "input band order"):
                build_independent_test_manifest(indonesia, statistics_path, independent_manifest)
            self.assertFalse(independent_manifest.exists())
            self.assertFalse(list(root.glob(".independent-manifest-*")))
            metadata["bands"]["input"] = BANDS
            write_json(metadata_path, metadata)
            with patch("dataset.sentinel_gedi.compute_channel_stats", side_effect=AssertionError("test statistics fitted")), \
                 patch("dataset.sentinel_gedi.compute_target_stats", side_effect=AssertionError("test labels fitted")):
                build_independent_test_manifest(indonesia, statistics_path, independent_manifest)
                independent = IndependentGediDataModule(indonesia, statistics_path, independent_manifest)
                independent.setup("test")
            self.assertEqual(independent.target_scale, 30)
            np.testing.assert_allclose(independent.normalization_mean, 2)
            np.testing.assert_allclose(independent.test_dataset[0]["image"], 4998)
            with self.assertRaisesRegex(ValueError, "fit is forbidden"):
                independent.setup("fit")
            np.save(indonesia / "Papua/2021_2022/shot_number/test.npy", np.full((2, 2), 9001, dtype=np.uint64))
            with self.assertRaisesRegex(ValueError, "shot array differs"):
                IndependentGediDataModule(indonesia, statistics_path, independent_manifest).setup("test")
            altered = json.loads(statistics_path.read_text())
            altered["normalization_mean"][0] = 800
            write_json(statistics_path, altered)
            with self.assertRaisesRegex(ValueError, "checksum"):
                load_training_statistics(statistics_path)

    def test_footprint_overlap_is_exposed_without_resampling_validation(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            base, processed = make_base(root)
            output = root / "combined"
            build_vn_training_manifest(base, output)
            assignments, _ = load_patch_assignments(output, required_splits=("train", "val"))
            path = processed / "CaMau/2021_2022/metadata/val.json"
            metadata = json.loads(path.read_text())
            metadata["bounds"] = {"left": 500010, "bottom": 1000000, "right": 500030, "top": 1000020}
            write_json(path, metadata)
            audit = audit_footprints(list(assignments.values()), processed)
            self.assertEqual(audit["status"], "overlap_detected")
            self.assertEqual(audit["positive_area_overlap_pairs"], 1)
            self.assertEqual(audit["minimum_train_val_footprint_gap_m"], 0)

    def test_independent_builder_rejects_vietnam_shot_reuse(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            base, processed = make_base(root)
            output = root / "combined"
            build_vn_training_manifest(base, output)
            module = GediSentinelDataModule(str(processed), expected_input_bands=BANDS,
                                            split_manifest_dir=output, allow_empty_test=True, max_agbd=500)
            module.setup("fit")
            statistics = root / "statistics.json"
            module.export_training_statistics(statistics)
            indonesia = root / "id"
            write_patch(indonesia, "Papua", "test", 1, 40, 1001, 500000,
                        country="Indonesia", crs="EPSG:32752")
            with self.assertRaisesRegex(ValueError, "shares Vietnam shot IDs"):
                build_independent_test_manifest(indonesia, statistics, root / "independent")

    def test_exported_footprints_include_unlabeled_normalization_inputs(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            base, processed = make_base(root)
            np.save(processed / "CaMau/2021_2022/gedi/train.npy", np.full((2, 2), np.nan, dtype=np.float32))
            for name in ("patches.jsonl", "all_shots.jsonl", "train.jsonl"):
                rows = [json.loads(line) for line in (base / name).read_text().splitlines()]
                if name == "patches.jsonl":
                    for row in rows:
                        if row["patch_id"] == "CaMau/2021_2022/train.npy":
                            row.update(shot_numbers=[], valid_pixel_count=0)
                else:
                    rows = [row for row in rows if row["shot_number"] != "1000"]
                (base / name).write_text("".join(json.dumps(row)+"\n" for row in rows), encoding="utf-8")
            lock(base)
            output = root / "combined"
            build_vn_training_manifest(base, output, data_root=processed)
            module = GediSentinelDataModule(str(processed), expected_input_bands=BANDS,
                                            split_manifest_dir=output, allow_empty_test=True, max_agbd=500)
            module.setup("fit")
            self.assertEqual(len(module.train_dataset), 3)
            stats = module.export_training_statistics(root / "statistics.json")
            self.assertEqual(len(stats["training_patch_ids"]), 4)
            self.assertEqual(len(stats["vietnam_fit_footprints_wgs84"]), 6)


if __name__ == "__main__":
    unittest.main()
