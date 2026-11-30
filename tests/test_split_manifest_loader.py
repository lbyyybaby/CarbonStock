"""Checks for locked manifest consumption by the training pipeline."""

from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path

from dataset.split_manifest import load_patch_assignments, split_patch_pairs


@dataclass
class Pair:
    patch_id: str
    valid_pixels: int


def _write_manifest(directory: Path, rows: list[dict], *, scenario: bool = False) -> None:
    directory.mkdir()
    name = "scenario.jsonl" if scenario else "patches.jsonl"
    path = directory / name
    path.write_text(
        "".join(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n" for row in rows),
        encoding="utf-8",
    )
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    lock_name = "scenario.lock.json" if scenario else "manifest.lock.json"
    (directory / lock_name).write_text(
        json.dumps({"sha256": {name: digest}}), encoding="utf-8"
    )


class SplitManifestLoaderTest(unittest.TestCase):
    def test_base_manifest_matches_complete_inventory(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary) / "manifest"
            rows = [
                {"patch_id": f"region/p{index}.npy", "split": split,
                 "valid_pixel_count": count}
                for index, (split, count) in enumerate(
                    (("train", 3), ("val", 2), ("test", 1), ("excluded", 0))
                )
            ]
            _write_manifest(directory, rows)
            pairs = [Pair(row["patch_id"], row["valid_pixel_count"]) for row in rows]
            split, audit = split_patch_pairs(pairs, directory)
            self.assertEqual({name: len(values) for name, values in split.items()},
                             {"train": 1, "val": 1, "test": 1, "excluded": 1})
            self.assertEqual(audit["split_scope"], "manifest")

    def test_scenario_split_and_lock_are_enforced(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary) / "manifest"
            rows = [
                {"patch_id": f"region/p{index}.npy", "base_split": base,
                 "scenario_split": scenario, "valid_pixel_count": count}
                for index, (base, scenario, count) in enumerate((
                    ("train", "train", 3), ("val", "val", 2),
                    ("test", "test", 1), ("train", "excluded", 0),
                ))
            ]
            _write_manifest(directory, rows, scenario=True)
            assignments, _ = load_patch_assignments(directory)
            self.assertEqual(assignments["region/p3.npy"]["split"], "excluded")
            (directory / "scenario.jsonl").write_text("{}\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Locked manifest changed"):
                load_patch_assignments(directory)

    def test_inventory_or_label_change_is_fatal(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary) / "manifest"
            rows = [
                {"patch_id": f"region/{name}.npy", "split": split,
                 "valid_pixel_count": count}
                for name, split, count in (("a", "train", 3), ("b", "val", 2), ("c", "test", 1))
            ]
            _write_manifest(directory, rows)
            with self.assertRaisesRegex(ValueError, "inventory mismatch"):
                split_patch_pairs([Pair("region/a.npy", 3)], directory)
            with self.assertRaisesRegex(ValueError, "label counts disagree"):
                split_patch_pairs(
                    [Pair("region/a.npy", 99), Pair("region/b.npy", 2), Pair("region/c.npy", 1)],
                    directory,
                )


if __name__ == "__main__":
    unittest.main()
