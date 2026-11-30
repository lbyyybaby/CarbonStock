"""Regression checks for saved-run sensor selection during evaluation."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from dataset.sentinel_gedi import GediSentinelDataset, PatchPair


class AnalysisSensorModeTest(unittest.TestCase):
    def test_saved_s1_indices_reproduce_two_channel_input(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for folder in ("input", "gedi", "input_valid_mask"):
                (root / folder).mkdir()
            name = "patch.npy"
            image = np.stack(
                [np.full((3, 3), channel, dtype=np.float32) for channel in range(14)]
            )
            target = np.full((3, 3), 42, dtype=np.float32)
            valid = np.ones((3, 3), dtype=np.bool_)
            np.save(root / "input" / name, image)
            np.save(root / "gedi" / name, target)
            np.save(root / "input_valid_mask" / name, valid)
            pair = PatchPair(
                "region", name, root / "input" / name, root / "gedi" / name,
                root / "input_valid_mask" / name, root / "metadata.json",
                (0, 0, 30, 30), 9,
            )

            dataset = GediSentinelDataset(
                [pair], mean=np.array([12, 13], dtype=np.float32),
                std=np.ones(2, dtype=np.float32), input_band_indices=[12, 13],
            )
            sample = dataset[0]
            self.assertEqual(tuple(sample["image"].shape), (2, 3, 3))
            np.testing.assert_array_equal(sample["image"], np.zeros((2, 3, 3)))

    def test_missing_indices_cannot_silently_evaluate_selected_stats(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for folder in ("input", "gedi", "input_valid_mask"):
                (root / folder).mkdir()
            name = "patch.npy"
            np.save(root / "input" / name, np.ones((14, 2, 2), dtype=np.float32))
            np.save(root / "gedi" / name, np.ones((2, 2), dtype=np.float32))
            np.save(root / "input_valid_mask" / name, np.ones((2, 2), dtype=np.bool_))
            pair = PatchPair(
                "region", name, root / "input" / name, root / "gedi" / name,
                root / "input_valid_mask" / name, root / "metadata.json",
                (0, 0, 20, 20), 4,
            )
            dataset = GediSentinelDataset(
                [pair], mean=np.zeros(2, dtype=np.float32),
                std=np.ones(2, dtype=np.float32),
            )
            with self.assertRaisesRegex(ValueError, "Selected input bands"):
                dataset[0]


if __name__ == "__main__":
    unittest.main()
