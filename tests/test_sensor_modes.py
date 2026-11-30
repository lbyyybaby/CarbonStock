"""Regression checks for name-driven Sentinel sensor ablations."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from dataset.sentinel_gedi import (
    GediSentinelDataModule,
    GediSentinelDataset,
    PatchPair,
    compute_channel_stats,
    sensor_band_selection,
)


CANONICAL_BANDS = [
    "S2_B1", "S2_B2", "S2_B3", "S2_B4", "S2_B5", "S2_B6",
    "S2_B7", "S2_B8", "S2_B8A", "S2_B9", "S2_B11", "S2_B12",
    "S1_VV", "S1_VH",
]


class SensorBandSelectionTest(unittest.TestCase):
    def test_selection_uses_names_in_stored_order(self):
        bands = ["S1_VH", "S2_B2", "S1_VV", "S2_B1"]

        mode, indices, names = sensor_band_selection("S1", bands, len(bands))

        self.assertEqual(mode, "s1")
        self.assertEqual(indices, (0, 2))
        self.assertEqual(names, ("S1_VH", "S1_VV"))

    def test_supported_modes_have_expected_model_widths(self):
        expected = {"s1": 2, "s2": 12, "s1_s2": 14}
        for mode, channels in expected.items():
            module = GediSentinelDataModule(
                data_root="unused", expected_channels=14,
                expected_input_bands=CANONICAL_BANDS, sensor_mode=mode,
                split_manifest_dir="unused",
            )
            self.assertEqual(module.input_channels, channels)

    def test_alias_and_invalid_mode(self):
        self.assertEqual(sensor_band_selection("S1+S2", CANONICAL_BANDS, 14)[0], "s1_s2")
        with self.assertRaisesRegex(ValueError, "sensor_mode"):
            sensor_band_selection("rgb", CANONICAL_BANDS, 14)


class SensorDatasetTest(unittest.TestCase):
    def test_stats_and_loading_select_bands_but_keep_common_valid_mask(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            image_path = root / "input.npy"
            target_path = root / "gedi.npy"
            mask_path = root / "input_valid_mask.npy"
            # An unused S2 value is non-finite at [0, 1]. The common full-input
            # mask must exclude that target for every sensor ablation.
            image = np.array(
                [
                    [[1.0, np.nan], [3.0, 5.0]],
                    [[10.0, 20.0], [30.0, 50.0]],
                    [[2.0, 4.0], [6.0, 8.0]],
                    [[100.0, 200.0], [300.0, 500.0]],
                ],
                dtype=np.float32,
            )
            target = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
            np.save(image_path, image)
            np.save(target_path, target)
            np.save(mask_path, np.ones((2, 2), dtype=np.bool_))
            pair = PatchPair(
                region="region", name="patch.npy", sentinel_path=image_path,
                gedi_path=target_path, input_valid_mask_path=mask_path,
                metadata_path=root / "metadata.json", bounds=(0.0, 0.0, 2.0, 2.0),
                valid_pixels=3,
            )

            s1_indices = (1, 3)
            s1_mean, s1_std = compute_channel_stats([pair], 4, s1_indices)
            all_mean, all_std = compute_channel_stats([pair], 4)
            np.testing.assert_allclose(s1_mean, [30.0, 300.0])
            np.testing.assert_allclose(s1_std, np.std([[10.0, 30.0, 50.0],
                                                       [100.0, 300.0, 500.0]], axis=1))

            s1_item = GediSentinelDataset(
                [pair], s1_mean, s1_std, input_band_indices=s1_indices
            )[0]
            all_item = GediSentinelDataset([pair], all_mean, all_std)[0]

            self.assertEqual(tuple(s1_item["image"].shape), (2, 2, 2))
            self.assertEqual(tuple(all_item["image"].shape), (4, 2, 2))
            np.testing.assert_array_equal(s1_item["valid_mask"], all_item["valid_mask"])
            self.assertFalse(bool(s1_item["valid_mask"][0, 1]))
            np.testing.assert_allclose(s1_item["image"][:, 0, 1], 0.0)

    def test_ablation_loader_requires_saved_band_indices(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            image_path = root / "input.npy"
            target_path = root / "gedi.npy"
            mask_path = root / "input_valid_mask.npy"
            np.save(image_path, np.ones((4, 2, 2), dtype=np.float32))
            np.save(target_path, np.ones((2, 2), dtype=np.float32))
            np.save(mask_path, np.ones((2, 2), dtype=np.bool_))
            pair = PatchPair(
                region="region", name="patch.npy", sentinel_path=image_path,
                gedi_path=target_path, input_valid_mask_path=mask_path,
                metadata_path=root / "metadata.json", bounds=(0.0, 0.0, 2.0, 2.0),
                valid_pixels=4,
            )
            dataset = GediSentinelDataset(
                [pair], np.zeros(2, dtype=np.float32), np.ones(2, dtype=np.float32)
            )
            with self.assertRaisesRegex(ValueError, "input_band_indices"):
                dataset[0]


if __name__ == "__main__":
    unittest.main()
