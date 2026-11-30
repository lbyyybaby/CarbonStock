"""Manifest storage routing and preservation of existing locked releases."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from experiments.data import prepare_release


class PrepareReleaseTest(unittest.TestCase):
    def test_new_release_stores_manifests_with_data(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data_root = root / "data" / "CarbonStock"
            processed_release = root / "outputs" / "q2-next"
            with patch.object(prepare_release, "DATA_ROOT", data_root), \
                 patch.object(prepare_release, "repair", return_value={}) as repair, \
                 patch.object(prepare_release, "matched", return_value={
                     "train_shots_per_region": 1,
                     "matched_agbd_bin_counts_per_region": [1, 0, 0, 0],
                 }) as matched, redirect_stdout(StringIO()):
                prepare_release.main([
                    "--raw-root", str(root / "raw"),
                    "--original-data", str(root / "original"),
                    "--output-root", str(processed_release),
                ])
            manifests = data_root / "manifests" / "q2-next"
            self.assertEqual(repair.call_args.args[-1], manifests / "base_q2")
            self.assertEqual(len(matched.call_args_list), 3)
            for call, seed in zip(matched.call_args_list, (42, 43, 44)):
                self.assertEqual(call.args[1], manifests / "base_q2")
                self.assertEqual(call.args[3], manifests / f"base_matched_seed{seed}")
                self.assertEqual(call.args[2], processed_release / f"matched_seed{seed}" / "VietNam")

    def test_explicit_manifest_root_supports_custom_storage(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifests = root / "custom" / "manifests"
            with patch.object(prepare_release, "repair", return_value={}) as repair, \
                 patch.object(prepare_release, "matched", return_value={
                     "train_shots_per_region": 1,
                     "matched_agbd_bin_counts_per_region": [1, 0, 0, 0],
                 }), redirect_stdout(StringIO()):
                prepare_release.main([
                    "--raw-root", str(root / "raw"),
                    "--original-data", str(root / "original"),
                    "--output-root", str(root / "release"),
                    "--manifest-root", str(manifests),
                ])
            self.assertEqual(repair.call_args.args[-1], manifests / "base_q2")

    def test_existing_manifest_release_is_rejected_before_data_work(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifests = root / "manifests"
            manifests.mkdir()
            lock = manifests / "manifest.lock.json"
            original = b'{"preserve": "existing split"}\n'
            lock.write_bytes(original)
            with patch.object(prepare_release, "repair") as repair, \
                 patch.object(prepare_release, "matched") as matched:
                with self.assertRaisesRegex(FileExistsError, "Manifest release already exists"):
                    prepare_release.main([
                        "--raw-root", str(root / "raw"),
                        "--original-data", str(root / "original"),
                        "--output-root", str(root / "release"),
                        "--manifest-root", str(manifests),
                    ])
            repair.assert_not_called()
            matched.assert_not_called()
            self.assertEqual(lock.read_bytes(), original)
            self.assertFalse((root / "release").exists())


if __name__ == "__main__":
    unittest.main()
