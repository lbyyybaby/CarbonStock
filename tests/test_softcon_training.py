"""Check Lightning integration, optimizer coverage and offline checkpoint restore."""
import tempfile
import unittest
from pathlib import Path

import torch
from hydra import compose, initialize_config_dir

from lightning_model import DepthAnythingV2Module


class SoftConTrainingTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)

    def test_full_configs_use_only_vietnam_and_defer_test(self):
        with initialize_config_dir(config_dir=str(Path(__file__).resolve().parents[1] / "configs"), version_base=None):
            for name in ("softcon_vit_dpt", "softcon_resnet_unet",
                         "softcon_vit_dpt_partial", "softcon_resnet_unet_partial"):
                config = compose(config_name=name)
                self.assertFalse(config.run_test)
                self.assertTrue(config.dataset.allow_empty_test)
                self.assertTrue(config.dataset.data_root.endswith("processed/VietNam"))
                self.assertTrue(config.dataset.split_manifest_dir.endswith("vn_softcon_v1"))
                self.assertTrue(config.model.pretrained)
                self.assertEqual(config.model.encoder_mode, "partial" if name.endswith("_partial") else "frozen")

    def test_optimizer_covers_trainable_parameters_once_with_separate_encoder_lr(self):
        for mode in ("frozen", "partial"):
            model = DepthAnythingV2Module(
                architecture="softcon_resnet_unet", pretrained=False, image_size=56,
                decoder_channels=8, encoder_mode=mode, lr=3e-4,
                encoder_lr_factor=0.1, train_mean_valid_pixels=2.,
            )
            optimizer = model.configure_optimizers()["optimizer"]
            ids = [id(p) for group in optimizer.param_groups for p in group["params"]]
            self.assertEqual(len(ids), len(set(ids)))
            self.assertEqual(set(ids), {id(p) for p in model.parameters() if p.requires_grad})
            self.assertEqual(len(optimizer.param_groups), 2 if mode == "partial" else 1)
            if mode == "partial":
                self.assertAlmostEqual(optimizer.param_groups[1]["lr"], 3e-5)

    def test_strict_checkpoint_restore_needs_no_pretrained_download(self):
        model = DepthAnythingV2Module(
            architecture="softcon_vit_dpt", pretrained=False, image_size=56,
            decoder_channels=8, encoder_mode="partial", target_scale=100.,
            train_target_mean=50., train_mean_valid_pixels=2.,
        ).eval()
        image = torch.randn(1, 14, 56, 56)
        with torch.no_grad():
            expected = model._predict(image, (53, 51))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trained.ckpt"
            torch.save({"state_dict": model.state_dict(), "hyper_parameters": dict(model.hparams)}, path)
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
            restored = DepthAnythingV2Module(**checkpoint["hyper_parameters"]).eval()
            restored.load_state_dict(checkpoint["state_dict"], strict=True)
            with torch.no_grad():
                actual = restored._predict(image, (53, 51))
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
