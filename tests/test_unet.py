"""U-Net keeps dense alignment, sparse-label gradients and checkpoint semantics."""
import tempfile
import unittest
from pathlib import Path

import torch

from lightning_model import DepthAnythingV2Module
from model.unet import UNetRegressor


class UNetTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)

    def test_sensor_shapes_odd_grids_and_finite_gradients(self):
        for channels in (2,12,14):
            model = UNetRegressor(channels)
            image = torch.randn(1,channels,252,252)
            prediction = model(image)
            self.assertEqual(tuple(prediction.shape),(1,252,252))
            self.assertTrue(torch.isfinite(prediction).all())
            self.assertTrue((prediction >= 0).all())
            # GEDI supervises only sparse locations; their loss must reach the encoder.
            loss = (prediction[:,20:23,31:34]-1.5).square().mean()
            loss.backward()
            self.assertGreater(model.encoder[0][0].weight.grad.abs().sum().item(),0)

    def test_checkpoint_roundtrip_uses_recorded_unet_width(self):
        parameters = dict(architecture="unet",in_channels=2,image_size=252,target_scale=100.,
                          train_target_mean=50.,train_mean_valid_pixels=9.,unet_base_channels=8)
        model = DepthAnythingV2Module(**parameters).eval()
        image = torch.randn(1,2,35,37)
        expected = model._predict(image,(35,37))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"model.ckpt"
            torch.save({"state_dict":model.state_dict(),"hyper_parameters":dict(model.hparams)},path)
            state = torch.load(path,weights_only=True)
            restored = DepthAnythingV2Module(**state["hyper_parameters"]).eval()
            restored.load_state_dict(state["state_dict"],strict=True)
            torch.testing.assert_close(expected,restored._predict(image,(35,37)),rtol=0,atol=0)

    def test_unet_rejects_accidental_pretraining(self):
        with self.assertRaisesRegex(ValueError,"initialized from scratch"):
            DepthAnythingV2Module(architecture="unet",use_huggingface=True,train_mean_valid_pixels=1.)


if __name__ == "__main__":
    unittest.main()
