"""SoftCon spatial alignment, named-band transfer and fine-tuning contracts."""
import unittest

import torch
from torch import nn

from model.softcon_fusion import (
    DUAL_S2_ARCHITECTURE, INPUT_BANDS, S2_SR_BANDS, S2_TOA_BANDS, SoftConFusionRegressor, adapt_input_conv,
)


class SoftConFusionTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)

    def test_b10_adaptation_preserves_named_kernels_and_zero_b10_response(self):
        # A deliberate noncanonical order catches hard-coded positional drops.
        source = tuple(reversed(S2_TOA_BANDS))
        conv = nn.Conv2d(13, 4, 3, padding=1)
        adapted = adapt_input_conv(conv, source, S2_SR_BANDS)
        x12 = torch.randn(2, 12, 17, 19)
        x13 = torch.zeros(2, 13, 17, 19)
        for index, band in enumerate(S2_SR_BANDS):
            x13[:, source.index(band)] = x12[:, index]
            torch.testing.assert_close(adapted.weight[:, index], conv.weight[:, source.index(band)], rtol=0, atol=0)
        torch.testing.assert_close(adapted(x12), conv(x13), rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(adapted.bias, conv.bias, rtol=0, atol=0)

    def test_frozen_real_encoders_preserve_252_alignment_and_decoder_gradients(self):
        for architecture in ("softcon_vit_dpt", "softcon_resnet_unet"):
            with self.subTest(architecture=architecture):
                model = SoftConFusionRegressor(architecture, pretrained=False, decoder_channels=16).train()
                prediction = model(torch.randn(1, 14, 252, 252))
                self.assertEqual(tuple(prediction.shape), (1, 252, 252))
                self.assertTrue(torch.isfinite(prediction).all())
                self.assertTrue((prediction >= 0).all())
                (prediction[:, 51:54, 71:75] - 1.7).square().mean().backward()
                self.assertTrue(all(parameter.grad is None for parameter in model.encoder_parameters()))
                self.assertGreater(sum(parameter.grad.abs().sum().item() for parameter in model.decoder_parameters()
                                       if parameter.grad is not None), 0)
                self.assertFalse(model.s1_encoder.training)
                self.assertFalse(model.s2_encoder.training)
                if architecture == "softcon_vit_dpt":
                    self.assertEqual(tuple(model.s2_encoder.pos_embed.shape), (1, 325, 384))
                else:
                    self.assertTrue(all(not module.training for module in model.s1_encoder.modules()
                                        if isinstance(module, nn.BatchNorm2d)))

    def test_partial_mode_reaches_both_sensor_last_stages_and_freezes_stems_and_bn(self):
        for architecture in ("softcon_vit_dpt", "softcon_resnet_unet"):
            with self.subTest(architecture=architecture):
                model = SoftConFusionRegressor(architecture, pretrained=False, decoder_channels=16,
                                               encoder_mode="partial", image_size=56).train()
                if architecture == "softcon_resnet_unet":
                    before = model.s1_encoder.bn1.running_mean.clone()
                output = model(torch.randn(1, 14, 56, 56))
                (output[:, 20:24, 29:34] - 2.0).square().mean().backward()
                for encoder in (model.s1_encoder, model.s2_encoder):
                    stage = encoder.blocks[-1] if architecture == "softcon_vit_dpt" else encoder.layer4
                    self.assertGreater(sum(parameter.grad.abs().sum().item() for parameter in stage.parameters()
                                           if parameter.grad is not None), 0)
                    stem = encoder.patch_embed.proj if architecture == "softcon_vit_dpt" else encoder.conv1
                    self.assertIsNone(stem.weight.grad)
                if architecture == "softcon_resnet_unet":
                    torch.testing.assert_close(before, model.s1_encoder.bn1.running_mean, rtol=0, atol=0)
                    self.assertTrue(all(not module.training for module in model.s1_encoder.modules()
                                        if isinstance(module, nn.BatchNorm2d)))

    def test_named_input_reordering_is_equivalent(self):
        model = SoftConFusionRegressor("softcon_resnet_unet", pretrained=False, decoder_channels=8).eval()
        image = torch.randn(1, 14, 63, 61)
        with torch.no_grad():
            expected = model(image)
            permutation = [13, 4, 2, 10, 0, 8, 7, 11, 1, 6, 5, 12, 9, 3]
            reordered_names = [INPUT_BANDS[index] for index in permutation]
            model.s2_indices = tuple(reordered_names.index(f"S2_{band}") for band in S2_SR_BANDS)
            model.s1_indices = tuple(reordered_names.index(name) for name in ("S1_VV", "S1_VH"))
            actual = model(image[:, permutation])
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        self.assertEqual(tuple(actual.shape), (1, 63, 61))

    def test_invalid_band_contract_is_rejected_before_model_creation(self):
        with self.assertRaisesRegex(ValueError, "twelve S2 SR"):
            SoftConFusionRegressor(input_bands=list(INPUT_BANDS[:-1]) + ["S2_B10"], pretrained=False)
        with self.assertRaisesRegex(ValueError, "divisible"):
            SoftConFusionRegressor(image_size=250, pretrained=False)

    def test_single_sensor_dense_prediction_and_full_encoder_gradients(self):
        for architecture in ("softcon_vit_dpt", "softcon_resnet_unet"):
            for bands in (INPUT_BANDS[:12], INPUT_BANDS[12:]):
                with self.subTest(architecture=architecture, channels=len(bands)):
                    model = SoftConFusionRegressor(architecture, pretrained=False, input_bands=bands,
                                                   encoder_mode="full", image_size=56, decoder_channels=16)
                    output = model(torch.randn(1, len(bands), 56, 56))
                    self.assertEqual(tuple(output.shape), (1, 56, 56))
                    self.assertTrue(torch.isfinite(output).all())
                    (output[:, 10:15, 20:25] - 2).square().mean().backward()
                    self.assertEqual(len(model.active_encoders()), 1)
                    encoder = model.active_encoders()[0]
                    stem = encoder.patch_embed.proj if architecture == "softcon_vit_dpt" else encoder.conv1
                    self.assertIsNotNone(stem.weight.grad)
                    self.assertGreater(float(stem.weight.grad.abs().sum()), 0)

    def test_dual_s2_reuses_same_image_with_independent_encoders(self):
        model = SoftConFusionRegressor(DUAL_S2_ARCHITECTURE, pretrained=False, encoder_mode="full",
                                       image_size=56, decoder_channels=8).train()
        first, second = model.active_encoders()
        self.assertNotEqual(first.conv1.weight.data_ptr(), second.conv1.weight.data_ptr())
        self.assertEqual(model.provenance["branch_inputs"], ["s2", "s2"])

        branch_inputs = []
        for encoder in (first, second):
            encoder.conv1.register_forward_pre_hook(lambda _, args: branch_inputs.append(args[0]))
        image = torch.randn(1, 12, 56, 54)
        prediction = model(image)
        self.assertEqual(tuple(prediction.shape), (1, 56, 54))
        self.assertEqual(len(branch_inputs), 2)
        self.assertIs(branch_inputs[0], branch_inputs[1])
        torch.testing.assert_close(branch_inputs[0][:, :, :56, :54], image, rtol=0, atol=0)
        (prediction[:, 10:15, 20:25] - 2.0).square().mean().backward()
        for encoder in (first, second):
            self.assertGreater(float(encoder.conv1.weight.grad.abs().sum()), 0)

        fusion = SoftConFusionRegressor("softcon_resnet_unet", pretrained=False, decoder_channels=8)
        self.assertEqual([block[0].weight.shape for block in model.fusion],
                         [block[0].weight.shape for block in fusion.fusion])
        self.assertEqual(sum(p.numel() for p in model.parameters()) - sum(p.numel() for p in fusion.parameters()),
                         first.conv1.weight.numel() - fusion.s1_encoder.conv1.weight.numel())
        with self.assertRaisesRegex(ValueError, "exactly the twelve S2"):
            SoftConFusionRegressor(DUAL_S2_ARCHITECTURE, pretrained=False, input_bands=INPUT_BANDS)


if __name__ == "__main__":
    unittest.main()
