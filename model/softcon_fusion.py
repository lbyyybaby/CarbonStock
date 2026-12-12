"""Dual SoftCon encoders for spatial S1/S2 biomass regression.

The input contract is the dataset's train-only normalization, with twelve S2
surface-reflectance channels and two S1 channels. TorchGeo classification
transforms (resize/crop and fixed pretraining statistics) are deliberately not
applied: they would move sparse GEDI supervision and double-normalize inputs.
SoftCon S2 weights were trained on TOA; SR transfer is an explicit domain shift.
"""
from __future__ import annotations

import hashlib
import math
from importlib.metadata import version
from typing import Iterable, Sequence

import torch
from torch import nn
from torch.nn import functional as F


S2_SR_BANDS = ("B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B9", "B11", "B12")
S2_TOA_BANDS = (*S2_SR_BANDS[:10], "B10", *S2_SR_BANDS[10:])
INPUT_BANDS = tuple(f"S2_{band}" for band in S2_SR_BANDS) + ("S1_VV", "S1_VH")
DUAL_S2_ARCHITECTURE = "softcon_resnet_unet_s2x2"
ARCHITECTURES = ("softcon_vit_dpt", "softcon_resnet_unet", DUAL_S2_ARCHITECTURE)


def _canonical_band(name: str) -> str:
    return name.upper().removeprefix("S2_").removeprefix("S1_")


def adapt_input_conv(conv: nn.Conv2d, source_bands: Sequence[str], target_bands: Sequence[str]) -> nn.Conv2d:
    """Copy named kernels exactly, dropping B10 without rescaling other bands."""
    source = tuple(_canonical_band(name) for name in source_bands)
    target = tuple(_canonical_band(name) for name in target_bands)
    if len(source) != conv.in_channels or len(set(source)) != len(source):
        raise ValueError("Source band metadata does not match the convolution.")
    if len(set(target)) != len(target) or not set(target) <= set(source) or conv.groups != 1:
        raise ValueError("Target bands must be a unique named subset; grouped stems are unsupported.")
    indices = [source.index(name) for name in target]
    adapted = nn.Conv2d(len(target), conv.out_channels, conv.kernel_size, conv.stride,
                        conv.padding, conv.dilation, conv.groups, conv.bias is not None,
                        conv.padding_mode, device=conv.weight.device, dtype=conv.weight.dtype)
    with torch.no_grad():
        adapted.weight.copy_(conv.weight[:, indices])
        if conv.bias is not None:
            adapted.bias.copy_(conv.bias)
    return adapted


def _state_digest(state: dict[str, torch.Tensor]) -> str:
    """Digest tensor names, shapes, dtypes and bytes, independent of pickle files."""
    digest = hashlib.sha256()
    for key, tensor in sorted(state.items()):
        value = tensor.detach().cpu().contiguous()
        digest.update(f"{key}:{tuple(value.shape)}:{value.dtype}:".encode())
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def _pretraining_normalization(weights: object, sensor: str, source_bands: Sequence[str]) -> dict:
    """Record the checkpoint recipe without applying its classification transforms."""
    normalizers = [layer for layer in weights.transforms.modules()
                   if hasattr(layer, "mean") and hasattr(layer, "std")]
    if len(normalizers) != 1:
        raise ValueError("Expected one explicit channel normalizer in the SoftCon recipe.")
    normalizer = normalizers[0]
    return {
        "bands": list(source_bands), "mean": list(normalizer.mean), "std": list(normalizer.std),
        "source_units": "S1 backscatter dB" if sensor == "s1" else "S2 TOA reflectance DN (reflectance x10000)",
        "applied": False,
        "override": "dataset train-VietNam-only channel zscore; no second normalization",
        "classification_resize_crop_applied": False,
        "source_transform": str(weights.transforms),
    }


def _build_encoder(architecture: str, sensor: str, pretrained: bool) -> tuple[nn.Module, dict]:
    import timm

    is_vit = architecture == "softcon_vit_dpt"
    model_name = "vit_small_patch14_dinov2" if is_vit else "resnet50"
    enum_name = "ViTSmall14_DINOv2_Weights" if is_vit else "ResNet50_Weights"
    member_name = "SENTINEL1_GRD_SOFTCON" if sensor == "s1" else "SENTINEL2_ALL_SOFTCON"
    source_bands = ("VV", "VH") if sensor == "s1" else S2_TOA_BANDS
    weights = None
    if pretrained:
        try:
            from torchgeo import models as torchgeo_models
        except ImportError as exc:
            raise ImportError("SoftCon pretraining requires TorchGeo with the SoftCon weight enums (0.8.1 or 0.10.1).") from exc
        weights = getattr(getattr(torchgeo_models, enum_name), member_name)
        source_bands = tuple(weights.meta["bands"])
        expected = ("VV", "VH") if sensor == "s1" else S2_TOA_BANDS
        if tuple(_canonical_band(band) for band in source_bands) != expected:
            raise ValueError(f"Unexpected band order for {enum_name}.{member_name}: {source_bands}")
        if weights.meta["model"] != model_name or weights.meta["in_chans"] != len(source_bands):
            raise ValueError("TorchGeo weight architecture metadata does not match SoftCon encoder.")
    kwargs = {"img_size": 224} if is_vit else {}
    encoder = timm.create_model(model_name, pretrained=False, in_chans=len(source_bands),
                                num_classes=0, **kwargs)
    provenance = {
        "enum": f"{enum_name}.{member_name}", "pretrained": pretrained,
        "model": model_name, "source_bands": list(source_bands),
        "timm_version": version("timm"),
    }
    if weights is not None:
        # TorchGeo's enum is the checkpoint authority. Its download uses the
        # pinned URL and hash check where a filename hash is supplied upstream.
        state = weights.get_state_dict(progress=True, check_hash=True, weights_only=True)
        missing, unexpected = encoder.load_state_dict(state, strict=False)
        allowed_heads = {"head.weight", "head.bias"} if is_vit else {"fc.weight", "fc.bias"}
        if missing or not set(unexpected) <= allowed_heads:
            raise RuntimeError(f"Incomplete SoftCon load: missing={missing}, unexpected={unexpected}")
        provenance.update({
            "torchgeo_version": version("torchgeo"), "url": weights.url,
            "source_state_sha256": _state_digest(state),
            "loaded_encoder_tensors": len(encoder.state_dict()),
            "encoder_tensor_coverage": 1.0, "missing_keys": list(missing),
            "ignored_classifier_keys": list(unexpected),
            "pretraining_normalization": _pretraining_normalization(weights, sensor, source_bands),
        })
    if sensor == "s2":
        if is_vit:
            encoder.patch_embed.proj = adapt_input_conv(encoder.patch_embed.proj, source_bands, S2_SR_BANDS)
        else:
            encoder.conv1 = adapt_input_conv(encoder.conv1, source_bands, S2_SR_BANDS)
        provenance["input_adaptation"] = {
            "method": "named_kernel_subset", "dropped_bands": ["B10"],
            "target_bands": list(S2_SR_BANDS), "rescale_retained_kernels": False,
        }
    return encoder, provenance


class _DoubleConv(nn.Sequential):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.GroupNorm(math.gcd(8, out_channels), out_channels), nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.GroupNorm(math.gcd(8, out_channels), out_channels), nn.ReLU(inplace=True),
        )


class SoftConFusionRegressor(nn.Module):
    """Fuse matching spatial features from independently pretrained S1/S2 branches.

    The dual-S2 ResNet control uses two independent S2 encoders and the same
    fusion and decoder as the S1+S2 model. Both branches see the same S2 image.

    Partial tuning unfreezes the last N transformer blocks or ResNet residual
    stages (layer1..layer4); the input stems remain frozen. All encoder BN
    running statistics stay frozen, including in partial/full mode, for the
    small GEDI batches. BN affine parameters follow the selected stages.
    """

    def __init__(self, architecture: str = "softcon_vit_dpt", pretrained: bool = True,
                 input_bands: Sequence[str] | None = None, encoder_mode: str = "frozen",
                 encoder_trainable_stages: int = 1, image_size: int = 252,
                 decoder_channels: int = 64) -> None:
        super().__init__()
        if architecture not in ARCHITECTURES:
            raise ValueError(f"architecture must be one of {ARCHITECTURES}.")
        if encoder_mode not in ("frozen", "partial", "full"):
            raise ValueError("encoder_mode must be frozen, partial, or full.")
        is_vit = architecture == "softcon_vit_dpt"
        max_stages = 12 if is_vit else 4
        if (isinstance(encoder_trainable_stages, bool) or not isinstance(encoder_trainable_stages, int)
                or not 1 <= encoder_trainable_stages <= max_stages):
            raise ValueError(f"encoder_trainable_stages must be in [1, {max_stages}].")
        if isinstance(image_size, bool) or not isinstance(image_size, int) or image_size < 28:
            raise ValueError("image_size must be an integer at least 28.")
        if is_vit and image_size % 14:
            raise ValueError("ViT input image_size must be divisible by patch size 14.")
        if (isinstance(decoder_channels, bool) or not isinstance(decoder_channels, int)
                or decoder_channels < 8 or decoder_channels % 8):
            raise ValueError("decoder_channels must be a multiple of eight, at least eight.")
        dual_s2 = architecture == DUAL_S2_ARCHITECTURE
        default_bands = INPUT_BANDS[:12] if dual_s2 else INPUT_BANDS
        bands = tuple(name.upper() for name in (default_bands if input_bands is None else input_bands))
        allowed = (set(INPUT_BANDS), set(INPUT_BANDS[:12]), set(INPUT_BANDS[12:]))
        if len(set(bands)) != len(bands) or set(bands) not in allowed:
            raise ValueError("Require the named twelve S2 SR bands, S1_VV/S1_VH, or both.")
        if dual_s2 and set(bands) != set(INPUT_BANDS[:12]):
            raise ValueError("The dual-S2 control requires exactly the twelve S2 SR bands.")
        self.input_channels = len(bands)
        self.s2_indices = tuple(bands.index(f"S2_{band}") for band in S2_SR_BANDS) if "S2_B1" in bands else ()
        self.s1_indices = tuple(bands.index(name) for name in ("S1_VV", "S1_VH")) if "S1_VV" in bands else ()
        self.architecture, self.encoder_mode, self.image_size = architecture, encoder_mode, image_size
        self.s1_encoder, s1_provenance = _build_encoder(architecture, "s1", pretrained) if self.s1_indices else (None, None)
        self.s2_encoder, s2_provenance = _build_encoder(architecture, "s2", pretrained) if self.s2_indices else (None, None)
        self.s2_second_encoder, s2_second_provenance = (
            _build_encoder(architecture, "s2", pretrained) if dual_s2 else (None, None)
        )
        branch_count = len(self.active_encoders())
        self.provenance = {
            "architecture": architecture, "fusion": "concat_project_each_spatial_stage",
            "s1": s1_provenance, "s2": s2_provenance,
            "input_bands": list(bands), "normalization": "train_vietnam_channel_zscore",
            "pretraining_domain": "SSL4EO-S12 S2 TOA transferred to S2 SR",
            "encoder_mode": encoder_mode, "encoder_trainable_stages": encoder_trainable_stages,
            "batch_norm_running_statistics": "frozen",
            "active_sensor_branches": branch_count,
        }
        if dual_s2:
            self.provenance["s2_second"] = s2_second_provenance
            self.provenance["branch_inputs"] = ["s2", "s2"]
            self.provenance["shared_encoder_parameters"] = False
        if is_vit:
            from .dpt import DPTHead

            # Load at checkpoint resolution first; only then interpolate the
            # learned positional grid 16x16 -> 18x18 for a 252-pixel image.
            for encoder in self.active_encoders():
                encoder.set_input_size(img_size=(image_size, image_size))
            self.fusion = nn.ModuleList([nn.Sequential(nn.Linear(384 * branch_count, 384), nn.LayerNorm(384)) for _ in range(4)])
            self.decoder = DPTHead(384, features=decoder_channels, out_channels=[48, 96, 192, 384])
            nn.init.constant_(self.decoder.scratch.output_conv2[2].bias, 0.5)
            self.provenance["positional_embedding"] = {"checkpoint_grid": [16, 16],
                                                       "input_grid": [image_size // 14] * 2,
                                                       "method": "timm.set_input_size bicubic interpolation"}
        else:
            c = decoder_channels
            channels = (c, c, 2*c, 4*c, 8*c)
            self.fusion = nn.ModuleList([nn.Sequential(nn.Conv2d(branch_count*left, right, 1, bias=False),
                                                       nn.GroupNorm(8, right), nn.ReLU(inplace=True))
                                        for left, right in zip((64, 256, 512, 1024, 2048), channels)])
            self.decoder = nn.ModuleList([_DoubleConv(channels[index+1] + channels[index], channels[index])
                                          for index in range(3, -1, -1)])
            self.output = nn.Sequential(_DoubleConv(c, c // 2 if c >= 16 else c),
                                        nn.Conv2d(c // 2 if c >= 16 else c, 1, 1))
            nn.init.constant_(self.output[-1].bias, 0.5)
        for encoder in self.active_encoders():
            encoder.requires_grad_(encoder_mode == "full")
            if encoder_mode == "partial":
                stages = list(encoder.blocks) if is_vit else [getattr(encoder, f"layer{index}") for index in range(1, 5)]
                for stage in stages[-encoder_trainable_stages:]:
                    stage.requires_grad_(True)
                if is_vit:
                    encoder.norm.requires_grad_(True)
        self.train(self.training)

    def active_encoders(self) -> tuple[nn.Module, ...]:
        encoders = (self.s1_encoder, self.s2_encoder, self.s2_second_encoder)
        return tuple(encoder for encoder in encoders if encoder is not None)

    def encoder_parameters(self) -> Iterable[nn.Parameter]:
        for encoder in self.active_encoders():
            yield from encoder.parameters()

    def decoder_parameters(self) -> Iterable[nn.Parameter]:
        encoder_ids = {id(parameter) for parameter in self.encoder_parameters()}
        yield from (parameter for parameter in self.parameters() if id(parameter) not in encoder_ids)

    def train(self, mode: bool = True) -> "SoftConFusionRegressor":
        super().train(mode)
        for encoder in self.active_encoders():
            if self.encoder_mode == "frozen":
                encoder.eval()
            for layer in encoder.modules():
                if isinstance(layer, nn.modules.batchnorm._BatchNorm):
                    layer.eval()
        return self

    @staticmethod
    def _resnet_features(encoder: nn.Module, image: torch.Tensor) -> list[torch.Tensor]:
        value = encoder.act1(encoder.bn1(encoder.conv1(image)))
        features = [value]
        value = encoder.maxpool(value)
        for index in range(1, 5):
            value = getattr(encoder, f"layer{index}")(value)
            features.append(value)
        return features

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        if image.ndim != 4 or image.shape[1] != self.input_channels:
            raise ValueError(f"Sensor input must have shape (batch, {self.input_channels}, height, width).")
        height, width = image.shape[-2:]
        if self.architecture == "softcon_vit_dpt" and (height, width) != (self.image_size, self.image_size):
            raise ValueError(f"ViT requires {self.image_size}x{self.image_size} inputs; resize upstream with labels aligned.")
        if self.architecture != "softcon_vit_dpt":
            # Preserve native alignment: 252 -> 256 by right/bottom padding,
            # followed by a crop, with no geometric resize of sensor features.
            image = F.pad(image, (0, (-width) % 32, 0, (-height) % 32))
        inputs = [(self.s1_encoder, image[:, self.s1_indices])] if self.s1_indices else []
        if self.s2_indices:
            s2 = image[:, self.s2_indices]
            inputs.append((self.s2_encoder, s2))
            if self.s2_second_encoder is not None:
                inputs.append((self.s2_second_encoder, s2))
        with torch.set_grad_enabled(torch.is_grad_enabled() and self.encoder_mode != "frozen"):
            if self.architecture == "softcon_vit_dpt":
                branches = [encoder.get_intermediate_layers(value, n=[2, 5, 8, 11], norm=True) for encoder, value in inputs]
            else:
                branches = [self._resnet_features(encoder, value) for encoder, value in inputs]
        if self.architecture == "softcon_vit_dpt":
            features = [(project(torch.cat(values, dim=-1)),) for project, values in zip(self.fusion, zip(*branches))]
            output = self.decoder(features, height // 14, width // 14)
        else:
            features = [project(torch.cat(values, dim=1)) for project, values in zip(self.fusion, zip(*branches))]
            value = features[-1]
            for block, skip in zip(self.decoder, reversed(features[:-1])):
                value = F.interpolate(value, size=skip.shape[-2:], mode="bilinear", align_corners=False)
                value = block(torch.cat((value, skip), dim=1))
            value = F.interpolate(value, size=image.shape[-2:], mode="bilinear", align_corners=False)
            output = F.relu(self.output(value))
        return output[:, 0, :height, :width]
