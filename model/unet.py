"""Small four-level U-Net for dense, nonnegative AGBD regression."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class DoubleConv(nn.Sequential):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.GroupNorm(min(8, out_channels), out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.GroupNorm(min(8, out_channels), out_channels),
            nn.ReLU(inplace=True),
        )


class UNetRegressor(nn.Module):
    """Bilinear upsampling matches skip sizes exactly, including 252x252 inputs.

    GroupNorm supports the existing batch size of four. The normalized AGBD
    head uses ReLU, as does the retained ViT; bias 0.5 avoids a dead ReLU at
    initialization. No pretrained weights or target/context inputs are used.
    """

    def __init__(self, in_channels: int = 14, base_channels: int = 16) -> None:
        super().__init__()
        if in_channels not in (2, 12, 14):
            raise ValueError("U-Net expects S1, S2, or S1+S2 inputs (2, 12, or 14 channels).")
        if isinstance(base_channels, bool) or not isinstance(base_channels, int) or base_channels < 8 or base_channels % 8:
            raise ValueError("base_channels must be a positive multiple of eight, at least eight.")
        channels = [base_channels * 2**level for level in range(5)]
        self.encoder = nn.ModuleList([DoubleConv(in_channels, channels[0])] + [
            DoubleConv(left, right) for left, right in zip(channels[:-1], channels[1:])
        ])
        self.decoder = nn.ModuleList([
            DoubleConv(channels[level+1]+channels[level], channels[level]) for level in range(3,-1,-1)
        ])
        self.pool = nn.MaxPool2d(2)
        self.head = nn.Conv2d(channels[0], 1, 1)
        nn.init.constant_(self.head.bias, .5)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        skips = []
        value = image
        for level, block in enumerate(self.encoder):
            value = block(value if level == 0 else self.pool(value))
            skips.append(value)
        for block, skip in zip(self.decoder, reversed(skips[:-1])):
            value = F.interpolate(value, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            value = block(torch.cat([value, skip], dim=1))
        return F.relu(self.head(value)).squeeze(1)
