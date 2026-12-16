"""Experiment A: lightweight residual U-Net, trained from scratch."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


def _groups(channels: int) -> int:
    for groups in (8, 4, 2, 1):
        if channels % groups == 0:
            return groups
    return 1


class ConvBlock(nn.Module):
    """Two 3x3 convs with GroupNorm; residual when channels match."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.residual = in_ch == out_ch
        self.body = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.GroupNorm(_groups(out_ch), out_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.GroupNorm(_groups(out_ch), out_ch),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.body(x)
        return x + out if self.residual else out


class ResidualUNet(nn.Module):
    """U-Net with a global residual connection: output = input + correction."""

    def __init__(self, width: int = 32, depth: int = 3, in_ch: int = 3) -> None:
        super().__init__()
        widths = [width * (2**level) for level in range(depth + 1)]
        self.stem = nn.Conv2d(in_ch, widths[0], 3, padding=1)

        self.encoders = nn.ModuleList()
        self.downs = nn.ModuleList()
        for level in range(depth):
            self.encoders.append(ConvBlock(widths[level], widths[level]))
            self.downs.append(nn.Conv2d(widths[level], widths[level + 1], 2, stride=2))

        self.bottleneck = ConvBlock(widths[-1], widths[-1])

        self.ups = nn.ModuleList()
        self.decoders = nn.ModuleList()
        for level in reversed(range(depth)):
            self.ups.append(nn.Conv2d(widths[level + 1], widths[level], 1))
            self.decoders.append(ConvBlock(widths[level] * 2, widths[level]))

        self.head = nn.Conv2d(widths[0], in_ch, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.stem(x)
        skips: list[torch.Tensor] = []
        for encoder, down in zip(self.encoders, self.downs):
            y = encoder(y)
            skips.append(y)
            y = down(y)

        y = self.bottleneck(y)
        for up, decoder, skip in zip(self.ups, self.decoders, reversed(skips)):
            y = F.interpolate(y, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            y = up(y)
            y = decoder(torch.cat([y, skip], dim=1))

        return x + self.head(y)
