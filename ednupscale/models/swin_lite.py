"""Experiment B: SwinIR-inspired window-attention U-Net, trained from scratch.

The official SwinIR weights are not used: downloading them needs explicit
approval and they are large. This model keeps the useful idea (non-overlapping
window self-attention at several scales) with conv mixing and a decoder, so A
and B stay comparable at similar parameter counts.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from ednupscale.models.unet import ConvBlock


def _partition(x: torch.Tensor, window: int) -> torch.Tensor:
    """(B, C, H, W) -> (B*nw, window*window, C)."""
    batch, channels, height, width = x.shape
    x = x.view(batch, channels, height // window, window, width // window, window)
    x = x.permute(0, 2, 4, 1, 3, 5).reshape(-1, channels, window * window)
    return x.transpose(1, 2)


def _unpartition(x: torch.Tensor, window: int, height: int, width: int, channels: int) -> torch.Tensor:
    """Inverse of :func:`_partition` for a padded map."""
    batch = x.shape[0] // ((height // window) * (width // window))
    x = x.transpose(1, 2).reshape(batch, height // window, width // window, channels, window, window)
    x = x.permute(0, 3, 1, 4, 2, 5).reshape(batch, channels, height, width)
    return x


class WindowAttention(nn.Module):
    def __init__(self, dim: int, heads: int, window: int = 8) -> None:
        super().__init__()
        if dim % heads != 0:
            raise ValueError(f"dim {dim} not divisible by heads {heads}")
        self.heads = heads
        self.scale = (dim // heads) ** -0.5
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n, tokens, channels = x.shape
        qkv = self.qkv(x).reshape(n, tokens, 3, self.heads, channels // self.heads)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        query, key, value = qkv[0], qkv[1], qkv[2]
        attn = (query @ key.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        out = (attn @ value).transpose(1, 2).reshape(n, tokens, channels)
        return self.proj(out)


class WindowBlock(nn.Module):
    """Window attention + depthwise conv + MLP, all residual."""

    def __init__(self, dim: int, heads: int, window: int = 8, mlp_ratio: float = 2.0) -> None:
        super().__init__()
        self.window = window
        self.norm1 = nn.LayerNorm(dim)
        self.attn = WindowAttention(dim, heads, window)
        self.dwconv = nn.Conv2d(dim, dim, 3, padding=1, groups=dim)
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, channels, height, width = x.shape
        window = min(self.window, height, width)
        if window <= 0:
            return x

        pad_h = (-height) % window
        pad_w = (-width) % window
        padded = F.pad(x, (0, pad_w, 0, pad_h)) if (pad_h or pad_w) else x
        padded_h, padded_w = padded.shape[-2:]

        tokens = _partition(padded, window)
        tokens = tokens + self.attn(self.norm1(tokens))
        out = _unpartition(tokens, window, padded_h, padded_w, channels)

        out = out + self.dwconv(out)
        out = out + self.mlp(self.norm2(out.permute(0, 2, 3, 1))).permute(0, 3, 1, 2)
        return x + out[:, :, :height, :width]


class SwinLite(nn.Module):
    """Three-scale encoder with window attention, conv decoder, global residual."""

    def __init__(
        self,
        dims: tuple[int, ...] = (48, 96, 192),
        blocks: tuple[int, ...] = (2, 2, 2),
        heads: tuple[int, ...] = (2, 4, 8),
        window: int = 8,
        in_ch: int = 3,
    ) -> None:
        super().__init__()
        if not (len(dims) == len(blocks) == len(heads)):
            raise ValueError("dims, blocks and heads must have the same length")

        self.stem = nn.Conv2d(in_ch, dims[0], 3, padding=1)
        self.stages = nn.ModuleList(
            nn.Sequential(*[WindowBlock(dims[i], heads[i], window) for _ in range(blocks[i])])
            for i in range(len(dims))
        )
        self.downs = nn.ModuleList(
            nn.Conv2d(dims[i], dims[i + 1], 2, stride=2) for i in range(len(dims) - 1)
        )
        self.ups = nn.ModuleList(
            nn.Conv2d(dims[i + 1], dims[i], 1) for i in reversed(range(len(dims) - 1))
        )
        self.decoders = nn.ModuleList(
            ConvBlock(dims[i] * 2, dims[i]) for i in reversed(range(len(dims) - 1))
        )
        self.head = nn.Conv2d(dims[0], in_ch, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.stem(x)
        skips: list[torch.Tensor] = []
        for stage, down in zip(self.stages[:-1], self.downs):
            y = stage(y)
            skips.append(y)
            y = down(y)
        y = self.stages[-1](y)

        for up, decoder, skip in zip(self.ups, self.decoders, reversed(skips)):
            y = F.interpolate(y, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            y = up(y)
            y = decoder(torch.cat([y, skip], dim=1))

        return x + self.head(y)
