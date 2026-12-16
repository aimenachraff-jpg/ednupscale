"""Tiled inference matches a pointwise model and keeps the image size."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from ednupscale.inference.tiled import enhance_image


class Pointwise(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * 0.9 + 0.05


def test_tiled_matches_pointwise() -> None:
    rng = np.random.default_rng(0)
    image = rng.integers(0, 256, (96, 96, 3), dtype=np.uint8)
    model = Pointwise().eval()
    tiled = enhance_image(model, image, torch.device("cpu"), tile_size=32, overlap=8, fp16=False)
    expected = np.clip(image.astype(np.float32) / 255.0 * 0.9 + 0.05, 0, 1) * 255
    assert tiled.shape == image.shape
    assert tiled.dtype == np.uint8
    assert np.abs(tiled.astype(np.float32) - expected).max() <= 2.0


def test_small_image_single_pass() -> None:
    image = np.zeros((40, 50, 3), np.uint8)
    out = enhance_image(Pointwise(), image, torch.device("cpu"), tile_size=512, overlap=64, fp16=False)
    assert out.shape == image.shape


def test_tta_preserves_size() -> None:
    image = np.random.default_rng(1).integers(0, 256, (48, 48, 3), dtype=np.uint8)
    for mode in ("rot90", "rot90_flip"):
        out = enhance_image(Pointwise(), image, torch.device("cpu"), tile_size=32, overlap=8, fp16=False, tta=mode)
        assert out.shape == image.shape
