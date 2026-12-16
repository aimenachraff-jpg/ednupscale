"""PSNR/SSIM sanity and split determinism."""

from __future__ import annotations

import torch

from ednupscale.data.split import split_names
from ednupscale.metrics.psnr_ssim import psnr, ssim


def test_psnr_identical_is_capped() -> None:
    x = torch.rand(2, 3, 32, 32)
    assert float(psnr(x, x).min()) >= 99.0


def test_psnr_ordering() -> None:
    clean = torch.rand(1, 3, 32, 32)
    near = (clean + 0.02 * torch.randn_like(clean)).clamp(0, 1)
    far = (clean + 0.20 * torch.randn_like(clean)).clamp(0, 1)
    assert float(psnr(near, clean)) > float(psnr(far, clean))


def test_ssim_identical_is_one() -> None:
    x = torch.rand(1, 3, 32, 32)
    assert abs(float(ssim(x, x)) - 1.0) < 1e-4


def test_ssim_ordering() -> None:
    clean = torch.rand(1, 3, 64, 64)
    near = (clean + 0.02 * torch.randn_like(clean)).clamp(0, 1)
    far = (clean + 0.30 * torch.randn_like(clean)).clamp(0, 1)
    assert float(ssim(near, clean)) > float(ssim(far, clean))


def test_split_is_disjoint_and_deterministic() -> None:
    names = [f"img_{index:03d}.png" for index in range(100)]
    train, val = split_names(names, 0.1, seed=2024)
    train2, val2 = split_names(names, 0.1, seed=2024)
    assert train == train2 and val == val2
    assert not set(train) & set(val)
    assert len(train) + len(val) == 100
    assert len(val) == 10


def test_split_changes_with_seed() -> None:
    names = [f"img_{index:03d}.png" for index in range(100)]
    _, val_a = split_names(names, 0.1, seed=1)
    _, val_b = split_names(names, 0.1, seed=2)
    assert val_a != val_b


def test_split_can_fix_the_validation_size() -> None:
    names = [f"img_{index:05d}.png" for index in range(10_000)]
    train, val = split_names(names, 0.1, seed=2024, val_count=300)
    assert len(val) == 300
    assert len(train) == 9_700
    assert not set(train) & set(val)
