"""Model forward passes, residual behaviour and parameter counts."""

from __future__ import annotations

import pytest
import torch

from ednupscale.models.build import build_model, count_params
from ednupscale.models.swin_lite import WindowBlock
from ednupscale.utils.config import load_config


@pytest.fixture(scope="module")
def cfg() -> dict:
    return load_config()


@pytest.mark.parametrize("name", ["A_unet", "B_swinir"])
def test_forward_shape(name: str, cfg: dict) -> None:
    model = build_model(name, cfg).eval()
    with torch.no_grad():
        out = model(torch.rand(1, 3, 64, 64))
    assert out.shape == (1, 3, 64, 64)


@pytest.mark.parametrize("name", ["A_unet", "B_swinir"])
def test_models_are_not_identity(name: str, cfg: dict) -> None:
    model = build_model(name, cfg).eval()
    x = torch.rand(1, 3, 64, 64)
    with torch.no_grad():
        out = model(x)
    assert not torch.allclose(out, x)


@pytest.mark.parametrize("name", ["A_unet", "B_swinir"])
def test_models_are_lightweight(name: str, cfg: dict) -> None:
    params = count_params(build_model(name, cfg))
    assert 0 < params < 12_000_000, f"{name} has {params} parameters"


def test_window_block_handles_non_multiple_sizes() -> None:
    block = WindowBlock(dim=16, heads=2, window=8).eval()
    with torch.no_grad():
        out = block(torch.rand(1, 16, 30, 34))
    assert out.shape == (1, 16, 30, 34)


def test_unknown_model_is_rejected(cfg: dict) -> None:
    with pytest.raises(KeyError):
        build_model("Z_magic", cfg)
