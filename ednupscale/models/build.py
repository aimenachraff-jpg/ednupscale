"""Model factory shared by training, evaluation and inference."""

from __future__ import annotations

from torch import nn

from ednupscale.models.swin_lite import SwinLite
from ednupscale.models.unet import ResidualUNet


def build_model(name: str, cfg: dict) -> nn.Module:
    if name not in cfg["models"]:
        raise KeyError(f"unknown model '{name}' (available: {sorted(cfg['models'])})")
    spec = cfg["models"][name]
    arch = spec["arch"]

    if arch == "residual_unet":
        return ResidualUNet(width=int(spec["base_width"]), depth=int(spec["depth"]))
    if arch == "swin_lite":
        return SwinLite(
            dims=tuple(int(v) for v in spec["dims"]),
            blocks=tuple(int(v) for v in spec["blocks"]),
            heads=tuple(int(v) for v in spec["heads"]),
            window=int(spec["window_size"]),
        )
    raise KeyError(f"unknown architecture: {arch}")


def count_params(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())
