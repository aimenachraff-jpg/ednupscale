"""PSNR and SSIM on batched float tensors in [0, 1]."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def psnr(prediction: torch.Tensor, target: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Per-image PSNR in dB; returns +inf for identical images (capped at 100)."""
    mse = (prediction - target).pow(2).mean(dim=(1, 2, 3)).clamp_min(eps)
    return torch.clamp(10.0 * torch.log10(1.0 / mse), max=100.0)


def _gaussian_window(size: int, sigma: float, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    coords = torch.arange(size, device=device, dtype=dtype) - size // 2
    weights = torch.exp(-(coords**2) / (2 * sigma**2))
    weights = weights / weights.sum()
    return weights[:, None] * weights[None, :]


def ssim(
    prediction: torch.Tensor,
    target: torch.Tensor,
    window_size: int = 11,
    sigma: float = 1.5,
    data_range: float = 1.0,
) -> torch.Tensor:
    """Per-image SSIM (Wang et al., 2004), gaussian window, uniform filter per channel."""
    if prediction.shape != target.shape:
        raise ValueError(f"shape mismatch: {prediction.shape} vs {target.shape}")
    channels = prediction.shape[1]
    window = _gaussian_window(window_size, sigma, prediction.device, prediction.dtype)
    window = window.expand(channels, 1, window_size, window_size).contiguous()
    pad = window_size // 2

    mu_pred = F.conv2d(prediction, window, padding=pad, groups=channels)
    mu_target = F.conv2d(target, window, padding=pad, groups=channels)
    sigma_pred = F.conv2d(prediction * prediction, window, padding=pad, groups=channels) - mu_pred.pow(2)
    sigma_target = F.conv2d(target * target, window, padding=pad, groups=channels) - mu_target.pow(2)
    sigma_cross = F.conv2d(prediction * target, window, padding=pad, groups=channels) - mu_pred * mu_target

    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    numerator = (2 * mu_pred * mu_target + c1) * (2 * sigma_cross + c2)
    denominator = (mu_pred.pow(2) + mu_target.pow(2) + c1) * (sigma_pred.clamp_min(0) + sigma_target.clamp_min(0) + c2)
    return (numerator / denominator).mean(dim=(1, 2, 3))
