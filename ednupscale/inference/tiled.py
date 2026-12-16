"""Tiled inference with overlap blending, fp16 and optional test-time augmentation."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


def _to_tensor(image_rgb: np.ndarray, device: torch.device, fp16: bool) -> torch.Tensor:
    array = np.ascontiguousarray(image_rgb.transpose(2, 0, 1))
    tensor = torch.from_numpy(array).float().div_(255.0).unsqueeze(0).to(device)
    return tensor.half() if fp16 else tensor


def _to_uint8(tensor: torch.Tensor) -> np.ndarray:
    array = tensor.detach().float().clamp(0, 1).mul(255.0).round().byte().cpu().numpy()
    return array[0].transpose(1, 2, 0)


def _forward_tta(model: torch.nn.Module, tensor: torch.Tensor, tta: str) -> torch.Tensor:
    if tta == "none":
        return model(tensor)

    outputs: list[torch.Tensor] = []
    for turns in range(4):
        rotated = torch.rot90(tensor, turns, dims=(2, 3))
        prediction = torch.rot90(model(rotated), -turns, dims=(2, 3))
        outputs.append(prediction)
        if tta == "rot90_flip":
            flipped = torch.flip(rotated, dims=(3,))
            back = torch.flip(model(flipped), dims=(3,))
            outputs.append(torch.rot90(back, -turns, dims=(2, 3)))
    return torch.stack(outputs, dim=0).mean(dim=0)


def _starts(size: int, tile: int, step: int) -> list[int]:
    if size <= tile:
        return [0]
    positions = list(range(0, size - tile + 1, step))
    if positions[-1] != size - tile:
        positions.append(size - tile)
    return positions


@torch.no_grad()
def enhance_image(
    model: torch.nn.Module,
    image_rgb: np.ndarray,
    device: torch.device,
    tile_size: int = 512,
    overlap: int = 64,
    fp16: bool = True,
    tta: str = "none",
) -> np.ndarray:
    """Restore one uint8 RGB image; returns uint8 RGB of the same size."""
    if tta not in {"none", "rot90", "rot90_flip"}:
        raise ValueError(f"unknown tta mode: {tta}")

    model.eval()
    fp16 = fp16 and device.type == "cuda"
    height, width = image_rgb.shape[:2]
    tile = int(min(tile_size, max(height, width)))

    if height <= tile or width <= tile:
        tensor = _to_tensor(image_rgb, device, fp16)
        with torch.autocast(device_type=device.type, enabled=fp16):
            prediction = _forward_tta(model, tensor, tta)
        return _to_uint8(prediction)

    overlap = int(min(overlap, tile - 1))
    step = tile - overlap
    window_1d = np.hanning(tile).astype(np.float32)
    window = np.clip(np.outer(window_1d, window_1d), 1e-3, None)[..., None]

    accumulator = np.zeros((height, width, 3), np.float32)
    weights = np.zeros((height, width, 1), np.float32)

    for top in _starts(height, tile, step):
        for left in _starts(width, tile, step):
            patch = image_rgb[top : top + tile, left : left + tile]
            tensor = _to_tensor(patch, device, fp16)
            with torch.autocast(device_type=device.type, enabled=fp16):
                prediction = _forward_tta(model, tensor, tta)
            accumulator[top : top + tile, left : left + tile] += _to_uint8(prediction).astype(np.float32) * window
            weights[top : top + tile, left : left + tile] += window

    blended = accumulator / np.clip(weights, 1e-6, None)
    return np.clip(blended, 0, 255).astype(np.uint8)
