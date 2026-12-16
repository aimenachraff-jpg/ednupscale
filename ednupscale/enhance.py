"""High-level image restoration: turn a file or folder into restored PNGs."""

from __future__ import annotations

import time
from pathlib import Path

import cv2
import torch

from ednupscale.data.dataset import IMAGE_EXTS, read_rgb
from ednupscale.inference.tiled import enhance_image
from ednupscale.metrics.evaluate import load_model
from ednupscale.utils.config import apply_profile, get, load_config


def restore_images(
    input_path: str | Path,
    output_dir: str | Path,
    *,
    model_name: str = "A_unet",
    checkpoint: str | Path | None = None,
    config_path: str | Path | None = None,
    profile: str | None = None,
    tile_size: int | None = None,
    overlap: int | None = None,
    tta: str | None = None,
    fp16: bool = True,
    device: str | torch.device | None = None,
    verbose: bool = True,
) -> list[Path]:
    """Restore one image or every image under a folder.

    Returns the list of written PNG paths. The image size is preserved and the
    checkpoint is loaded from ``checkpoint`` or
    ``<paths.checkpoint_dir>/<model_name>/best.pt`` from the config.
    """
    cfg = apply_profile(load_config(config_path), profile)
    resolved_device = (
        torch.device(device)
        if device is not None
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )
    ckpt = (
        Path(checkpoint)
        if checkpoint is not None
        else Path(get(cfg, "paths.checkpoint_dir")) / model_name / "best.pt"
    )
    if not ckpt.is_file():
        raise FileNotFoundError(f"checkpoint not found: {ckpt}")

    model = load_model(cfg, model_name, ckpt, resolved_device)
    inference = cfg["inference"]
    tile = int(tile_size if tile_size is not None else inference["tile_size"])
    blend = int(overlap if overlap is not None else inference["tile_overlap"])
    mode = str(tta if tta is not None else inference["tta"])
    use_fp16 = bool(inference["fp16"]) and bool(fp16)

    source = Path(input_path)
    if source.is_file():
        files = [source]
    elif source.is_dir():
        files = sorted(
            path for path in source.rglob("*") if path.suffix.lower() in IMAGE_EXTS
        )
    else:
        raise FileNotFoundError(f"input not found: {source}")
    if not files:
        raise FileNotFoundError(f"no images found in {source}")

    target_dir = Path(output_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    started = time.time()
    written: list[Path] = []
    for path in files:
        image = read_rgb(path)
        restored = enhance_image(
            model,
            image,
            resolved_device,
            tile_size=tile,
            overlap=blend,
            fp16=use_fp16,
            tta=mode,
        )
        target = target_dir / f"{path.stem}.png"
        cv2.imwrite(str(target), cv2.cvtColor(restored, cv2.COLOR_RGB2BGR))
        written.append(target)
        if verbose:
            print(f"{path.name}: {image.shape[1]}x{image.shape[0]} -> {target}")

    if verbose:
        elapsed = time.time() - started
        print(f"done: {len(written)} image(s) in {elapsed:.1f}s on {resolved_device.type}")
    return written
