#!/usr/bin/env python
"""Restore images from a file or folder.

    python enhance.py --input photo.jpg --output out/
    python enhance.py --input photos/ --output out/ --model B_swinir
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import torch

from src.data.dataset import IMAGE_EXTS, read_rgb
from src.inference.tiled import enhance_image
from src.metrics.evaluate import load_model
from src.utils.config import apply_profile, get, load_config


def main() -> int:
    parser = argparse.ArgumentParser(description="Blind image restoration")
    parser.add_argument("--input", required=True, help="image file or folder")
    parser.add_argument("--output", required=True, help="output folder")
    parser.add_argument("--model", default="A_unet")
    parser.add_argument("--ckpt", default=None)
    parser.add_argument("--config", default=None)
    parser.add_argument("--profile", default=None)
    parser.add_argument("--tile", type=int, default=None)
    parser.add_argument("--overlap", type=int, default=None)
    parser.add_argument("--tta", default=None, choices=["none", "rot90", "rot90_flip"])
    parser.add_argument("--fp32", action="store_true", help="disable fp16 on GPU")
    args = parser.parse_args()

    cfg = apply_profile(load_config(args.config), args.profile)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = Path(args.ckpt) if args.ckpt else Path(get(cfg, "paths.checkpoint_dir")) / args.model / "best.pt"
    if not checkpoint.is_file():
        raise FileNotFoundError(f"checkpoint not found: {checkpoint}")

    model = load_model(cfg, args.model, checkpoint, device)
    inference = cfg["inference"]
    tile = args.tile or int(inference["tile_size"])
    overlap = args.overlap or int(inference["tile_overlap"])
    tta = args.tta or str(inference["tta"])
    fp16 = bool(inference["fp16"]) and not args.fp32

    source = Path(args.input)
    files = [source] if source.is_file() else sorted(
        path for path in source.rglob("*") if path.suffix.lower() in IMAGE_EXTS
    )
    if not files:
        raise FileNotFoundError(f"no images found in {source}")

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    started = time.time()
    for path in files:
        image = read_rgb(path)
        restored = enhance_image(model, image, device, tile_size=tile, overlap=overlap, fp16=fp16, tta=tta)
        target = out_dir / f"{path.stem}.png"
        cv2.imwrite(str(target), cv2.cvtColor(restored, cv2.COLOR_RGB2BGR))
        print(f"{path.name}: {image.shape[1]}x{image.shape[0]} -> {target}")

    elapsed = time.time() - started
    print(f"done: {len(files)} image(s) in {elapsed:.1f}s on {device.type}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
