"""Paired restoration dataset: clean crop -> synthetic degradation.

Training crops are random and augmented. Validation crops are fixed (center)
and use one fixed seed per image, so metrics are comparable across epochs and
across models.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from ednupscale.degradations.pipeline import DegradationPipeline

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp"}


def list_images(root: str | Path) -> list[Path]:
    """All image files under ``root``, sorted for reproducibility."""
    base = Path(root)
    if not base.exists():
        raise FileNotFoundError(f"image folder not found: {base}")
    return sorted(
        path for path in base.rglob("*") if path.suffix.lower() in IMAGE_EXTS
    )


def read_rgb(path: str | Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"cannot read image: {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


# JPEG DCT scaling: decode at 1/2 or 1/4 resolution, much faster on large photos.
_REDUCED_FLAGS = {2: cv2.IMREAD_REDUCED_COLOR_2, 4: cv2.IMREAD_REDUCED_COLOR_4}


def read_rgb_capped(path: str | Path, min_side: int) -> np.ndarray:
    """Decode a JPEG at the largest reduction that still keeps ``min_side`` px.

    Corpus photos can be 20 MP+; decoding them fully for a 256 px crop wastes
    most of the step time. PNG/WebP and small images fall back to a full decode.
    """
    source = Path(path)
    if source.suffix.lower() not in {".jpg", ".jpeg"}:
        return read_rgb(source)
    try:
        from PIL import Image

        with Image.open(source) as handle:
            width, height = handle.size
    except Exception:  # noqa: BLE001 - fall back to a normal read
        return read_rgb(source)

    short = min(width, height)
    factor = next((value for value in (4, 2) if short >= value * min_side), 1)
    if factor == 1:
        return read_rgb(source)

    image = cv2.imread(str(source), _REDUCED_FLAGS[factor])
    if image is None:
        return read_rgb(source)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def seed_for(name: str, base: int) -> int:
    """Stable per-image seed: same image always gets the same degradation."""
    digest = hashlib.blake2b(name.encode("utf-8"), digest_size=4).digest()
    return int((int(base) + int.from_bytes(digest, "big")) % (2**32))


def _resize_min_side(image: np.ndarray, min_side: int) -> np.ndarray:
    """Upscale so the short side is at least ``min_side``; never downscales here."""
    height, width = image.shape[:2]
    scale = min_side / max(1, min(height, width))
    if scale <= 1.0:
        return image
    return cv2.resize(
        image,
        (max(min_side, int(round(width * scale))), max(min_side, int(round(height * scale)))),
        interpolation=cv2.INTER_CUBIC,
    )


def resize_min_side(image: np.ndarray, min_side: int) -> np.ndarray:
    return _resize_min_side(image, min_side)


def _center_crop(image: np.ndarray, size: int) -> np.ndarray:
    height, width = image.shape[:2]
    top = max(0, (height - size) // 2)
    left = max(0, (width - size) // 2)
    return image[top : top + size, left : left + size]


def center_crop(image: np.ndarray, size: int) -> np.ndarray:
    return _center_crop(image, size)


def _to_tensor(image: np.ndarray) -> torch.Tensor:
    array = np.ascontiguousarray(image.transpose(2, 0, 1))
    return torch.from_numpy(array).float().div_(255.0)


class RestorationDataset(Dataset):
    """Returns ``{"degraded", "clean", "name"}`` tensors in [0, 1], CHW."""

    def __init__(
        self,
        paths: Iterable[str | Path],
        cfg: dict,
        train: bool,
        patch_size: int | None = None,
        tier: str | None = None,
    ) -> None:
        self.paths = [Path(path) for path in paths]
        if not self.paths:
            raise ValueError("dataset received no images")
        self.cfg = cfg
        self.degradation = cfg["degradation"]
        self.train = train
        self.patch_size = int(patch_size or cfg["data"]["patch_size"])
        self.tier = tier or cfg["data"].get("val_tier", "medium")
        self.seed = int(cfg["project"]["seed"])
        self.val_seed = int(cfg["project"]["val_seed"])
        self.flip_prob = float(cfg["data"].get("train_flip_prob", 0.5))
        self.rotate_prob = float(cfg["data"].get("train_rotate90_prob", 0.5))

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str]:
        path = self.paths[index]
        image = _resize_min_side(read_rgb_capped(path, self.patch_size), self.patch_size)

        if self.train:
            rng = np.random.default_rng(int(np.random.randint(0, 2**31 - 1)))
            image = self._random_crop(image, rng)
            image = self._augment(image, rng)
            pipeline = DegradationPipeline(self.degradation, seed=int(rng.integers(0, 2**31 - 1)))
            degraded = pipeline(image)
        else:
            image = _center_crop(image, self.patch_size)
            pipeline = DegradationPipeline(self.degradation, seed=seed_for(path.name, self.val_seed))
            degraded = pipeline(image, tier=self.tier)

        return {
            "degraded": _to_tensor(degraded),
            "clean": _to_tensor(image),
            "name": path.name,
        }

    def _random_crop(self, image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        height, width = image.shape[:2]
        top = int(rng.integers(0, max(1, height - self.patch_size + 1)))
        left = int(rng.integers(0, max(1, width - self.patch_size + 1)))
        return image[top : top + self.patch_size, left : left + self.patch_size]

    def _augment(self, image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        if rng.random() < self.flip_prob:
            image = np.ascontiguousarray(image[:, ::-1])
        if rng.random() < self.flip_prob:
            image = np.ascontiguousarray(image[::-1])
        if rng.random() < self.rotate_prob:
            image = np.ascontiguousarray(np.rot90(image, k=int(rng.integers(1, 4))))
        return image
