"""Dataset shapes, ranges, alignment and validation determinism."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

from ednupscale.data.dataset import RestorationDataset, list_images, read_rgb
from ednupscale.utils.config import load_config


def _make_images(root: Path, count: int, size: int = 128, seed: int = 0) -> list[Path]:
    rng = np.random.default_rng(seed)
    root.mkdir(parents=True, exist_ok=True)
    paths = []
    for index in range(count):
        image = rng.integers(0, 256, (size, size, 3), dtype=np.uint8)
        cv2.rectangle(image, (10, 10), (size // 2, size // 2), (255, 255, 255), -1)
        path = root / f"img_{index}.png"
        cv2.imwrite(str(path), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
        paths.append(path)
    return paths


@pytest.fixture()
def cfg() -> dict:
    return load_config()


def test_list_images_sorted(tmp_path: Path) -> None:
    _make_images(tmp_path, 3)
    names = [path.name for path in list_images(tmp_path)]
    assert names == sorted(names)
    assert len(names) == 3


def test_train_item_shapes_ranges(tmp_path: Path, cfg: dict) -> None:
    paths = _make_images(tmp_path, 2)
    dataset = RestorationDataset(paths, cfg, train=True, patch_size=64)
    item = dataset[0]
    degraded, clean = item["degraded"], item["clean"]
    assert degraded.shape == clean.shape == (3, 64, 64)
    assert degraded.dtype == torch.float32
    assert 0.0 <= float(degraded.min()) and float(degraded.max()) <= 1.0
    assert 0.0 <= float(clean.min()) and float(clean.max()) <= 1.0
    assert not torch.equal(degraded, clean)
    assert item["name"] == paths[0].name


def test_validation_is_deterministic(tmp_path: Path, cfg: dict) -> None:
    paths = _make_images(tmp_path, 2)
    first = RestorationDataset(paths, cfg, train=False, patch_size=64)
    second = RestorationDataset(paths, cfg, train=False, patch_size=64)
    assert torch.equal(first[0]["degraded"], second[0]["degraded"])
    assert torch.equal(first[0]["clean"], second[0]["clean"])


def test_validation_tier_is_respected(tmp_path: Path, cfg: dict) -> None:
    paths = _make_images(tmp_path, 1)
    easy = RestorationDataset(paths, cfg, train=False, patch_size=64, tier="easy")
    hard = RestorationDataset(paths, cfg, train=False, patch_size=64, tier="hard")
    assert not torch.equal(easy[0]["degraded"], hard[0]["degraded"])


def test_empty_dataset_is_rejected(cfg: dict) -> None:
    with pytest.raises(ValueError):
        RestorationDataset([], cfg, train=True)


def test_read_rgb_roundtrip(tmp_path: Path) -> None:
    image = np.zeros((8, 8, 3), np.uint8)
    image[..., 0] = 200
    path = tmp_path / "red.png"
    cv2.imwrite(str(path), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
    assert read_rgb(path)[0, 0, 0] == 200


def test_capped_read_shrinks_large_jpegs(tmp_path: Path) -> None:
    from ednupscale.data.dataset import read_rgb_capped

    image = np.random.default_rng(0).integers(0, 256, (512, 512, 3), dtype=np.uint8)
    path = tmp_path / "big.jpg"
    cv2.imwrite(str(path), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
    # 512 px short side, min side 128 -> decoded at 1/4 (DCT scaling)
    assert read_rgb_capped(path, 128).shape == (128, 128, 3)
    # small request keeps the full resolution
    assert read_rgb_capped(path, 512).shape == (512, 512, 3)
    # PNG never uses DCT scaling
    png = tmp_path / "big.png"
    cv2.imwrite(str(png), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
    assert read_rgb_capped(png, 128).shape == (512, 512, 3)
