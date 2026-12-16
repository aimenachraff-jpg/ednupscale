"""Subset selection from a Pexels-style mirror: categories, determinism, metadata."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from ednupscale.data.select import category_of, photo_id, pick, select


def _write(path: Path, seed: int) -> None:
    rng = np.random.default_rng(seed)
    image = np.full((96, 96, 3), 120, np.uint8)
    cv2.rectangle(image, (8, 8), (60, 60), (30, 160, 200), -1)
    cv2.circle(image, (70, 70), 16, (200, 40, 40), -1)
    image = np.clip(image.astype(np.int16) + rng.integers(-30, 30, image.shape), 0, 255).astype(np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), image)


@pytest.fixture()
def mirror(tmp_path: Path) -> Path:
    root = tmp_path / "mirror" / "images"
    for index in range(3):
        _write(root / f"{index}-person-face-portrait-90000{index}.jpg", index)
        _write(root / f"{index}-mountain-lake-landscape-91000{index}.jpg", 10 + index)
        _write(root / f"{index}-city-street-building-92000{index}.jpg", 20 + index)
    attributes = [
        {"id": 900000, "url": "https://www.pexels.com/photo/900000/", "photographer": "Alice"},
        {"id": 900001, "url": "https://www.pexels.com/photo/900001/", "photographer": "Bob"},
    ]
    (root.parent / "attributes_df.json").write_text(json.dumps(attributes), encoding="utf-8")
    return root


def test_category_of() -> None:
    assert category_of("1-person-face-123.jpg") == "portrait"
    assert category_of("2-mountain-lake-123.jpg") == "landscape"
    assert category_of("3-city-street-123.jpg") == "urban"
    assert category_of("4-night-neon-123.jpg") == "night"
    assert category_of("5-wood-texture-123.jpg") == "texture"
    assert category_of("6-unknown-123.jpg") == "other"


def test_photo_id() -> None:
    assert photo_id("1-person-face-2586334.jpg") == "2586334"
    assert photo_id("no-digits.jpg") == "no-digits"


def test_pick_is_deterministic_and_capped(mirror: Path) -> None:
    from ednupscale.data.dataset import list_images

    files = list_images(mirror)
    first = pick(files, per_category=2, seed=7)
    second = pick(files, per_category=2, seed=7)
    assert [path.name for path in first] == [path.name for path in second]
    assert len(first) == 6
    assert len({category_of(path.name) for path in first}) == 3


def test_select_copies_and_records(mirror: Path, tmp_path: Path) -> None:
    target = tmp_path / "clean"
    summary = select(mirror, target, per_category=2, seed=7, min_short_side=64, lap_min=1.0, hash_max=-1)
    assert summary["kept"] == 6
    assert len(list(target.glob("*.jpg"))) == 6

    with (tmp_path / "metadata.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 6
    assert all(row["license"] == "Pexels License" for row in rows)
    assert all(row["source_url"].startswith("https://") for row in rows)
    assert any(row["author"] == "Alice" for row in rows)
    assert summary["per_category"]["portrait"] == 2


def test_select_is_reproducible(mirror: Path, tmp_path: Path) -> None:
    first = select(mirror, tmp_path / "a", 2, 3, 64, 1.0, -1)
    second = select(mirror, tmp_path / "b", 2, 3, 64, 1.0, -1)
    assert sorted((tmp_path / "a").glob("*.jpg")) != []
    assert sorted(path.name for path in (tmp_path / "a").glob("*.jpg")) == sorted(
        path.name for path in (tmp_path / "b").glob("*.jpg")
    )
    assert first["per_category"] == second["per_category"]


def test_local_pool_downscales_and_records_real_size(mirror: Path, tmp_path: Path) -> None:
    target = tmp_path / "local"
    summary = select(mirror, target, 2, 7, 64, 1.0, -1, downscale=2, quality=90)
    assert summary["downscale"] == 2
    image = cv2.imread(str(next(target.glob("*.jpg"))))
    assert max(image.shape[:2]) <= 48  # 96 px source at 2x
    with (tmp_path / "metadata.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert int(rows[0]["width_final"]) == image.shape[1]
    assert int(rows[0]["width_orig"]) == 96


def test_fast_pool_copies_without_decoding(mirror: Path, tmp_path: Path) -> None:
    target = tmp_path / "fast"
    summary = select(mirror, target, 3, 7, 64, 999.0, 0, fast=True)
    assert summary["fast"] is True
    assert summary["kept"] == 9  # 3 categories x 3 available, blur filter skipped
    assert len(list(target.glob("*.jpg"))) == summary["kept"]
    # unchanged bytes, and the blur filter is skipped on purpose
    with (tmp_path / "metadata.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert all(int(row["width_orig"]) == 96 for row in rows)
    assert all(row["laplacian_var"] == "" for row in rows)


def test_attach_writes_metadata_without_copying(mirror: Path, tmp_path: Path) -> None:
    from ednupscale.data.select import attach

    names = sorted(path.name for path in mirror.glob("*.jpg"))[:3]
    before = len(list(mirror.glob("*")))
    summary = attach(mirror, names, tmp_path / "metadata.csv")
    assert summary["rows"] == 3
    assert len(list(mirror.glob("*"))) == before
    assert not (tmp_path / "clean").exists()

    with (tmp_path / "metadata.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert [row["notes"] for row in rows] == sorted(names)
    assert all(row["source_url"].startswith("https://") for row in rows)
