"""Public benchmark export: tiers, checksums, metadata and the size guard."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from ednupscale.data.benchmark import TIERS, build
from ednupscale.utils.config import load_config


@pytest.fixture()
def benchmark_cfg(tmp_path: Path) -> dict:
    clean = tmp_path / "data" / "clean"
    splits = tmp_path / "data" / "splits"
    clean.mkdir(parents=True)
    splits.mkdir(parents=True)

    rng = np.random.default_rng(0)
    names = []
    rows = []
    for index in range(60):
        image = rng.integers(0, 256, (80, 80, 3), dtype=np.uint8)
        name = f"pexels_{index:05d}.jpg"
        cv2.imwrite(str(clean / name), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
        names.append(name)
        rows.append({"image_id": f"pexels_{index}", "notes": name, "license": "Pexels License",
                     "source_url": f"https://www.pexels.com/photo/{index}/", "author": "Test"})
    (splits / "val.txt").write_text("\n".join(names) + "\n", encoding="utf-8")

    from ednupscale.data.collect import CSV_COLUMNS

    with (tmp_path / "data" / "metadata.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    cfg = load_config()
    cfg["paths"].update(
        {
            "repo_root": str(Path(__file__).resolve().parents[1]),
            "clean_dir": str(clean),
            "splits_dir": str(splits),
            "metadata_csv": str(tmp_path / "data" / "metadata.csv"),
        }
    )
    return cfg


def test_build_writes_all_tiers(benchmark_cfg: dict, tmp_path: Path) -> None:
    out = tmp_path / "benchmark"
    summary = build(benchmark_cfg, out, limit=60, quality=90, min_images=1)
    assert summary["images"] == 60
    assert summary["metadata_rows"] == 60
    for tier in ("clean", *TIERS):
        assert len(list((out / tier).glob("*.jpg"))) == 60
    assert (out / "checksums.sha256").is_file()
    assert (out / "README.md").is_file()
    assert (out / "LICENSE-IMAGES.md").is_file()
    assert json.loads((out / "benchmark.json").read_text(encoding="utf-8"))["tiers"] == list(TIERS)


def test_guard_refuses_small_exports(benchmark_cfg: dict, tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        build(benchmark_cfg, tmp_path / "small", limit=60, quality=90, min_images=100)
