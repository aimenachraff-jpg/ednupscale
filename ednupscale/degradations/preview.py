"""Write a 2-row realism grid: clean thumbnails on top, degraded below.

    python -m ednupscale.degradations.preview --data-dir data/clean --n 20 --out grid.png
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

from ednupscale.data.dataset import list_images, read_rgb
from ednupscale.degradations.pipeline import DegradationPipeline
from ednupscale.utils.config import apply_profile, get, load_config

THUMB = 256


def build_grid(paths: list[Path], cfg: dict, n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(int(seed))
    picks = rng.choice(len(paths), size=min(n, len(paths)), replace=False)
    clean_row: list[np.ndarray] = []
    degraded_row: list[np.ndarray] = []

    for index in picks:
        thumbnail = cv2.resize(read_rgb(paths[index]), (THUMB, THUMB), interpolation=cv2.INTER_AREA)
        pipeline = DegradationPipeline(cfg, seed=int(rng.integers(0, 2**31 - 1)))
        degraded = pipeline(thumbnail)
        clean_row.append(cv2.cvtColor(thumbnail, cv2.COLOR_RGB2BGR))
        labelled = cv2.cvtColor(degraded, cv2.COLOR_RGB2BGR)
        cv2.putText(
            labelled,
            pipeline.last_tier or "?",
            (8, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 255),
            2,
            cv2.LINE_AA,
        )
        degraded_row.append(labelled)

    return np.vstack([np.hstack(clean_row), np.hstack(degraded_row)])


def main() -> int:
    parser = argparse.ArgumentParser(description="Degradation realism grid")
    parser.add_argument("--config", default=None)
    parser.add_argument("--profile", default=None)
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--n", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="outputs/degradation_grid.png")
    args = parser.parse_args()

    cfg = apply_profile(load_config(args.config), args.profile)
    data_dir = Path(args.data_dir or get(cfg, "paths.clean_dir"))
    paths = list_images(data_dir)
    grid = build_grid(paths, cfg["degradation"], args.n, args.seed)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), grid)
    print(f"images: {len(paths)}  samples: {min(args.n, len(paths))}")
    print(f"grid: {out}  {grid.shape[1]}x{grid.shape[0]} px")
    return 0


if __name__ == "__main__":
    sys.exit(main())
