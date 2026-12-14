"""90/10 split by image, before any degradation. Lists are committed."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from src.data.dataset import list_images
from src.utils.config import apply_profile, get, load_config


def split_names(names: list[str], val_fraction: float, seed: int) -> tuple[list[str], list[str]]:
    """Deterministic, disjoint split of image names."""
    if not names:
        raise ValueError("no images to split")
    ordered = sorted(set(names))
    order = np.random.default_rng(int(seed)).permutation(len(ordered))
    n_val = max(1, int(round(len(ordered) * float(val_fraction))))
    n_val = min(n_val, len(ordered) - 1) if len(ordered) > 1 else 0
    val = sorted(ordered[int(i)] for i in order[:n_val])
    train = sorted(ordered[int(i)] for i in order[n_val:])
    return train, val


def write_lists(names: list[str], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(names) + "\n", encoding="utf-8")


def read_list(path: str | Path) -> list[str]:
    file = Path(path)
    if not file.is_file():
        raise FileNotFoundError(f"split list missing: {file}")
    return [line.strip() for line in file.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> int:
    parser = argparse.ArgumentParser(description="Split clean images 90/10")
    parser.add_argument("--config", default=None)
    parser.add_argument("--profile", default=None)
    args = parser.parse_args()

    cfg = apply_profile(load_config(args.config), args.profile)
    clean_dir = Path(get(cfg, "paths.clean_dir"))
    splits_dir = Path(get(cfg, "paths.splits_dir"))
    images = [path.name for path in list_images(clean_dir)]

    train, val = split_names(images, float(get(cfg, "data.val_fraction")), int(get(cfg, "data.split_seed")))
    write_lists(train, splits_dir / "train.txt")
    write_lists(val, splits_dir / "val.txt")
    print(f"images: {len(images)}  train: {len(train)}  val: {len(val)}")
    print(f"written: {splits_dir / 'train.txt'}, {splits_dir / 'val.txt'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
