"""90/10 split by image, before any degradation. Lists are committed."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from ednupscale.data.dataset import list_images
from ednupscale.utils.config import apply_profile, get, load_config


def split_names(
    names: list[str], val_fraction: float, seed: int, val_count: int | None = None
) -> tuple[list[str], list[str]]:
    """Deterministic, disjoint split of image names.

    ``val_count`` fixes the validation size (used when the pool is huge, where a
    fraction would give thousands of validation images nobody evaluates).
    """
    if not names:
        raise ValueError("no images to split")
    ordered = sorted(set(names))
    order = np.random.default_rng(int(seed)).permutation(len(ordered))
    if val_count and int(val_count) > 0:
        n_val = min(int(val_count), len(ordered) - 1) if len(ordered) > 1 else 0
    else:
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


def names_in(clean_dir: Path) -> list[str]:
    """Relative POSIX paths, so nested corpus folders keep working."""
    names: list[str] = []
    for path in list_images(clean_dir):
        try:
            names.append(path.relative_to(clean_dir).as_posix())
        except ValueError:
            names.append(path.name)
    return names


def main() -> int:
    parser = argparse.ArgumentParser(description="Split clean images 90/10")
    parser.add_argument("--config", default=None)
    parser.add_argument("--profile", default=None)
    parser.add_argument("--clean-dir", default=None, help="override paths.clean_dir")
    parser.add_argument("--val-count", type=int, default=None, help="fix the validation size")
    args = parser.parse_args()

    cfg = apply_profile(load_config(args.config), args.profile)
    clean_dir = Path(args.clean_dir or get(cfg, "paths.clean_dir"))
    splits_dir = Path(get(cfg, "paths.splits_dir"))
    images = names_in(clean_dir)

    val_count = args.val_count if args.val_count is not None else int(get(cfg, "data.val_count", 0) or 0)
    cap = int(get(cfg, "data.max_train_images", 0) or 0)
    if cap > 0 and len(images) > cap + max(1, val_count):
        rng = np.random.default_rng(int(get(cfg, "data.split_seed")))
        keep = rng.permutation(len(images))[: cap + max(1, val_count)]
        images = sorted(images[int(index)] for index in keep)
        print(f"pool capped at {len(images)} of the available images")

    train, val = split_names(
        images, float(get(cfg, "data.val_fraction")), int(get(cfg, "data.split_seed")), val_count
    )
    write_lists(train, splits_dir / "train.txt")
    write_lists(val, splits_dir / "val.txt")
    print(f"pool: {clean_dir}")
    print(f"images: {len(images)}  train: {len(train)}  val: {len(val)}")
    print(f"written: {splits_dir / 'train.txt'}, {splits_dir / 'val.txt'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
