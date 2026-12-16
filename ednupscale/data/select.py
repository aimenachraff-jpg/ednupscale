"""Select a ~3000-image training subset from a mounted Pexels mirror.

Runs on Kaggle only (the mirror is a Kaggle dataset). Images are copied as the
original JPEG bytes: no re-encoding, no extra compression. Every kept image gets
a row in ``data/metadata.csv`` with its licence and source URL.

    python -m ednupscale.data.select \
        --source /kaggle/input/pexels-110k-768p-min-jpg/images \
        --per-category 375

The mirror has no category field, so the category is inferred from descriptive
words in the filename (approximate, documented in the vault). Selection is
deterministic for a given seed: same source, same seed, same list.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from ednupscale.data.collect import CSV_COLUMNS, LICENSE, SOURCE, human_gib, phash, hamming
from ednupscale.data.dataset import IMAGE_EXTS
from ednupscale.utils.config import apply_profile, get, load_config

# First match wins: specific categories before broad ones.
CATEGORY_WORDS: dict[str, tuple[str, ...]] = {
    "text_signs": ("sign", "text", "typography", "letter", "word", "billboard", "graffiti", "poster", "label"),
    "food": ("food", "plate", "meal", "dessert", "dish", "fruit", "coffee", "drink", "cake", "bakery"),
    "night": ("night", "neon", "moon", "star", "fireworks", "long-exposure", "dark"),
    "portrait": ("person", "people", "portrait", "face", "man", "woman", "girl", "boy", "model", "smile", "hair", "child", "family", "couple", "beauty"),
    "landscape": ("landscape", "mountain", "lake", "sunset", "sunrise", "forest", "beach", "ocean", "sea", "sky", "nature", "field", "river", "valley", "hill", "waterfall", "cloud"),
    "urban": ("city", "street", "building", "architecture", "skyscraper", "bridge", "urban", "road", "traffic", "downtown"),
    "indoor": ("interior", "room", "home", "living", "kitchen", "bedroom", "furniture", "office", "indoor", "cafe", "restaurant"),
    "texture": ("texture", "pattern", "wood", "fabric", "marble", "brick", "abstract", "background"),
}
FALLBACK = "other"
_ID_RE = re.compile(r"(\d{4,})")


def category_of(name: str) -> str:
    """Match whole filename tags, not substrings ("texture" is not "text")."""
    tokens = set(re.split(r"[^a-z]+", name.lower()))
    for category, words in CATEGORY_WORDS.items():
        if any(word in tokens or f"{word}s" in tokens for word in words):
            return category
    return FALLBACK


def photo_id(name: str) -> str:
    numbers = _ID_RE.findall(Path(name).stem)
    return numbers[-1] if numbers else Path(name).stem


def load_attributes(source: Path) -> dict[str, dict]:
    """Best-effort map photo id -> Pexels attributes; structure is not assumed."""
    candidates = [
        source / "attributes_df.json",
        source.parent / "attributes_df.json",
        source.parent / f"{source.parent.name}.json",
    ]
    path = next((item for item in candidates if item.is_file()), None)
    if path is None:
        return {}

    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        print(f"attributes: cannot parse {path} ({exc}); falling back to URLs by id")
        return {}

    if isinstance(payload, dict):
        for key in ("images", "data", "records", "rows"):
            if isinstance(payload.get(key), list):
                payload = payload[key]
                break
        else:
            payload = list(payload.values())

    mapping: dict[str, dict] = {}
    if isinstance(payload, list):
        for row in payload:
            if not isinstance(row, dict):
                continue
            key = row.get("id") or row.get("photo_id") or row.get("image_id")
            if key is not None:
                mapping[str(key)] = row
    print(f"attributes: {len(mapping)} rows from {path.name}")
    return mapping


def scan(source: Path) -> list[Path]:
    files = sorted(path for path in source.rglob("*") if path.suffix.lower() in IMAGE_EXTS)
    if not files:
        raise FileNotFoundError(f"no images under {source}")
    return files


def pick(files: list[Path], per_category: int, seed: int) -> list[Path]:
    buckets: dict[str, list[Path]] = defaultdict(list)
    for path in files:
        buckets[category_of(path.name)].append(path)

    rng = np.random.default_rng(seed)
    chosen: list[Path] = []
    for category in CATEGORY_WORDS:
        bucket = sorted(buckets.get(category, []))
        if not bucket:
            print(f"  {category}: empty bucket")
            continue
        order = rng.permutation(len(bucket))
        take = min(per_category, len(order))
        chosen.extend(bucket[int(index)] for index in order[:take])
        if take < per_category:
            print(f"  {category}: only {take} available")

    if len(chosen) < per_category * len(CATEGORY_WORDS):
        pool = [path for path in buckets.get(FALLBACK, []) if path not in chosen]
        order = rng.permutation(len(pool))
        need = per_category * len(CATEGORY_WORDS) - len(chosen)
        chosen.extend(pool[int(index)] for index in order[:need])
    return sorted(chosen)


def image_size(path: Path) -> tuple[int, int]:
    """(width, height) from the JPEG/PNG header, without decoding pixels."""
    from PIL import Image

    with Image.open(path) as handle:
        return handle.size


def select(
    source: Path,
    target_dir: Path,
    per_category: int,
    seed: int,
    min_short_side: int,
    lap_min: float,
    hash_max: int,
    downscale: int = 1,
    quality: int = 92,
    fast: bool = False,
) -> dict:
    started = time.time()
    files = scan(source)
    print(f"source: {source}  images: {len(files)}")
    attributes = load_attributes(source)
    candidates = pick(files, per_category, seed)

    target_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    hashes: list[int] = []
    seen_names: set[str] = set()
    rejected = duplicates = 0
    per_cat: dict[str, int] = defaultdict(int)

    for index, path in enumerate(candidates, 1):
        if fast:
            # Header-only dimensions and straight byte copy: no pixel decode, so a
            # 12k-image local pool is minutes instead of an hour. Quality filters
            # are skipped (the mirror is curated at 768p min).
            try:
                width, height = image_size(path)
            except Exception:  # noqa: BLE001
                rejected += 1
                continue
            if min(height, width) < min_short_side:
                rejected += 1
                continue
            name = path.name
            if name in seen_names:
                name = f"{path.stem}_{index:04d}{path.suffix.lower()}"
            seen_names.add(name)
            shutil.copyfile(path, target_dir / name)
            row_id = photo_id(path.name)
            meta = attributes.get(row_id, {})
            rows.append(
                {
                    "image_id": f"pexels_{row_id}",
                    "source": SOURCE,
                    "source_url": meta.get("url") or f"https://www.pexels.com/photo/{row_id}/",
                    "author": meta.get("photographer") or meta.get("author") or "",
                    "license": LICENSE,
                    "category": category_of(path.name),
                    "width_orig": width,
                    "height_orig": height,
                    "width_final": width,
                    "height_final": height,
                    "short_side_orig": min(height, width),
                    "laplacian_var": "",
                    "phash": "",
                    "status": "kept",
                    "notes": name,
                }
            )
            per_cat[category_of(path.name)] += 1
            if index % 2000 == 0:
                print(f"  copied {index}/{len(candidates)}  kept {len(rows)}  rejected {rejected}")
            continue

        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            rejected += 1
            continue
        height, width = image.shape[:2]
        if min(height, width) < min_short_side:
            rejected += 1
            continue

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        variance = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        if variance < lap_min:
            rejected += 1
            continue

        digest = phash(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        if any(hamming(digest, other) <= hash_max for other in hashes):
            duplicates += 1
            continue

        name = path.name
        if name in seen_names:
            name = f"{path.stem}_{index:04d}{path.suffix.lower()}"
        seen_names.add(name)
        row_id = photo_id(path.name)
        meta = attributes.get(row_id, {})
        category = category_of(path.name)

        if downscale and int(downscale) > 1:
            small = cv2.resize(
                image,
                (max(1, width // int(downscale)), max(1, height // int(downscale))),
                interpolation=cv2.INTER_AREA,
            )
            target_name = f"{Path(name).stem}.jpg"
            cv2.imwrite(str(target_dir / target_name), small, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
            width_final, height_final = small.shape[1], small.shape[0]
        else:
            shutil.copyfile(path, target_dir / name)
            width_final, height_final = width, height

        rows.append(
            {
                "image_id": f"pexels_{row_id}",
                "source": SOURCE,
                "source_url": meta.get("url") or f"https://www.pexels.com/photo/{row_id}/",
                "author": meta.get("photographer") or meta.get("author") or "",
                "license": LICENSE,
                "category": category,
                "width_orig": width,
                "height_orig": height,
                "width_final": width_final,
                "height_final": height_final,
                "short_side_orig": min(height, width),
                "laplacian_var": round(variance, 2),
                "phash": digest,
                "status": "kept",
                "notes": name,
            }
        )
        hashes.append(digest)
        per_cat[category] += 1
        if index % 200 == 0:
            print(f"  scanned {index}/{len(candidates)}  kept {len(rows)}  rejected {rejected}  dup {duplicates}")

    rows.sort(key=lambda row: (row["category"], row["image_id"]))
    metadata_path = target_dir.parent / "metadata.csv"
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    with metadata_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "source": str(source),
        "available": len(files),
        "candidates": len(candidates),
        "kept": len(rows),
        "rejected": rejected,
        "duplicates": duplicates,
        "per_category": dict(sorted(per_cat.items())),
        "downscale": int(downscale),
        "quality": int(quality),
        "fast": bool(fast),
        "seed": seed,
        "min_short_side": min_short_side,
        "seconds": round(time.time() - started, 1),
        "disk_free_gib": human_gib(shutil.disk_usage(target_dir).free),
    }
    (target_dir.parent / "selection.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


def measure(path: Path) -> tuple[int, int, float]:
    """Decode once and return (width, height, laplacian variance)."""
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"cannot read image: {path}")
    height, width = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return width, height, float(cv2.Laplacian(gray, cv2.CV_64F).var())


def attach(source: Path, names: list[str], metadata_path: Path) -> dict:
    """Write metadata for an already-selected list without copying anything.

    Used when the corpus is trained straight off the read-only Kaggle mount: only
    the validation names are decoded (cheap) so the published benchmark can carry
    real provenance, while the 110k training pool stays untouched on the mount.
    """
    started = time.time()
    attributes = load_attributes(source)
    rows: list[dict] = []
    missing: list[str] = []
    for name in names:
        path = source / name
        if not path.is_file():
            missing.append(name)
            continue
        width, height, variance = measure(path)
        row_id = photo_id(path.name)
        meta = attributes.get(row_id, {})
        rows.append(
            {
                "image_id": f"pexels_{row_id}",
                "source": SOURCE,
                "source_url": meta.get("url") or f"https://www.pexels.com/photo/{row_id}/",
                "author": meta.get("photographer") or meta.get("author") or "",
                "license": LICENSE,
                "category": category_of(path.name),
                "width_orig": width,
                "height_orig": height,
                "width_final": width,
                "height_final": height,
                "short_side_orig": min(height, width),
                "laplacian_var": round(variance, 2),
                "phash": "",
                "status": "kept",
                "notes": name,
            }
        )

    rows.sort(key=lambda row: row["notes"])
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    with metadata_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "mode": "attach",
        "source": str(source),
        "metadata": str(metadata_path),
        "requested": len(names),
        "rows": len(rows),
        "missing": missing[:20],
        "seconds": round(time.time() - started, 1),
    }
    (metadata_path.parent / "selection.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Select a Pexels subset (or record metadata for one)")
    parser.add_argument("--config", default=None)
    parser.add_argument("--profile", default=None)
    parser.add_argument("--source", default=None, help="mounted images folder")
    parser.add_argument("--attach", default=None, help="metadata-only mode over this folder")
    parser.add_argument("--names-from", default=None, help="split list for --attach")
    parser.add_argument("--metadata", default=None, help="metadata.csv path")
    parser.add_argument("--target", default=None, help="clean image folder")
    parser.add_argument("--per-category", type=int, default=None)
    parser.add_argument("--downscale", type=int, default=None, help="INTER_AREA factor when copying a local pool")
    parser.add_argument("--quality", type=int, default=None, help="JPEG quality for the local pool")
    parser.add_argument("--fast", action="store_true", help="header-only dims + byte copy, no pixel decode")
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    cfg = apply_profile(load_config(args.config), args.profile)

    if args.attach:
        from ednupscale.data.split import read_list

        names_file = Path(args.names_from or (Path(get(cfg, "paths.splits_dir")) / "val.txt"))
        names = read_list(names_file)
        summary = attach(
            Path(args.attach),
            names,
            Path(args.metadata or get(cfg, "paths.metadata_csv")),
        )
        if summary["rows"] == 0:
            raise SystemExit("attach wrote no metadata rows")
        return 0

    if not args.source:
        raise SystemExit("--source is required unless --attach is used")
    per_category = args.per_category or int(get(cfg, "data.images_per_category_target"))
    summary = select(
        source=Path(args.source),
        target_dir=Path(args.target or get(cfg, "paths.clean_dir")),
        per_category=per_category,
        seed=int(args.seed if args.seed is not None else cfg["project"]["seed"]),
        min_short_side=int(get(cfg, "data.min_short_side")),
        lap_min=float(get(cfg, "data.blur_laplacian_threshold")),
        hash_max=int(get(cfg, "data.phash_hamming_threshold")),
        downscale=int(args.downscale if args.downscale is not None else get(cfg, "data.local_downscale", 1) or 1),
        quality=int(args.quality if args.quality is not None else get(cfg, "data.local_quality", 92) or 92),
        fast=bool(args.fast or get(cfg, "data.local_fast", False)),
    )
    if summary["kept"] == 0:
        raise SystemExit("selection kept no images")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
