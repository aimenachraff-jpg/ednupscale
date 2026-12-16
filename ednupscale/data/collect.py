"""Pexels collector with quality/dedup filters. Kaggle only.

    export PEXELS_API_KEY=...           # or use a Kaggle Secret
    python -m ednupscale.data.collect --per-category 375

Never run this locally: it downloads images. The licence of every kept image is
recorded in ``data/metadata.csv``; images themselves stay on Kaggle.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import time
import urllib.parse
import urllib.request
from pathlib import Path

import cv2
import numpy as np

from ednupscale.utils.config import apply_profile, get, load_config

API_URL = "https://api.pexels.com/v1/search"
SOURCE = "pexels"
LICENSE = "Pexels License"
USER_AGENT = "ednupscale-research/0.1"

CATEGORY_QUERIES = {
    "portrait": ["portrait person face", "portrait studio", "candid portrait"],
    "landscape": ["landscape mountains", "landscape lake sunset", "forest landscape"],
    "urban": ["city street architecture", "urban skyscraper", "street photography city"],
    "indoor": ["living room interior", "indoor architecture", "cozy interior"],
    "night": ["night city lights", "night street long exposure", "night sky stars"],
    "text_signs": ["street sign text", "shop sign lettering", "billboard typography"],
    "food": ["food plate closeup", "food photography", "dessert table"],
    "texture": ["texture pattern closeup", "wood texture", "fabric texture"],
}

CSV_COLUMNS = [
    "image_id", "source", "source_url", "author", "license", "category",
    "width_orig", "height_orig", "width_final", "height_final",
    "short_side_orig", "laplacian_var", "phash", "status", "notes",
]


def api_get(url: str, key: str, retries: int = 3) -> dict:
    for attempt in range(retries):
        request = urllib.request.Request(
            url, headers={"Authorization": key, "User-Agent": USER_AGENT}
        )
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                return json.loads(response.read().decode("utf-8"))
        except Exception:  # noqa: BLE001
            if attempt == retries - 1:
                raise
            time.sleep(5 * (attempt + 1))
    raise RuntimeError("unreachable")


def download(url: str, retries: int = 2) -> bytes:
    for attempt in range(retries):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(request, timeout=60) as response:
                return response.read()
        except Exception:  # noqa: BLE001
            if attempt == retries - 1:
                raise
            time.sleep(3)
    raise RuntimeError("unreachable")


def decode(data: bytes) -> np.ndarray | None:
    array = np.frombuffer(data, np.uint8)
    image = cv2.imdecode(array, cv2.IMREAD_COLOR)
    if image is None:
        return None
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def phash(image: np.ndarray) -> int:
    """64-bit DCT perceptual hash."""
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    small = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    coefficients = cv2.dct(small)[:8, :8].flatten()
    bits = coefficients > float(np.median(coefficients[1:]))
    value = 0
    for bit in bits:
        value = (value << 1) | int(bool(bit))
    return value


def hamming(a: int, b: int) -> int:
    return int(bin(a ^ b).count("1"))


def load_existing(metadata: Path) -> tuple[set[str], dict[str, int], list[int]]:
    if not metadata.is_file():
        return set(), {}, []
    seen: set[str] = set()
    counts: dict[str, int] = {}
    hashes: list[int] = []
    with metadata.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row.get("status") != "kept":
                continue
            seen.add(row["image_id"])
            counts[row["category"]] = counts.get(row["category"], 0) + 1
            if row.get("phash"):
                hashes.append(int(row["phash"]))
    return seen, counts, hashes


def human_gib(value: float) -> float:
    return round(value / 1024**3, 2)


def main() -> int:
    parser = argparse.ArgumentParser(description="Download and filter Pexels images")
    parser.add_argument("--config", default=None)
    parser.add_argument("--profile", default=None)
    parser.add_argument("--per-category", type=int, default=None)
    parser.add_argument("--categories", nargs="+", default=None)
    parser.add_argument("--max-pages", type=int, default=30)
    parser.add_argument("--api-key-env", default="PEXELS_API_KEY")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    key = os.environ.get(args.api_key_env, "")
    if not key:
        raise SystemExit(f"missing API key: set the {args.api_key_env} environment variable")

    cfg = apply_profile(load_config(args.config), args.profile)
    clean_dir = Path(get(cfg, "paths.clean_dir"))
    metadata_path = Path(get(cfg, "paths.metadata_csv"))
    clean_dir.mkdir(parents=True, exist_ok=True)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)

    target = args.per_category or int(get(cfg, "data.images_per_category_target"))
    min_side = int(get(cfg, "data.min_short_side"))
    lap_min = float(get(cfg, "data.blur_laplacian_threshold"))
    hash_max = int(get(cfg, "data.phash_hamming_threshold"))
    categories = args.categories or list(get(cfg, "data.categories"))

    seen, counts, hashes = load_existing(metadata_path)
    new_file = not metadata_path.is_file()
    handle = metadata_path.open("a", encoding="utf-8", newline="")
    writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
    if new_file:
        writer.writeheader()

    kept = rejected = duplicates = 0
    for category in categories:
        queries = CATEGORY_QUERIES[category]
        page_size = 80
        for page in range(1, args.max_pages + 1):
            if counts.get(category, 0) >= target:
                break
            if shutil.disk_usage(clean_dir).free < 2 * 1024**3:
                print("disk: less than 2 GiB free, stopping")
                break

            query = queries[(page - 1) % len(queries)]
            params = urllib.parse.urlencode({"query": query, "per_page": page_size, "page": page})
            try:
                payload = api_get(f"{API_URL}?{params}", key)
            except Exception as exc:  # noqa: BLE001
                print(f"api error on {category} page {page}: {exc}")
                break

            photos = payload.get("photos", [])
            if not photos:
                break

            for photo in photos:
                if counts.get(category, 0) >= target:
                    break
                image_id = f"pexels_{photo['id']}"
                if image_id in seen:
                    continue
                try:
                    image = decode(download(photo["src"]["original"]))
                except Exception as exc:  # noqa: BLE001
                    rejected += 1
                    print(f"  download failed {image_id}: {exc}")
                    continue
                if image is None:
                    rejected += 1
                    continue

                height, width = image.shape[:2]
                short_side = min(height, width)
                if short_side < min_side:
                    rejected += 1
                    continue

                gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
                variance = float(cv2.Laplacian(gray, cv2.CV_64F).var())
                if variance < lap_min:
                    rejected += 1
                    continue

                digest = phash(image)
                if any(hamming(digest, other) <= hash_max for other in hashes):
                    duplicates += 1
                    continue

                factor = max(2, int(round(short_side / 512)))
                final = cv2.resize(
                    image,
                    (max(1, width // factor), max(1, height // factor)),
                    interpolation=cv2.INTER_AREA,
                )
                final = cv2.cvtColor(final, cv2.COLOR_RGB2BGR)
                if args.dry_run:
                    print(f"  would keep {image_id} {width}x{height} -> {final.shape[1]}x{final.shape[0]}")
                else:
                    cv2.imwrite(str(clean_dir / f"{image_id}.png"), final)
                    writer.writerow({
                        "image_id": image_id,
                        "source": SOURCE,
                        "source_url": photo.get("url", ""),
                        "author": photo.get("photographer", ""),
                        "license": LICENSE,
                        "category": category,
                        "width_orig": width,
                        "height_orig": height,
                        "width_final": final.shape[1],
                        "height_final": final.shape[0],
                        "short_side_orig": short_side,
                        "laplacian_var": round(variance, 2),
                        "phash": digest,
                        "status": "kept",
                        "notes": query,
                    })
                    handle.flush()
                seen.add(image_id)
                hashes.append(digest)
                counts[category] = counts.get(category, 0) + 1
                kept += 1

            print(f"{category}: {counts.get(category, 0)}/{target} (page {page}, kept {kept}, rejected {rejected}, dup {duplicates})")
            time.sleep(1.0)

    handle.close()
    usage = shutil.disk_usage(clean_dir)
    print(f"kept {kept}, rejected {rejected}, duplicates {duplicates}")
    print(f"clean images: {len(list(clean_dir.glob('*.png')))}  metadata: {metadata_path}")
    print(f"disk: {human_gib(usage.used)} GiB used, {human_gib(usage.free)} GiB free")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
