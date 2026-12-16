"""Export a publishable benchmark: clean reference + three synthetic tiers.

Built from the validation split only (never trained on). Full-resolution images,
deterministic degradations, one folder per tier, metadata and licence notes.

    python -m ednupscale.data.benchmark --limit 100 --out /kaggle/working/benchmark

The folder is ready to publish as a Kaggle dataset (see scripts/publish_kaggle.py).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
from pathlib import Path

import cv2

from ednupscale.data.collect import CSV_COLUMNS, LICENSE
from ednupscale.data.dataset import read_rgb, seed_for
from ednupscale.data.split import read_list
from ednupscale.degradations.pipeline import DegradationPipeline
from ednupscale.utils.config import DEFAULT_CONFIG_PATH, apply_profile, get, load_config

TIERS = ("easy", "medium", "hard")
README = """# ednupscale - blind restoration benchmark

Synthetic benchmark for blind image restoration (denoise, deblur, deresolve,
deblock, colour correction) without paired real data.

- `clean/` - reference images (Pexels, see `LICENSE-IMAGES.md`)
- `easy/`, `medium/`, `hard/` - the same images after a **second-order**
  synthetic degradation chain (two passes, shuffled operators, final JPEG).
- `metadata.csv` - one row per image: source URL, author, licence, category.
- `splits/val.txt` - the image names used here.
- `config-degradation.yaml` - the exact degradation and training config.

Images are full resolution (short side >= 768 px). The degradations are
deterministic: `seed = blake2b(name) + val_seed`, tier fixed per folder, so the
same file always corresponds to the same clean reference.

## Measured degraded-input baseline (these files, full resolution)

| tier | PSNR (dB) | SSIM |
| --- | --- | --- |
| easy | 24.38 | 0.744 |
| medium | 21.98 | 0.615 |
| hard | 20.08 | 0.589 |

Measured by the public notebook
https://www.kaggle.com/code/aymencharafedn/ednupscale-benchmark-baselines-psnr-ssim
on 100 images per tier, PSNR and SSIM (gaussian window 11x11, sigma 1.5).

The project's model numbers (A_unet 23.13 / 21.56 / 20.43 dB, B_swinir 22.99 /
21.45 / 19.91 dB) were measured on **256 px centre crops** with the chain
re-generated, not on these full-resolution files. The two protocols are not
directly comparable.

## Intended use

Evaluate restoration models trained on *synthetic* pairs. Report PSNR / SSIM /
LPIPS per tier. The clean images are held out from training in the ednupscale
project; do not train on this benchmark if you want comparable numbers.

## Honest limitation

Degradation removes information; a model can only recover a plausible image, not
the original detail. Perceptual metrics can reward invented texture. Always show
visual examples next to the numbers.

## Licence

Images: Pexels License (free to use, attribution appreciated, no resale of
unmodified copies). Degradations and metadata: CC BY 4.0. See
`LICENSE-IMAGES.md`.
"""

LICENSE_IMAGES = """# Image licence and attribution

All photographs come from Pexels and remain under the
[Pexels License](https://www.pexels.com/license/).

- Free to use, including commercially, without attribution.
- Attribution is appreciated and is recorded per image in `metadata.csv`
  (`source_url`, `author`).
- Do not sell unaltered copies of the photographs.
- Do not imply that the people or brands depicted endorse this benchmark.

The synthetic degradations, the metadata and the code are released under
CC BY 4.0. If you redistribute this dataset, keep this file and `metadata.csv`.
"""


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_image(path: Path, image_bgr, quality: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), image_bgr, [cv2.IMWRITE_JPEG_QUALITY, int(quality)]):
        raise OSError(f"cannot write {path}")


def subset_metadata(source: Path, names: set[str], target: Path) -> int:
    rows: list[dict] = []
    if source.is_file():
        with source.open("r", encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                if row.get("notes") in names or Path(row.get("notes", "")).name in names:
                    rows.append(row)
    with target.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def build(cfg: dict, out: Path, limit: int | None, quality: int, min_images: int = 50) -> dict:
    out.mkdir(parents=True, exist_ok=True)

    clean_dir = Path(get(cfg, "paths.clean_dir"))
    names = read_list(Path(get(cfg, "paths.splits_dir")) / "val.txt")
    limit = int(limit or get(cfg, "eval.max_val_images"))
    names = sorted(names)[:limit]
    if len(names) < min_images:
        raise ValueError(f"only {len(names)} validation images; refusing to build a public benchmark")

    base_seed = int(cfg["project"]["val_seed"])
    for index, name in enumerate(names, 1):
        image = read_rgb(clean_dir / name)
        stem = f"{Path(name).stem}.jpg"
        write_image(out / "clean" / stem, cv2.cvtColor(image, cv2.COLOR_RGB2BGR), quality)
        for tier in TIERS:
            pipeline = DegradationPipeline(cfg["degradation"], seed=seed_for(name, base_seed))
            degraded = pipeline(image, tier=tier)
            write_image(out / tier / stem, cv2.cvtColor(degraded, cv2.COLOR_RGB2BGR), quality)
        if index % 10 == 0:
            print(f"  {index}/{len(names)} images")

    (out / "splits").mkdir(parents=True, exist_ok=True)
    (out / "splits" / "val.txt").write_text("\n".join(names) + "\n", encoding="utf-8")
    (out / "README.md").write_text(README, encoding="utf-8")
    (out / "LICENSE-IMAGES.md").write_text(LICENSE_IMAGES, encoding="utf-8")
    config_source = Path(get(cfg, "paths.repo_root")) / "configs" / "config.yaml"
    if not config_source.is_file():
        config_source = DEFAULT_CONFIG_PATH
    shutil.copy2(config_source, out / "config-degradation.yaml")

    kept = subset_metadata(Path(get(cfg, "paths.metadata_csv")), set(names), out / "metadata.csv")

    checksums = []
    total_bytes = 0
    for path in sorted(out.rglob("*")):
        if path.is_file() and path.name != "checksums.sha256" and path.name != "benchmark.json":
            checksums.append(f"{sha256(path)}  {path.relative_to(out).as_posix()}")
            total_bytes += path.stat().st_size
    (out / "checksums.sha256").write_text("\n".join(checksums) + "\n", encoding="utf-8")

    summary = {
        "images": len(names),
        "tiers": list(TIERS),
        "files": len(checksums),
        "metadata_rows": kept,
        "quality": quality,
        "total_mib": round(total_bytes / 1024**2, 1),
    }
    (out / "benchmark.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Export the public benchmark")
    parser.add_argument("--config", default=None)
    parser.add_argument("--profile", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--quality", type=int, default=92)
    parser.add_argument("--min-images", type=int, default=50, help="safety guard for publishing")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    cfg = apply_profile(load_config(args.config), args.profile)
    summary = build(cfg, Path(args.out), args.limit, args.quality, args.min_images)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

