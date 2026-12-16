---
tags:
  - dataset
  - ednupscale
status: measured on Kaggle; benchmark published
---

# Dataset

Primary source changed on 2026-12-14: instead of downloading through the Pexels
API (no key needed, no 110k API calls) the project selects its subset from a
public Kaggle mirror of the same source material. The API collector stays in the
repo as a fallback.

Related: [[PUBLISHING]] · [[PHASES]] · [[DECISIONS]] · [[PROJECT]]

## Source and licence

| Source | Role | Fact |
| --- | --- | --- |
| Kaggle mirror `innominate817/pexels-110k-768p-min-jpg` | primary | 110k Pexels JPEGs, short side ≥ 768 px, 61.9 GB, mounted read-only at `/kaggle/input` |
| Pexels API (`ednupscale/data/collect.py`) | fallback | needs `PEXELS_API_KEY`; same licence, slower, never executed |
| DIV2K / Flickr2K | extension | not used |

Licence: [Pexels License](https://www.pexels.com/license/) — free use and
modification, no resale of unaltered copies, attribution recorded per image.
`metadata.csv` carries `source_url` and `author` for every kept image; images
themselves are never committed and never redistributed by this repo (the public
benchmark is a separate, attributed release — see [[PUBLISHING]]).

## Selection (`ednupscale/data/select.py`)

- deterministic: seed `project.seed: 1337`, same source + seed → same list
- default `data.pool: local`: 1500 images × 8 categories ≈ **12k**, copied to
  `/tmp/ednupscale/data/clean` as the **original JPEG bytes** (no decode, no
  re-encode) after a header-only dimension check; ~5 GB, **measured 1,523 s**
  (~8 files/s off the read-only mount)
- category is **inferred from filename tags** (the mirror has no category field):
  whole-tag matching, first match wins, order text_signs → food → night →
  portrait → landscape → urban → indoor → texture; unmatched → `other`, used to
  fill a short category
- `pool: all` is still available but skipped the quality filters and reads the
  110k files off the mount at training time — that path stalled a 12 h session
  (see [[PROBLEMS]] P010)
- `pool: per_category` = the same copy with full filters (Laplacian + pHash) and
  optional 2× INTER_AREA downscale

## Counts — measured on Kaggle 2026-12-15/16 (`selection.json`)

Fast local pool, 1500 per category requested, no pixel decode, originals copied.

| Category | Target | Kept |
| --- | --- | --- |
| portrait | 1500 | 1500 |
| landscape | 1500 | 1500 |
| urban | 1500 | 1500 |
| indoor | 1500 | **711** (only 711 tagged images in the mirror) |
| night | 1500 | **1417** (only 1417) |
| text_signs | 1500 | **147** (only 147) |
| food | 1500 | 1500 |
| texture | 1500 | 1500 |
| other (fill) | — | 2225 |
| **total kept** | 12000 | **12000** |

Notes: the mirror has no category field, so short categories are topped up from
the unmatched pool (that is where the 2225 `other` images come from).
`attributes_df.json` was **not** found on the mount (`attributes: 0 rows`), so
`author` is empty and `source_url` falls back to
`https://www.pexels.com/photo/<id>/` built from the filename id. Copying 12,000
original JPEGs off the read-only mount took **1,523 s** (~8 files/s) in the A v7
run (v6 measured 1,499 s).

## metadata.csv columns

`image_id, source, source_url, author, license, category, width_orig, height_orig,
width_final, height_final, short_side_orig, laplacian_var, phash, status, notes`

## Splits

`data.val_count: 300` fixed validation images, deterministic seed
`data.split_seed: 2024`; measured **11,700 train / 300 val**. The 100-image
benchmark validation subset (`val.txt` from `benchmark/splits/`) is shipped
inside the public benchmark dataset. The full 300-image split files live in the
kernel's `/kaggle/working/results/`; the download is retried if the CLI's
pagination skipped that folder (see [[PROBLEMS]] P012).

## Published benchmark (`ednupscale-benchmark`)

https://www.kaggle.com/datasets/aymencharafedn/ednupscale-benchmark — status
`ready`, version 3. 100 validation images × `clean` / `easy` / `medium` / `hard`
= 407 files, 67.9 MiB; `metadata.csv` (100 rows), `checksums.sha256`,
`config-degradation.yaml` (exact config snapshot), `LICENSE-IMAGES.md`, `README.md`,
`benchmark.json`. Built by `ednupscale/data/benchmark.py` on Kaggle (70 s).

Same source images and chain as the evaluation, but **not the same protocol**: the
benchmark stores full-resolution tier files, while evaluation re-generates the
chain on 256 px centre crops. Measured on the published files (public notebook
`ednupscale-benchmark-baselines-psnr-ssim`): degraded input PSNR 24.38 / 21.98 /
20.08 dB, SSIM .744 / .615 / .589 (easy/medium/hard). The 21.61 / 20.35 / 18.79
input row in the model table is the 256-crop evaluation, not the full-res files.

## What the model actually sees

Random 256 px crops of the clean photos, degraded on the fly (second-order chain,
never stored). Validation uses fixed centre crops with one fixed seed per image,
tier `medium`, capped at `eval.max_val_images: 100`.

## Real test photos

50–100 genuinely degraded photos, private Kaggle dataset
`/kaggle/input/ednupscale-real-photos`. Never used for training or validation,
never redistributed, no ground truth → visual comparison only.

## Disk budget

The 12,000-image pool (~5 GB) lives in `/tmp/ednupscale/data` (root filesystem,
not collected). `/kaggle/working` holds the repo copy, checkpoints (A: ~54 MB for
both files, B: ~52 MB), reports, samples and the benchmark (~68 MiB zip).
Downloaded per run: ~131 MB (A) / ~131 MB (B): benchmark 400 JPEGs + checkpoints
+ logs/eval JSON + grids + kernel log.
