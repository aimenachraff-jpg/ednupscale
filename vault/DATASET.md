---
tags:
  - dataset
  - ednupscale
status: selector built, not yet executed on Kaggle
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
| Pexels API (`src/data/collect.py`) | fallback | needs `PEXELS_API_KEY`; same licence, slower, never executed |
| DIV2K / Flickr2K | extension | not used |

Licence: [Pexels License](https://www.pexels.com/license/) — free use and
modification, no resale of unaltered copies, attribution recorded per image.
`metadata.csv` carries `source_url` and `author` for every kept image; images
themselves are never committed and never redistributed by this repo (the public
benchmark is a separate, attributed release — see [[PUBLISHING]]).

## Selection (`src/data/select.py`)

- deterministic: seed `project.seed: 1337`, same source + seed → same list
- default `data.pool: local`: 1500 images × 8 categories ≈ **12k**, copied to
  `/tmp/ednupscale/data/clean` as the **original JPEG bytes** (no decode, no
  re-encode) after a header-only dimension check; ~5 GB, a few minutes
- category is **inferred from filename tags** (the mirror has no category field):
  whole-tag matching, first match wins, order text_signs → food → night →
  portrait → landscape → urban → indoor → texture; unmatched → `other`, used to
  fill a short category
- `pool: all` is still available but skipped the quality filters and reads the
  110k files off the mount at training time — that path stalled a 12 h session
  (see [[PROBLEMS]] P010)
- `pool: per_category` = the same copy with full filters (Laplacian + pHash) and
  optional 2× INTER_AREA downscale

## Counts — pending the Kaggle run

Filled from `selection.json` after the next kernel run. `—` means not measured.

| Category | Target | Kept |
| --- | --- | --- |
| portrait | 1500 | — |
| landscape | 1500 | — |
| urban | 1500 | — |
| indoor | 1500 | — |
| night | 1500 | — |
| text_signs | 1500 | — |
| food | 1500 | — |
| texture | 1500 | — |
| **total kept** | 12000 | — |

## metadata.csv columns

`image_id, source, source_url, author, license, category, width_orig, height_orig,
width_final, height_final, short_side_orig, laplacian_var, phash, status, notes`

## Splits

`data.val_count: 300` fixed validation images, deterministic seed
`data.split_seed: 2024`; the rest (~11.7k) trains. `data/splits/train.txt` and
`val.txt` are copied into the kernel output and committed once measured.

## What the model actually sees

Random 256 px crops of the clean photos, degraded on the fly (second-order chain,
never stored). Validation uses fixed centre crops with one fixed seed per image,
tier `medium`, capped at `eval.max_val_images: 100`.

## Real test photos

50–100 genuinely degraded photos, private Kaggle dataset
`/kaggle/input/ednupscale-real-photos`. Never used for training or validation,
never redistributed, no ground truth → visual comparison only.

## Disk budget

Corpus is written to `/kaggle/temp` (not `/kaggle/working`), so the 1.5–2 GB of
selected JPEGs never lands in the kernel output. Working holds checkpoints
(~40 MB), reports and the benchmark zip (~130 MB). Measure and record real usage
after the first run.
