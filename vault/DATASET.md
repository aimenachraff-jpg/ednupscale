---
tags:
  - dataset
  - ednupscale
status: planned
---

# Dataset

Nothing downloaded yet (collector implemented, never executed). Counts stay `—`
until the Phase 1 run reports them.
Related: [[PHASES]] · [[DECISIONS]] · [[PROJECT]]

## Sources and licences

| Source | Role | Licence note |
| --- | --- | --- |
| Pexels API | primary | Pexels licence: free use and modification, attribution not required, no reselling unaltered copies. Record the per-image URL. |
| DIV2K | fallback / extension | academic research release; keep for non-commercial research only. |
| Flickr2K | fallback / extension | research use; per-image origin varies, record it. |
| Unsplash API | optional | Unsplash licence; API terms require attribution and hotlinking. Only if confirmed for this research use. |

Every kept image gets a row in `data/metadata.csv`; the CSV is committed, the
images are not. Licence fields are filled at download time — never assumed.

## Target content

8 balanced categories, 375 images each (~3000 total):
portrait, landscape, urban, indoor, night, text_signs, food, texture.

| Category | Count |
| --- | --- |
| portrait | — |
| landscape | — |
| urban | — |
| indoor | — |
| night | — |
| text_signs | — |
| food | — |
| texture | — |
| **total kept** | — |

## Filters (values in config)

- short side ≥ 1024 px, else drop
- Laplacian variance ≥ 60, else drop (blurry)
- perceptual hash Hamming distance ≤ 6 → duplicate, drop
- ~2x INTER_AREA downscale, saved as PNG (removes old compression artefacts)
- final target: 512 px short side after downscale

## metadata.csv columns

`image_id, source, source_url, author, license, category, width_orig, height_orig,
width_final, height_final, short_side_orig, laplacian_var, phash, status, notes`

## Splits

90/10 by image, before any degradation, seed `split_seed: 2024`.
`data/splits/train.txt` and `val.txt` are committed.

## Real test photos

50–100 genuinely degraded photos, private Kaggle dataset
`/kaggle/input/ednupscale-real-photos`. Never used for training or validation,
never redistributed. No ground truth → visual comparison only.

## Disk budget

Kaggle working cap 20 GB. Clean PNGs at ~512 px short side dominate; measure
after Phase 1 and record real usage here instead of estimating.
