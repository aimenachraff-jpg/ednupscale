---
tags:
  - publishing
  - ednupscale
status: published
---

# Publishing to Kaggle

Goal (user request, 2026-12-14): a public Kaggle **dataset** and a public Kaggle
**model**, so the work is usable by others and visible on the profile.

Related: [[DATASET]] · [[DECISIONS]] · [[EXPERIMENTS]]

## What gets published, and what never does

| Artifact | Kaggle kind | Public? | Contents |
| --- | --- | --- | --- |
| `ednupscale-benchmark` | Dataset | public | 100 validation images × {clean, easy, medium, hard} + metadata + licence notes + checksums |
| `ednupscale` | Model | public | one instance per experiment (`a-residual-unet`, `b-window-attention-unet`): `model.pt`, `config.yaml`, model card |
| `ednupscale-code` | Dataset | **private** | staged repo source attached to training kernels (GitHub repo is public since D034; the code dataset still pins the exact code for each run) |
| `ednupscale` (GitHub) | Repo + Python package | **public** | source, package `ednupscale` (wheel/sdist, CLI), vault, docs |
| raw Pexels corpus | — | never | stays on Kaggle, not redistributed |
| real degraded test photos | — | never | private, inference only |

## Rules

- Nothing is published from a smoke run: `scripts/publish_kaggle.py` refuses a
  checkpoint with no validation PSNR or a patch size < 128 px, and refuses a
  benchmark with fewer than 50 images.
- The benchmark contains **validation** images only — never trained on.
- Licence: images stay Pexels (attribution + licence file shipped inside the
  dataset); degradations, metadata and code are ours. Model weights: Apache 2.0.
- Every published artifact carries the measured numbers of that exact run; no
  estimate, no placeholder metric.

## Commands

```bash
# 1. push code + training kernel (writes /kaggle/working/results, incl. benchmark zip)
python scripts/kaggle_push.py --model A_unet --hours 6

# 2. fetch outputs
kaggle kernels output aymencharafedn/ednupscale-train-a-unet -p outputs/kaggle_a

# 3. publish (public by default, --private to stage first)
python scripts/publish_kaggle.py dataset --zip outputs/kaggle_a/benchmark.zip
python scripts/publish_kaggle.py model --model A_unet \
    --checkpoint outputs/kaggle_a/ednupscale/checkpoints/A_unet/best.pt \
    --eval outputs/kaggle_a/results/eval_A_unet.json
```

## Status

| Artifact | State |
| --- | --- |
| https://www.kaggle.com/datasets/aymencharafedn/ednupscale-benchmark | **public, `ready`, version 2** — 100 images × 4 folders (407 files, 67.9 MiB) + metadata, checksums, licence, config snapshot, README; usability **0.765 (76.5%)**, 5 tags |
| https://www.kaggle.com/models/aymencharafedn/ednupscale | **public** — PyTorch, instances `a-residual-unet` (val PSNR 21.56 dB) and `b-window-attention-unet` (21.46 dB) |
| `ednupscale-code` (private) | created, versioned with the kernels |
| `ednupscale-train-a-unet` kernel | v7 COMPLETE |
| `ednupscale-train-b-swinir` kernel | v5 COMPLETE |
| https://github.com/aimenachraff-jpg/ednupscale | **public** GitHub repo + installable package `ednupscale` (D034) |

Publishing notes:
- The model card is generated from the checkpoint's own `config` + the eval JSON;
  the pool size line now derives from `data.local_pool_per_category × categories`
  (was hardcoded 3000, fixed to 12,000 before uploading).
- The benchmark zip was rebuilt locally from the downloaded `benchmark/` folder
  (the kernel's `results/benchmark.zip` was not collected by `kernels output`).
- Model cards carry **no LPIPS** value because it was not measured (`null` in the
  eval JSON). Push a new version once LPIPS is run.
- 2026-12-16 metadata pass (live): dataset title/subtitle/description + 6 tags
  (`computer vision`, `image`, `deep learning`, `denoising`,
  `image super resolution`, `artificial intelligence`) applied and visible on the
  public page; `publish_kaggle.py dataset` now writes these fields (before it
  only wrote title/id/licence, so a new version would have dropped them).
- 2026-12-16 model cards: model-level description is now the family overview
  (A and B, baseline, benchmark link, usage, training data, limits); each
  instance overview is its full measured card (`model_card`). Pushed with
  `kaggle models update` / `kaggle models instances update`.
- Model tags: `ApiUpdateModelRequest` and the CLI expose no tags field, so the
  model carries title/subtitle/description and `tags: []` (dataset has the tags).
  Workaround for the CLI field-mask bug in `provenanceSources`: P012.
- 2026-12-16 GitHub public + packaging: `src/` → `ednupscale/`, `pyproject.toml`,
  Apache-2.0 `LICENSE`, console script `ednupscale`, config bundled in wheel;
  `scripts/publish_kaggle.py` cards now link the public GitHub repo and show
  `pip install "ednupscale @ git+..."` + `from ednupscale import build_model`.
- 2026-12-16 cards: method named **Reverse Degradation Training (RDT)** in the
  README, model card and dataset description. Dataset description rebuilt to
  **1901 chars** after finding that Kaggle truncates longer descriptions from the
  front (a 4170-char description was served as the last ~2085 chars, losing the
  title). GitHub link kept in the compact version.
- 2026-12-16 dataset **version 2** created: 407 files, compact 1901-char card
  intact end-to-end, 5 tags. Usability rating went **0.235 → 0.765** (13/17).
  Kaggle keeps at most **5 tags**, and version creation merges new keywords with
  the live ones (5 existing + 5 new = 10 > 5 → "max category limit"); the fix is
  to clear the live keywords first. Remaining gaps need the web UI (cover image,
  provenance, update frequency) or a public notebook.
- 2026-12-16 **public notebook** `ednupscale-benchmark-baselines-psnr-ssim`
  (CPU, public, no internet) measures the degraded-input baseline on the
  published files: PSNR **24.38 / 21.98 / 20.08**, SSIM **.744 / .615 / .589**.
  Version 1 errored on the mount path (Kaggle now mounts at
  `/kaggle/input/datasets/<owner>/<slug>`); version 2 discovers the folder by
  looking for `metadata.csv` + `clean/`. Notebook run took ~18 min on CPU.
- 2026-12-16 protocol correction: the model table (input 21.61 / 20.35 / 18.79)
  was measured on **256 px centre crops** with the chain re-generated, so it is
  **not** the full-resolution benchmark baseline. Dataset **version 3** publishes
  the corrected card + dataset README with the measured full-res numbers and the
  notebook link; the repo README and [[DATASET]] say which protocol each row is.
- Profile badges checked 2026-12-16: `Dataset Creator Badge` and
  `API Dataset Creator Badge` present; no separate "Model Creator" badge exists
  in the profile badge list — the public model is credited on the model page
  ("Created On 2026.12.16") and listed under the profile's Models (1) tab.
