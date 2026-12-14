---
tags:
  - publishing
  - ednupscale
status: pipeline built, nothing published yet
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
| `ednupscale-code` | Dataset | **private** | the repo source, attached to kernels because the GitHub repo is private |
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
| `ednupscale-code` (private) | created, version 1 |
| `ednupscale-train-a-unet` kernel | version 1 queued; version 2 (fixes) waiting for a free GPU session |
| `ednupscale-benchmark` | not built yet (needs a real run) |
| `ednupscale` model | not created yet (needs a real checkpoint) |
