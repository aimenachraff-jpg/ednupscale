---
tags:
  - phases
  - ednupscale
---

# Phases

`done` = implemented **and** verified by a command that actually ran.
Related: [[PROJECT]] · [[DECISIONS]] · [[EXPERIMENTS]] · [[PROBLEMS]]

| Phase | Scope | Status | Evidence |
| --- | --- | --- | --- |
| 0 | Repo, config, vault, Kaggle hardware cell | done | measured T4×2 report → [[HARDWARE]] |
| 1 | Corpus selection, provenance CSV | done on Kaggle | 12,000 images copied in ~1,523 s, per-category counts in [[DATASET]] |
| 2 | 300-image val split, disjoint | done on Kaggle | `train.txt` 11,700 / `val.txt` 300 |
| 3 | Second-order degradation + realism grid | done | grid written on Kaggle (2048×512) |
| 4 | Dataset/DataLoader | done | spawn workers + in-process fallback, preflight 0.2 s ([[PROBLEMS]] P011) |
| 5 | Experiments A and B | **done** | A: 60,000 steps / 152 min; B: 32,050 steps hit the 6 h cap → [[EXPERIMENTS]] |
| 6 | Evaluation, baselines | **done** (LPIPS missing) | eval JSON/CSV + grids on 100 val images × 3 tiers; `lpips` absent on the image |
| 7 | Tiled CLI inference | done | `ednupscale enhance` / `enhance.py` verified on smoke + A checkpoint (CPU) |
| 8 | Optional extras | not implemented | deliberately skipped |
| 9 | Publishing | **done** | benchmark dataset `ready`, model with 2 instances → [[PUBLISHING]] |
| 10 | Public GitHub + Python package | **done** | public repo, `ednupscale` wheel/sdist built, wheel installed out-of-repo and CLI run (D034) |

## What actually ran

| Command / run | Result |
| --- | --- |
| `python -m pytest tests` | 83 passed |
| `python -m build` + wheel install in a temp venv | sdist + wheel built, twine check PASSED, config resolved from `share/ednupscale/config.yaml`, `ednupscale --version` and CPU enhance run OK |
| `python scripts/sanity_phase0.py` | PASS (config, layout, vault links, secrets, size) |
| Kaggle A v7 (`ednupscale-train-a-unet`) | **COMPLETE**: 12,000 pool, 11,700/300, 60,000 steps, val PSNR 21.565 dB, eval 100 imgs |
| Kaggle B v5 (`ednupscale-train-b-swinir`) | **COMPLETE** at the 6 h budget: 32,050 steps, val PSNR 21.456 dB |
| `publish_kaggle.py dataset` | `aymencharafedn/ednupscale-benchmark` — status `ready` |
| `publish_kaggle.py model` (A, B) | `aymencharafedn/ednupscale` PyTorch: `a-residual-unet`, `b-window-attention-unet` |

Smoke and mock numbers are **not** results.

## Pending / next

- LPIPS on both models (`pip install lpips` in the runner, then re-evaluate).
- B at the full 60k schedule (~11 h; over the 6 h budget, under the 12 h cap).
- Real-photo qualitative grid (no paired reference).

## Open risks

- Two T4s: DDP is not implemented; training is single-GPU.
- `B_swinir` is 4.4× slower per step than A (0.674 vs 0.152 s/step); full
  schedule does not fit a 6 h budget.
- Single seed per model: no error bars.
