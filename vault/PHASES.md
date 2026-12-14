---
tags:
  - phases
  - ednupscale
---

# Phases

`done` = implemented **and** verified by a command that actually ran.
Related: [[PROJECT]] · [[DECISIONS]] · [[EXPERIMENTS]]

| Phase | Scope | Status | Evidence |
| --- | --- | --- | --- |
| 0 | Repo, config, vault, Kaggle hardware cell | done | 65 tests, sanity PASS, pushed |
| 1 | Clean dataset on Kaggle, provenance CSV | code written, not run | needs `PEXELS_API_KEY` + Kaggle disk |
| 2 | 90/10 split by image | done | split tests, deterministic + disjoint |
| 3 | Second-order degradation + realism grid | done | op/pipeline tests, grid builder |
| 4 | Dataset/DataLoader | done | shape/range/alignment + val determinism tests |
| 5 | Experiments A and B | implemented, smoke only | 12-step CPU runs, see [[EXPERIMENTS]] |
| 6 | Evaluation, baselines, real photos | implemented, smoke only | eval JSON/CSV/grids produced on smoke |
| 7 | Tiled CLI inference | implemented, smoke only | `enhance.py` ran on a smoke checkpoint |
| 8 | Optional extras | not implemented | deliberately skipped |

## What actually ran (2026-12-14)

| Command | Result |
| --- | --- |
| `python -m pytest tests` | `65 passed in 6.61s` |
| `python scripts/sanity_phase0.py` | PASS (config, layout, vault links, secrets, size) |
| `python -m src.train.run --model A_unet --smoke` | loss 0.257 → 0.167, val PSNR 11.54 → 12.21 dB |
| `python -m src.train.run --model B_swinir --smoke` | loss 0.303 → 0.211, val PSNR 10.31 → 11.08 dB |
| `python -m src.metrics.evaluate --model A_unet --smoke --limit 4 --no-lpips` | JSON/CSV + 3 grids written, 12 failure cases |
| `python enhance.py --input ... --ckpt outputs/smoke/.../best.pt` | 96x96 image restored, saved |

Smoke numbers are **not** results: 6 generated images, 96 px, 12 steps, CPU.

## Pending

- Kaggle hardware report: kernel pushed, waiting in the GPU queue → [[HARDWARE]].
- Dataset collection (Phase 1) — the only phase whose code has never executed.
- Real training A and B with the real split.
- Real evaluation per tier + 50–100 real degraded photos.
- LPIPS: code path exists, weights download only on Kaggle.

## Open risks

- Two T4s: DDP is not implemented; the training loop is single-GPU. Decide after the
  hardware report whether one GPU is enough for the budget.
- Phase 1 code is unverified until the Pexels key is available.
- `B_swinir` attention at full resolution may be slower than A at equal params;
  measure inference time before claiming a winner.
