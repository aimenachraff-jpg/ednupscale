---
tags:
  - experiments
  - ednupscale
status: measured
---

# Experiments

Real runs on Kaggle (one Tesla T4 14.56 GiB, `gpu_15gb_t4` profile, 12,000-image
local Pexels pool, 11,700 train / 300 val). Numbers below are measured, copied
from `eval_*.json` / `*_val.csv` of runs A v7 and B v5.
Related: [[PHASES]] · [[HARDWARE]] · [[DATASET]] · [[PROBLEMS]]

## Protocol (fixed before the first real run)

- Same split, same degradation config, same validation images and seeds.
- Same loss (L1), optimiser, schedule, AMP, EMA, gradient clipping.
- Same evaluation code and checkpoint criterion (val PSNR).
- 60 epochs × 1,000 iters = 60,000 steps scheduled; runtime capped by
  `train.max_hours_per_run` (6 h used for both runs).
- Single seed (1337). No mean ± std is reported because only one run per model exists.

## Results — measured

| Model | Params | Steps reached | Train time | PSNR easy | PSNR med | PSNR hard | SSIM easy / med / hard | LPIPS |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A — residual U-Net | 2.37 M | 60,000 (complete) | 152 min (0.152 s/step) | **23.13** | **21.56** | **20.43** | .7495 / .6649 / .6300 | not measured |
| B — window-attention U-Net | 2.16 M | 32,050 (6 h cap) | 360 min (0.674 s/step) | 22.99 | 21.45 | 19.91 | .7570 / .6669 / .6297 | not measured |
| Baseline — degraded input | 0 | — | — | 21.61 | 20.35 | 18.79 | .6993 / .5939 / .5557 | not measured |
| Baseline — NLM + unsharp | 0 | — | — | 20.95 | 20.10 | 18.65 | .6869 / .6049 / .5702 | not measured |

100 validation images per tier, same synthetic degradation seeds for every row.

- **LPIPS is missing** (`lpips` is not installed on the Kaggle image; the eval log
  says `LPIPS unavailable, skipping (No module named 'lpips')`). Every LPIPS field
  in `eval_*.json` is `null`. Do not quote a perceptual number until it is run.
- **A beats the degraded input by +1.52 / +1.21 / +1.65 dB** (easy / medium / hard)
  and beats NLM + unsharp at every tier.
- **B beats A on SSIM at easy/medium** (.7570 vs .7495; .6669 vs .6649) with fewer
  steps, but is **4.4× slower per step** (attention at 256 px) and was cut by the
  6 h budget at 32,050 of 60,000 steps.
- At equal step count (32,000) B was ahead on val PSNR: **21.4558** vs A's
  21.3063 at step 32,000. A's schedule simply ran 2× longer.
- Checkpoints selected by val PSNR: A best **21.565 dB** at step 58,000; B best
  **21.456 dB** at step 32,000.
- Worst per-image failures (20 listed per model, `failures` in `eval_*.json`):
  both models regress vs the input on flat/synthetic art and very dark scenes;
  worst A case `abstract-art-artistic-2158428.jpg` at easy, **−14.83 dB**.
- Prep cost on Kaggle (not training): local pool copy **1,523 s**, training
  **9,126 s** (A), eval 100 images **105 s**, benchmark export **70 s**.

## Smoke runs (not results)

Generated shape images, 96 px, CPU. Kept only as pipeline proof.

| Run | Model | Params | Data | Steps | Val PSNR start → end |
| --- | --- | --- | --- | --- | --- |
| `--smoke` A | A_unet (width 16, depth 2) | 0.15 M | 6 synthetic 96 px | 12 | 11.54 → 12.21 dB |
| `--smoke` B | B_swinir (dims 16/32) | 0.02 M | 6 synthetic 96 px | 12 | 10.31 → 11.08 dB |

## Run log

| Date | Run id | Model | Kernel | Config | Outcome |
| --- | --- | --- | --- | --- | --- |
| 2026-12-14 | smoke-A/B | both | local CPU | smoke overrides | loop verified |
| 2026-12-15 | v5 | A, B | kaggle | 110k on mount, no watchdog | hung 11 h → [[PROBLEMS]] P010 |
| 2026-12-15/16 | v6 | A, B | kaggle | local pool + watchdog | aborted at 20.5 min, fork deadlock → P011 |
| 2026-12-16 | **A v7** | A_unet | `ednupscale-train-a-unet` | local pool, spawn, 6 h cap | **COMPLETE**: 60,000 steps, 152 min, best val 21.565 |
| 2026-12-16 | **B v5** | B_swinir | `ednupscale-train-b-swinir` | same | **COMPLETE** at 6 h cap: 32,050 steps, best val 21.456 |

Outputs downloaded to `outputs/kaggle_a5/` and `outputs/kaggle_b5/`
(checkpoints, eval JSON/CSV, grids, benchmark 400 JPEGs, metadata).

## Open questions

- LPIPS on both models (needs `pip install lpips` in the runner).
- B at full 60k steps: needs ~11 h (under the 12 h Kaggle cap, over the 6 h budget).
- Does B beat A with the same number of steps? Partly answered: ahead at 32k.
- Real-photo qualitative check (no paired reference; inference only).
