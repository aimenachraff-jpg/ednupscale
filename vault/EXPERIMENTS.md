---
tags:
  - experiments
  - ednupscale
status: smoke-only
---

# Experiments

No real run yet. Everything below labelled **smoke** ran on generated shape images
(6 images, 96 px, 12 steps, CPU) purely to prove the loop works. Those numbers are
**not results** and must never be quoted as model quality.
Related: [[PHASES]] · [[HARDWARE]] · [[PROJECT]]

## Protocol (fixed before the first real run)

- Same split, same degradation config, same validation images and seeds.
- Same loss (L1), optimiser, schedule, AMP, EMA, gradient clipping.
- Same evaluation code and checkpoint criterion (val PSNR).
- Comparable budget; runtime capped by `train.max_hours_per_run`.
- Report mean ± std across seeds only if more than one seed is run.

## Results — pending

| Model | Params | VRAM peak | Train time | Inference | PSNR easy | PSNR med | PSNR hard | SSIM | LPIPS |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A — residual U-Net | 2.37 M | — | — | — | — | — | — | — | — |
| B — window-attention U-Net | 2.16 M | — | — | — | — | — | — | — | — |
| Baseline — degraded input | 0 | 0 | 0 | — | — | — | — | — | — |
| Baseline — NLM + unsharp | 0 | 0 | 0 | — | — | — | — | — | — |

## Smoke runs (not results)

| Run | Model | Params | Data | Steps | Device | Val PSNR start → end |
| --- | --- | --- | --- | --- | --- | --- |
| `--smoke` A | A_unet (width 16, depth 2) | 0.15 M | 6 synthetic 96 px | 12 | CPU | 11.54 → 12.21 dB |
| `--smoke` B | B_swinir (dims 16/32) | 0.02 M | 6 synthetic 96 px | 12 | CPU | 10.31 → 11.08 dB |

Evaluation smoke (4 images per tier, **undertrained model**):

| Tier | model | input | NLM + unsharp |
| --- | --- | --- | --- |
| easy | 14.07 dB | 30.26 dB | 32.59 dB |
| medium | 13.57 dB | 23.41 dB | 23.54 dB |
| hard | 12.49 dB | 20.01 dB | 20.20 dB |

Interpretation: the loss falls, PSNR rises, checkpoints and grids are written, and
the untrained model is worse than the input — exactly what a 12-step smoke run
should show. The pipeline is verified, not the model.

## Run log

| Date | Run id | Model | Config | Commit | Outcome |
| --- | --- | --- | --- | --- | --- |
| 2026-12-14 | smoke-A | A_unet | smoke overrides | — | loop ok |
| 2026-12-14 | smoke-B | B_swinir | smoke overrides | — | loop ok |

## Open questions

- Does B beat A at equal budget, or only at larger compute?
- Which tier dominates the loss: hard blur+noise or repeated JPEG?
- Is data loading the bottleneck at `num_workers: 4` on a 4-core Kaggle CPU?
