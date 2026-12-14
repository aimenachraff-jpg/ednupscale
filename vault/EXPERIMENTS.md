---
tags:
  - experiments
  - ednupscale
status: empty
---

# Experiments

No run yet. Nothing in this file may contain guessed numbers.
Related: [[PHASES]] · [[HARDWARE]] · [[PROJECT]]

## Protocol (fixed before the first run)

- Same split, same degradation config, same validation images and seeds.
- Same loss (L1), optimiser, schedule, AMP, EMA, gradient clipping.
- Same evaluation code and checkpoint criterion (val PSNR).
- Comparable budget; runtime capped by `train.max_hours_per_run`.
- Report mean ± std across seeds only if more than one seed is run.

## Results — pending

| Model | Params | VRAM peak | Train time | Inference | PSNR easy | PSNR med | PSNR hard | SSIM | LPIPS |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A — residual U-Net | — | — | — | — | — | — | — | — | — |
| B — SwinIR (fine-tuned) | — | — | — | — | — | — | — | — | — |
| Baseline — degraded input | 0 | 0 | 0 | — | — | — | — | — | — |
| Baseline — NLM + unsharp | 0 | 0 | 0 | — | — | — | — | — | — |

## Run log

| Date | Run id | Model | Config | Commit | Outcome |
| --- | --- | --- | --- | --- | --- |
| — | — | — | — | — | — |

## Open questions

- Does B beat A at equal budget, or only at larger compute?
- Which tier dominates the loss: hard blur+noise or repeated JPEG?
- Is data loading the bottleneck at `num_workers: 4`?
