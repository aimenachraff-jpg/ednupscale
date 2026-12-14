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
| 0 | Repo, config, vault, Kaggle hardware cell | done | tests pass, sanity PASS, pushed |
| 1 | Corpus selection, provenance CSV | selector + attach mode built; kernel queued | `tests/test_select.py`, local mount simulation |
| 2 | 300-image val split, disjoint | done | split tests, deterministic + disjoint, local mount run |
| 3 | Second-order degradation + realism grid | done | op/pipeline tests, grid builder |
| 4 | Dataset/DataLoader | done | shape/range/alignment + val determinism tests |
| 5 | Experiments A and B | implemented; real run queued | 2-step local run off a fake mount, see [[EXPERIMENTS]] |
| 6 | Evaluation, baselines, real photos | implemented; local integration run | eval JSON/CSV/grids produced on the fake mount |
| 7 | Tiled CLI inference | implemented, smoke tested | `enhance.py` ran on a smoke checkpoint |
| 8 | Optional extras | not implemented | deliberately skipped |

## What actually ran (2026-12-14)

| Command | Result |
| --- | --- |
| `python -m pytest tests` | 76 passed |
| `python scripts/sanity_phase0.py` | PASS (config, layout, vault links, secrets, size) |
| mount integration: `split` + `select --attach` + 2-step train + eval + benchmark | ran end to end off a fake mount (24 photos), artefacts written |
| `python -m src.train.run --model A_unet --smoke` | loss 0.316 → 0.161, val PSNR 13.31 dB |
| `python -m src.metrics.evaluate --model A_unet --smoke --limit 4 --no-lpips` | JSON/CSV + grids written |
| `python enhance.py --input ... --ckpt outputs/smoke/.../best.pt` | image restored, saved |

Smoke and integration numbers are **not** results: tiny generated/mock images, CPU.

## Pending

- Kaggle GPU queue: train A kernel version 1 is queued; version 2 (memory +
  dataset fixes) waits for a free session slot (limit: 2 per account).
- Hardware report: kernel queued; the training kernel writes `hardware.json` too.
- Real metrics for A and B.
- Publish `ednupscale-benchmark` and the `ednupscale` model after the first real
  checkpoint → [[PUBLISHING]].

## Open risks

- Two T4s: DDP is not implemented; training is single-GPU.
- Reading 110k files over the Kaggle mount: prefetch may bottleneck the step
  time. Mitigated by 3 workers + reduced JPEG decode; measure with `run.log`.
- `B_swinir` attention at full resolution may be slower than A at equal params;
  measure inference time before claiming a winner.
