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
| 0 | Repo, config, vault, Kaggle hardware cell | done | measured T4×2 report → [[HARDWARE]] |
| 1 | Corpus selection, provenance CSV | code done, run pending | mount listing 109,971 images; local ~12k pool |
| 2 | 300-image val split, disjoint | done on Kaggle | `train.txt` 109,671 / `val.txt` 300 written |
| 3 | Second-order degradation + realism grid | done | grid written on Kaggle (2048×512) |
| 4 | Dataset/DataLoader | done | shape/range/determinism tests; preflight on Kaggle |
| 5 | Experiments A and B | blocked on a data-path fix | v5 hung 11 h (see [[PROBLEMS]] P010), rerun queued |
| 6 | Evaluation, baselines, real photos | implemented, not yet run on real data | eval JSON/CSV/grids verified on mock data |
| 7 | Tiled CLI inference | implemented, smoke tested | `enhance.py` ran on a smoke checkpoint |
| 8 | Optional extras | not implemented | deliberately skipped |

## What actually ran (2026-12-14)

| Command | Result |
| --- | --- |
| `python -m pytest tests` | 78 passed |
| `python scripts/sanity_phase0.py` | PASS (config, layout, vault links, secrets, size) |
| Kaggle data stage (v5) | 109,971 images listed, train 109,671 / val 300, 300 metadata rows, grid 2048×512 |
| Kaggle training (v5) | **hung**, no output after `device: cuda`, killed at 12 h → [[PROBLEMS]] P010 |
| local pool + 3-step run (mock mount) | preflight + heartbeat + watchdog work, 0.3 s/step after warm-up |
| `python -m src.train.run --model A_unet --smoke` | loss 0.316 → 0.161, val PSNR 13.31 dB |
| `python -m src.metrics.evaluate --model A_unet --smoke --limit 4 --no-lpips` | JSON/CSV + grids written |

Smoke and mock numbers are **not** results.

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
