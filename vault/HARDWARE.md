---
tags:
  - hardware
  - ednupscale
status: measured
---

# Hardware

Measured on Kaggle on 2026-12-15 by kernel `aymencharafedn/ednupscale-phase0-hw`
(raw JSON: `outputs/kaggle_hw/hardware.json`, kept out of git). Nothing below is
an assumption. Related: [[PROJECT]] · [[PHASES]] · [[EXPERIMENTS]] · [[DECISIONS]]

## Measured report

| Item | Value |
| --- | --- |
| GPU | 2 × Tesla T4, 14.56 GiB each, 29.12 GiB total, compute 7.5 (sm_75), 40 SMs each |
| Driver / CUDA | 580.178.04 / CUDA 13.0 |
| torch | 2.11.0+cu130, Python 3.13.16 |
| CPU | Intel Xeon @ 2.00 GHz, **2 physical / 4 logical** |
| RAM | 31.35 GiB total, 29.64 GiB free at report time |
| Disk | `/kaggle/working` 19.52 GiB total, 19.5 free; `/kaggle/input` 19.52; `/` 8.16 TB, 2.51 TB free |
| `/kaggle/temp` | **not usable: reports 0.0 GiB** |
| Internet | reachable from the notebook |
| Script's suggestion | `gpu_8_12gb` (it judges per-GPU VRAM) |

## Consequences

- **One T4 is used.** The training loop is single-GPU; DDP is not implemented, so
  the second T4 idles. Recorded as an open risk, not a surprise.
- **No `/kaggle/temp`.** The data root is `/tmp/ednupscale/data` (root
  filesystem, not collected); checkpoints/reports stay in `/kaggle/working`.
- **Dataset mount random reads stalled a 12 h run** (v5 printed nothing after
  `device: cuda`). Training now reads a local copy, with a preflight and a stall
  watchdog → [[PROBLEMS]] P010.
- **4 logical CPUs** → `num_workers: 3` (one core left for the main process) and
  one OpenCV thread per worker.
- **AMP on**: T4 is fp16-strong; `torch.amp.GradScaler` used (torch 2.11
  deprecates `torch.cuda.amp`).
- **Batch 8 at 256 px** fits comfortably for a ~2.4 M-parameter model; if B OOMs,
  drop to profile `gpu_8_12gb` (batch 6) — the only thing that changes.

## Chosen config

| Item | Value | Why |
| --- | --- | --- |
| profile | `gpu_15gb_t4` | measured 14.56 GiB per GPU, patch 256, batch 8, AMP, 3 workers |
| GPUs used | 1 of 2 | loop is single-GPU; DDP deferred |
| AMP | yes | T4 fp16 throughput, half the activation memory |
| effective batch | 8 | patch 256, no accumulation |
| checkpoints | every 500 steps | sessions can be pre-empted at any time |

## Operational notes

- `/kaggle/working` is capped at ~19.5 GiB and is the only collected output; the
  image corpus is never written there.
- Kernel ids must match their title slug, or Kaggle silently creates a different
  slug.
- The account allows 2 concurrent batch GPU sessions and the CLI has no cancel
  command, so a stale queued kernel can block a fix for hours.
- Sessions die without warning: `train.ckpt_every_steps: 500`, resume enabled,
  `train.max_hours_per_run: 6` (pushed with `-t 25200`).
- Two T4s do not scale linearly; measure before enabling DDP.
