---
tags:
  - hardware
  - ednupscale
status: pending-report
---

# Hardware

Kaggle GPU is not known yet. The table below is the **starting assumption only**
(from the brief), not a measurement. Measured values replace it after the Phase 0
report. Related: [[PROJECT]] · [[PHASES]] · [[EXPERIMENTS]]

## Starting assumptions (not measured)

| Hardware | Model | Batch | Patch | Notes |
| --- | --- | --- | --- | --- |
| CPU only | small residual U-Net | 1 | 128 | fallback, very slow |
| GPU 4–6 GB | lightweight | 2–4 | 128–192 | no SwinIR |
| GPU 8–12 GB | lightweight | 4–8 | 256 | SwinIR unlikely |
| GPU 16–24 GB | A and B likely feasible with AMP | 8 | 256 | current default |
| GPU 24 GB+ | room for SwinIR, bigger batches | 8 | 320 | — |

`configs/config.yaml` currently selects `hardware.profile: gpu_16_24gb`.

## Measured report — PENDING

Kernel `aymencharafedn/ednupscale-phase0-hw` was pushed through the Kaggle API on
2026-12-14 and was still `QUEUED` in the GPU queue at the last check. Nothing is
filled below until the JSON output is downloaded.

- [ ] GPU model(s), count, VRAM per GPU, compute capability
- [ ] total VRAM across GPUs
- [ ] driver / CUDA / cuDNN / torch versions
- [ ] CPU physical and logical cores, CPU model
- [ ] RAM total and free
- [ ] disk: `/kaggle/working` total and free, `/kaggle/temp`, `/kaggle/input`
- [ ] internet reachable from the notebook

## Chosen config — PENDING

| Item | Value | Why |
| --- | --- | --- |
| profile | TBD | suggested by the script, confirmed manually |
| GPUs used | TBD | DataParallel/DDP only if it gives a clear speedup |
| AMP | TBD | fp16 expected on T4 |
| effective batch | TBD | batch × grad accumulation |
| expected VRAM per run | TBD | measured in Phase 5, not guessed |

## Operational notes

- `/kaggle/working` is capped at 20 GB and is the only persisted output.
- `/kaggle/temp` is scratch and is lost when the session ends.
- Sessions die without warning: checkpoints every `train.ckpt_every_steps`
  (500) steps, resume enabled, `max_hours_per_run: 8` < 12 h limit.
- Two T4s do not scale linearly; measure before enabling DDP.
