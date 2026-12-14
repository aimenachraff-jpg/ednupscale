# ednupscale

Blind image restoration in PyTorch, trained **only on synthetic degradations**,
with no paired dataset. A single model maps a degraded image to a plausible clean
image at the **same resolution**.

> **Status: phases 1–7 implemented and smoke-tested locally on synthetic images.**
> The real dataset, the real training runs and the real metrics still happen on
> Kaggle. No number in this repo comes from the real dataset yet.

## Honest limitations

- Lost detail is **not** recoverable. The model estimates; it does not reconstruct.
- It can **hallucinate plausible textures**, especially faces, text and fine
  repeated structures. Treat output as an aesthetic estimate, never as evidence.
- Synthetic degradation does not match every real camera/compression pipeline.
- Real photos have no ground truth: they are judged visually. PSNR/SSIM are only
  meaningful on synthetic validation. See [vault/DATASET.md](vault/DATASET.md).

## Layout

```
configs/config.yaml      every hyperparameter (single source of truth)
src/utils/               config + profile resolution, seeding
src/data/                collection, split, Dataset/DataLoader   (Phases 1,2,4)
src/degradations/        second-order degradation chain          (Phase 3)
src/models/              A: residual U-Net/NAFNet, B: SwinIR     (Phase 5)
src/train/               loop, resume, EMA, logging              (Phase 5)
src/metrics/             PSNR/SSIM/LPIPS, baselines              (Phase 6)
src/inference/           tiled inference with blending           (Phase 7)
kaggle/                  thin notebook + copy-paste cells + hw report
tests/                   local unit tests (no GPU, no dataset)
vault/                   Obsidian memory, committed with the code
scripts/                 local sanity checks
```

`data/`, `checkpoints/`, `outputs/` are gitignored. Only code, configs, docs,
metadata and small result images are committed.

## Local vs Kaggle

| | Local (this machine) | Kaggle |
| --- | --- | --- |
| Purpose | edit code, unit tests, docs | data, training, evaluation |
| Installs | light CPU packages only, never data | preinstalled stack + optional extras |
| Data | none | downloaded here only |

Local checks (no dataset, no weights):

```bash
python -m pytest tests -q
python scripts/sanity_phase0.py
python -m src.train.run --model A_unet --smoke
python -m src.metrics.evaluate --model A_unet --smoke --limit 4 --no-lpips
```

## Phase 0 — hardware report

1. Add a fine-grained GitHub token (read-only *Contents*) as the Kaggle secret
   `GITHUB_TOKEN`. Never paste it into a cell, never commit it.
2. Open `kaggle/run.ipynb` on Kaggle (Internet on, GPU T4 x2 or P100).
3. Run cells 1–3 and paste the full output back.

The cell prints GPU model, VRAM per GPU, count, compute capability, CPU cores,
RAM, disk for `/kaggle/working` `/kaggle/temp` `/kaggle/input`, torch/CUDA/cuDNN
versions, and a suggested `hardware.profile`. It writes nothing.

Copy-paste cells: [kaggle/CELLS.md](kaggle/CELLS.md).

## Config

`configs/config.yaml` holds everything: paths, hardware profiles, data filters,
degradation ranges and per-op probabilities, model sizes, optimisation,
evaluation and inference.

A hardware profile overrides **only** `data.patch_size`, `train.batch_size`,
`train.amp`, `train.num_workers`. Model, loss and eval settings stay identical,
which is what makes experiments A and B comparable.

Current default: `hardware.profile: gpu_16_24gb` (assumption, confirmed after the
real report).

## Planned phases and commands

| Phase | Status | Command (on Kaggle) |
| --- | --- | --- |
| 0 | done | `python kaggle/phase0_hardware.py` |
| 1 | code written, not run (needs API key) | `python -m src.data.collect --per-category 375` |
| 2 | implemented, unit-tested | `python -m src.data.split` |
| 3 | implemented, unit-tested | `python -m src.degradations.preview --n 20` |
| 4 | implemented, unit-tested | `python -m pytest tests -q` |
| 5 | implemented, smoke-tested on CPU | `python -m src.train.run --model A_unet` |
| 6 | implemented, smoke-tested on CPU | `python -m src.metrics.evaluate --model A_unet --real` |
| 7 | implemented, smoke-tested on CPU | `python enhance.py --input in/ --output out/` |
| 8 | not implemented (optional) | GAN fine-tune, curriculum, ONNX, Gradio |

Nothing has been trained on the real dataset yet: the collector needs
`PEXELS_API_KEY` and the GPU jobs need the Kaggle queue.

## Models

| Key | Architecture | Params | Weights |
| --- | --- | --- | --- |
| `A_unet` | residual U-Net, width 32, depth 3 | 2.37 M | from scratch |
| `B_swinir` | window-attention U-Net (SwinIR-inspired) | 2.16 M | from scratch |

Official pretrained SwinIR is **not** used: the weights are heavy and were not
approved. B keeps the useful part (window self-attention at three scales) and is
trained under the same budget, loss and evaluation as A.

## Evaluation protocol

- **Synthetic validation** (primary quantitative): PSNR, SSIM, LPIPS, reported
  per severity tier (`easy`/`medium`/`hard`), fixed crops and fixed seed per
  validation image so numbers are comparable across epochs and models.
- **Baselines**: degraded input, classical NLM denoise + unsharp, bicubic only
  when the degradation downscaled.
- **Real photos** (primary qualitative): side-by-side input/output only, no
  full-reference metrics. NIQE/BRISQUE/MUSIQ at most supplementary.
- Failure cases (output worse than input) must be listed, not hidden.
- Checkpoints chosen by validation PSNR; identical budget and eval code for A/B.

Model comparison table lives in [vault/EXPERIMENTS.md](vault/EXPERIMENTS.md) and
will be filled with measured numbers only.

## Dataset provenance

Planned: Pexels API first (licence permits free use and modification), DIV2K /
Flickr2K as fallback or extension (academic research use). Unsplash only if its
API terms are confirmed for this use. Every kept image is recorded in
`data/metadata.csv`: URL, source, licence, category, original and final
dimensions, processing status. The CSV is committed; images never are.

Real degraded test photos come from a private Kaggle dataset under
`/kaggle/input` and are never trained on. They are not redistributed in this repo.

## Secrecy and repo hygiene

- `gh` creates the repo; the token lives in `gh`'s keyring, not in the repo.
- On Kaggle, `GITHUB_TOKEN` comes from Kaggle Secrets; error messages are
  sanitised before printing.
- `.gitignore` blocks `data/`, `checkpoints/`, `outputs/`, weights and logs.
- `scripts/sanity_phase0.py` scans for secret patterns and files over 2 MB.

## Memory

`vault/` is an Obsidian vault committed with the repo: [PROJECT](vault/PROJECT.md),
[DECISIONS](vault/DECISIONS.md), [HARDWARE](vault/HARDWARE.md),
[PHASES](vault/PHASES.md), [EXPERIMENTS](vault/EXPERIMENTS.md),
[PROBLEMS](vault/PROBLEMS.md), [DATASET](vault/DATASET.md).
Graphify status and usage: [vault/PROJECT.md](vault/PROJECT.md).
