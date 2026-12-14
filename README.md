# ednupscale

Blind image restoration in PyTorch, trained **only on synthetic degradations**,
with no paired dataset. A single model maps a degraded image to a plausible clean
image at the **same resolution**.

> **Status: phases 1–7 implemented; local tests and CPU smoke runs pass.**
> The real corpus (110k Pexels images on Kaggle) is selected, trained and
> evaluated by Kaggle kernels pushed through the API. No number below comes from
> the real run yet — measured results go to [vault/EXPERIMENTS.md](vault/EXPERIMENTS.md).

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
src/utils/               config + profile resolution, env path overrides, seeding
src/data/                selection, split, benchmark export, Dataset  (Phases 1,2,4)
src/degradations/        second-order degradation chain               (Phase 3)
src/models/              A: residual U-Net, B: window-attention net   (Phase 5)
src/train/               loop, resume, EMA, logging                   (Phase 5)
src/metrics/             PSNR/SSIM/LPIPS, baselines, evaluation       (Phase 6)
src/inference/           tiled inference with blending                (Phase 7)
kaggle/                  batch kernel runner + hardware report
scripts/                 sanity checks, Kaggle push and publish
tests/                   local unit tests (no GPU, no dataset)
vault/                   Obsidian memory, committed with the code
```

`data/`, `checkpoints/`, `outputs/` are gitignored. Only code, configs, docs,
metadata and small result images are committed.

## Local vs Kaggle

| | Local (this machine) | Kaggle |
| --- | --- | --- |
| Purpose | edit code, unit tests, docs | data, training, evaluation, publishing |
| Installs | light CPU packages only, never data | preinstalled stack + optional extras |
| Data | none | mounted Pexels mirror, never copied locally |

Local checks (no dataset, no weights):

```bash
python -m pytest tests -q
python scripts/sanity_phase0.py
python -m src.train.run --model A_unet --smoke
python -m src.metrics.evaluate --model A_unet --smoke --limit 4 --no-lpips
```

## Kaggle pipeline

```bash
# stage the repo as a private code dataset, then push a training kernel
python scripts/kaggle_push.py --model A_unet --hours 6
python scripts/kaggle_push.py --model B_swinir --hours 6

# fetch outputs (results, checkpoints, benchmark.zip)
kaggle kernels output aymencharafedn/ednupscale-train-a-unet -p outputs/kaggle_a

# publish public artifacts (guards refuse smoke runs)
python scripts/publish_kaggle.py dataset --zip outputs/kaggle_a/benchmark.zip
python scripts/publish_kaggle.py model --model A_unet \
    --checkpoint outputs/kaggle_a/ednupscale/checkpoints/A_unet/best.pt \
    --eval outputs/kaggle_a/results/eval_A_unet.json
```

The kernel trains **directly off the mounted 110k-image mirror** (`pool: all`,
no copy, no disk cost) with reduced-resolution JPEG decode so a 256 px crop does
not pay for a 20 MP decode. Validation is a fixed 300-image split, excluded from
training.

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

## Phases and commands

| Phase | Status | Command (on Kaggle) |
| --- | --- | --- |
| 0 | done | `python kaggle/phase0_hardware.py` |
| 1 | selector written, not yet executed on Kaggle | `python -m src.data.split` + `python -m src.data.select --attach <mount>` |
| 2 | implemented, unit-tested | `python -m src.data.split --clean-dir <mount>` |
| 3 | implemented, unit-tested | `python -m src.degradations.preview --n 8` |
| 4 | implemented, unit-tested | `python -m pytest tests -q` |
| 5 | implemented, local integration tested | `python -m src.train.run --model A_unet --hours 6` |
| 6 | implemented, local integration tested | `python -m src.metrics.evaluate --model A_unet --real` |
| 7 | implemented, local integration tested | `python enhance.py --input in/ --output out/` |
| 8 | not implemented (optional) | GAN fine-tune, curriculum, ONNX, Gradio |

The GPU runs are queued on Kaggle; nothing in this repo claims a real result
before the kernel output is downloaded.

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

Source: the public Kaggle mirror `innominate817/pexels-110k-768p-min-jpg`
(110k Pexels photos, short side ≥ 768 px), mounted read-only. The Pexels API
collector (`src/data/collect.py`) stays as a fallback and needs `PEXELS_API_KEY`.
Selection is deterministic (`src/data/select.py`); every validation image is
recorded in `data/metadata.csv` (URL, author, licence, category, dimensions).
The CSV is committed; images never are.

With `data.pool: all`, training reads the whole mirrored corpus directly from the
mount: no copy, no disk cost. `data.pool: per_category` instead copies a filtered
375-per-category subset (quality + duplicate filters) into the writable data dir.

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
