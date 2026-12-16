# ednupscale

![ednupscale — blind restoration, reverse degradation training](docs/assets/banner.png)

Blind image restoration in PyTorch, trained **only on synthetic degradations**,
with no paired dataset. A single model maps a degraded image to a plausible clean
image at the **same resolution**.

> **Status: trained and evaluated on Kaggle; code, benchmark dataset and models published.**
> - Public GitHub repo & Python package: https://github.com/aimenachraff-jpg/ednupscale
> - Benchmark dataset: https://www.kaggle.com/datasets/aymencharafedn/ednupscale-benchmark
> - Model (2 instances): https://www.kaggle.com/models/aymencharafedn/ednupscale
> - Full run log and failure list: [vault/EXPERIMENTS.md](vault/EXPERIMENTS.md).

## Method — Reverse Degradation Training (RDT)

We never collect a degraded/clean pair. Instead we take a clean photograph,
push it through a **second-order** synthetic degradation chain (two passes,
shuffled operators, random severity), and train one model to invert the whole
process:

- `x` clean → degrade pass 1 → degrade pass 2 → `y` → model `f` → `x̂ ≈ x`
- loss `L1(x̂, x)`, patch-wise, on synthetic pairs only
- operator pool: Gaussian blur, noise, down/up resize, JPEG (always the final
  pass, size preserved), colour jitter/desaturation, oversharpening, banding,
  vignette — each with its own probability and severity range
- tiers by draw probability: easy 40%, medium 40%, hard 20%
- deterministic: `seed = blake2b(filename) + val_seed`, so every input is
  reproducible byte-for-byte

![Reverse Degradation Training method](docs/assets/method.png)

Naming note: "Reverse Degradation Training" is our label for the setup, not a
new algorithm claim. The degradation chain follows the second-order approach
popularised by Real-ESRGAN; the benchmark, the two models and the measurements
are ours.

## Install & use the Python package

```bash
# install from GitHub (or: pip install . from a clone)
pip install "ednupscale @ git+https://github.com/aimenachraff-jpg/ednupscale.git"
# optional perceptual metric extra:
pip install "ednupscale[metrics] @ git+https://github.com/aimenachraff-jpg/ednupscale.git"
```

Restore an image (same output resolution, tiled CPU/GPU inference):

```bash
ednupscale enhance --input photo.jpg --output out/ --model A_unet --ckpt path/to/best.pt
# legacy wrapper still works:
python enhance.py --input photo.jpg --output out/ --model A_unet --ckpt path/to/best.pt
```

Use it from Python:

```python
from ednupscale import apply_profile, build_model, enhance_image, load_config, load_model, restore_images

cfg = apply_profile(load_config(), "cpu")
model = build_model("A_unet", cfg).eval()  # or load_model(cfg, "A_unet", "best.pt", device)
# restore_images("photo.jpg", "out/", model_name="A_unet", checkpoint="best.pt")
```

The default `configs/config.yaml` is bundled in the wheel (override with
`--config` or `EDN_CONFIG`). Checkpoints are not bundled: download them from the
[Kaggle model](https://www.kaggle.com/models/aymencharafedn/ednupscale) or train
your own. Python API requires `torch>=2.1`; the package also exposes the
`ednupscale` console script and `python -m ednupscale`.

## Results (measured, 100 validation images per tier)

Model evaluation protocol: 256 px centre crops, with the degradation chain
re-generated per crop. The published benchmark measures the **full-resolution**
files, so its degraded-input baseline is higher — see the
[public baseline notebook](https://www.kaggle.com/code/aymencharafedn/ednupscale-benchmark-baselines-psnr-ssim)
(24.38 / 21.98 / 20.08 dB, SSIM .744 / .615 / .589 on easy/medium/hard). The two
protocols are not directly comparable.

| Model | Params | Steps | Train time (1 T4) | PSNR easy / med / hard | SSIM easy / med / hard |
| --- | --- | --- | --- | --- | --- |
| A — residual U-Net | 2.37 M | 60,000 (full schedule) | 152 min | **23.13 / 21.56 / 20.43** | .7495 / .6649 / .6300 |
| B — window-attention U-Net | 2.16 M | 32,050 (6 h cap) | 360 min | 22.99 / 21.45 / 19.91 | .7570 / .6669 / .6297 |
| Degraded input (baseline) | 0 | — | — | 21.61 / 20.35 / 18.79 | .6993 / .5939 / .5557 |
| NLM + unsharp (baseline) | 0 | — | — | 20.95 / 20.10 / 18.65 | .6869 / .6049 / .5702 |

- A beats the degraded input by **+1.52 / +1.21 / +1.65 dB** and beats the classical
  baseline at every tier.
- B is 4.4× slower per step and was cut by the 6 h budget; at equal step count
  (32k) it was slightly ahead of A on val PSNR (21.46 vs 21.31 dB).
- **LPIPS was not measured**: the `lpips` package was absent on the Kaggle image,
  so every LPIPS field is `null`. No perceptual number is claimed.
- Both models regress against the input on a few flat/very dark images (20 listed
  per model in `eval_*.json`; worst case −14.8 dB).
- One seed only, so no confidence interval is reported.

## Honest limitations

- Lost detail is **not** recoverable. The model estimates; it does not reconstruct.
- It can **hallucinate plausible textures**, especially faces, text and fine
  repeated structures. Treat output as an aesthetic estimate, never as evidence.
- Synthetic degradation does not match every real camera/compression pipeline.
- Real photos have no ground truth: they are judged visually. PSNR/SSIM are only
  meaningful on synthetic validation. See [vault/DATASET.md](vault/DATASET.md).

## Layout

```
configs/config.yaml      every hyperparameter (single source of truth; shipped in the wheel)
ednupscale/              installable Python package
ednupscale/cli.py        `ednupscale enhance ...` CLI entry point
ednupscale/enhance.py    high-level restore_images() API
ednupscale/utils/        config + profile resolution, env path overrides, seeding
ednupscale/data/         selection, split, benchmark export, Dataset  (Phases 1,2,4)
ednupscale/degradations/ second-order degradation chain               (Phase 3)
ednupscale/models/       A: residual U-Net, B: window-attention net   (Phase 5)
ednupscale/train/        loop, resume, EMA, logging                   (Phase 5)
ednupscale/metrics/      PSNR/SSIM/LPIPS, baselines, evaluation       (Phase 6)
ednupscale/inference/    tiled inference with blending                (Phase 7)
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
python -m ednupscale.train.run --model A_unet --smoke
python -m ednupscale.metrics.evaluate --model A_unet --smoke --limit 4 --no-lpips
```

## Kaggle pipeline

```bash
# stage the repo as a Kaggle code dataset, then push a training kernel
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

By default (`data.pool: local`) the kernel copies a deterministic 12,000-image
subset (1,500 per category) from the mounted mirror into `/tmp` as original JPEG
bytes, then trains off local disk. Reading 110k random files off the read-only
mount stalled a whole GPU session (see `vault/PROBLEMS.md` P010–P011); the local
copy takes ~25 min and keeps the T4 fed. Validation is a fixed 300-image split,
excluded from training. DataLoader workers use `spawn` with an automatic
in-process fallback, plus a 20-min stall watchdog.

## Phase 0 — hardware report

1. Open `kaggle/run.ipynb` on Kaggle (Internet on, GPU T4 x2 or P100). The
   training kernels use the private Kaggle code dataset staged by
   `scripts/kaggle_push.py`; the GitHub repo is public for source/package users.
2. Run cells 1–3 and paste the full output back.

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

Current default: `hardware.profile: gpu_15gb_t4` (measured: 2 × Tesla T4
14.56 GiB; training uses one GPU — DDP is not implemented).

## Phases and commands

| Phase | Status | Command (on Kaggle) |
| --- | --- | --- |
| 0 | done | `python kaggle/phase0_hardware.py` |
| 1 | done on Kaggle (12,000 images) | `python -m ednupscale.data.select --source <mount> --attach <dir>` |
| 2 | done on Kaggle (11,700 / 300) | `python -m ednupscale.data.split --val-count 300` |
| 3 | done | `python -m ednupscale.degradations.preview --n 8` |
| 4 | done | `python -m pytest tests -q` |
| 5 | done: A 60k steps, B 32k (6 h cap) | `python -m ednupscale.train.run --model A_unet --hours 6` |
| 6 | done: PSNR/SSIM + baselines; LPIPS missing | `python -m ednupscale.metrics.evaluate --model A_unet --real` |
| 7 | implemented, smoke tested | `ednupscale enhance --input in/ --output out/` |
| 8 | not implemented (optional) | GAN fine-tune, curriculum, ONNX, Gradio |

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
collector (`ednupscale/data/collect.py`) stays as a fallback and needs `PEXELS_API_KEY`.
Selection is deterministic (`ednupscale/data/select.py`); every validation image is
recorded in `data/metadata.csv` (URL, author, licence, category, dimensions).
The CSV is committed; images never are.

Default `data.pool: local` copies 1,500 per category (12,000 originals) to `/tmp`
with a header-only dimension check. The measured selection: portrait 1500,
landscape 1500, urban 1500, food 1500, texture 1500, night 1417, indoor 711,
text_signs 147, plus 2,225 unmatched fill. `pool: all` (no copy) and
`pool: per_category` (full quality + duplicate filters) remain available.

Real degraded test photos come from a private Kaggle dataset under
`/kaggle/input` and are never trained on. They are not redistributed in this repo.

## Secrecy and repo hygiene

- `gh` creates the repo; the token lives in `gh`'s keyring, not in the repo.
- The repo is public; secrets and tokens are never committed.
- `.gitignore` blocks `data/`, `checkpoints/`, `outputs/`, weights and logs.
- `scripts/sanity_phase0.py` scans for secret patterns and files over 2 MB.

## Memory

`vault/` is an Obsidian vault committed with the repo: [PROJECT](vault/PROJECT.md),
[DECISIONS](vault/DECISIONS.md), [HARDWARE](vault/HARDWARE.md),
[PHASES](vault/PHASES.md), [EXPERIMENTS](vault/EXPERIMENTS.md),
[PROBLEMS](vault/PROBLEMS.md), [DATASET](vault/DATASET.md).
Graphify status and usage: [vault/PROJECT.md](vault/PROJECT.md).
