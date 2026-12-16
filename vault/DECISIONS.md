---
tags:
  - decisions
  - ednupscale
---

# Decisions

One line per decision, with the reason. Supersede instead of deleting.
Related: [[PROJECT]] · [[PHASES]] · [[HARDWARE]]

| ID | Date | Decision | Reason |
| --- | --- | --- | --- |
| D001 | 2026-12-14 | All training and data work runs on Kaggle only. | No local GPU; 12 h sessions and weekly quota are the real constraint. |
| D002 | 2026-12-14 | Nothing heavy is installed or downloaded locally *(amended by D016)*. | User requirement; local Python only parses files and runs unit tests. |
| D003 | 2026-12-14 | Repo is **private** on GitHub. | Unpublished work, dataset metadata and result images. |
| D004 | 2026-12-14 | Vault lives **inside** the repo, mirrored into the brain. | Notes travel with the code and are versioned with each phase. |
| D005 | 2026-12-14 | Degradation is second-order (chain applied twice, different parameters). | Closer to real multi-stage pipelines (capture → edit → messaging app). |
| D006 | 2026-12-14 | Severity tiers easy 40 % / medium 40 % / hard 20 %, with per-tier op counts. | Keeps training mostly learnable while covering hard cases. |
| D007 | 2026-12-14 | Per-op probabilities, shuffled order, no uniform sampling. | Uniform sampling over-represents rare combinations. |
| D008 | 2026-12-14 | Nearest-neighbour resize is excluded. | Unrealistic and it creates an unfair pixel-grid artefact. |
| D009 | 2026-12-14 | Final JPEG pass with probability 0.8, size never changes. | Matches how degraded images are actually distributed. |
| D010 | 2026-12-14 | L1 is the mandatory loss; VGG perceptual loss optional and small-weight. | Fair comparison between A and B; no hidden perceptual advantage. |
| D011 | 2026-12-14 | Checkpoint selection by validation PSNR. | Single, comparable criterion across both models. |
| D012 | 2026-12-14 | Real degraded photos are never used for training or validation. | They have no ground truth; using them would leak the test set. |
| D013 | 2026-12-14 | `configs/config.yaml` is the single source of truth; hardware profiles override only 4 runtime keys. | Fair comparison: only patch/batch/AMP/workers change with the GPU. |
| D014 | 2026-12-14 | No dataset images or checkpoints are committed; `metadata.csv` and splits are. | Small files come back to the local repo, heavy files stay on Kaggle. |
| D015 | 2026-12-14 | Image count target ~3000 (375 per category × 8 categories). | Enough diversity for from-scratch training without blowing the 20 GB cap. |
| D016 | 2026-12-14 | Amend D002: light CPU-only code packages may be installed locally; datasets, image corpora, pretrained weights and CUDA builds stay Kaggle-only. | The network quota is the real limit — images and weights are heavy, a small CPU wheel is not. |
| D017 | 2026-12-14 | Experiment B is a from-scratch window-attention U-Net (SwinIR-inspired), not pretrained SwinIR. | Pretrained weights need approval and a heavy download; from scratch keeps A/B fair at ~2.2 M params each. |
| D018 | 2026-12-14 | Kaggle kernels are pushed and fetched through the Kaggle API (`kaggle kernels push/output`), not manually. | Removes copy-paste from the loop; only small JSON/PNG outputs come back locally. |
| D019 | 2026-12-14 | Smoke tests use generated shape images and their metrics are labelled "not results". | Proves the code runs without pretending to measure quality. |
| D020 | 2026-12-14 | The corpus is the public Kaggle mirror `innominate817/pexels-110k-768p-min-jpg`, not the Pexels API. `data.pool: all` trains off the mount (110k images, no copy); `per_category` keeps the filtered 3k path as a fallback. | No API key needed, no 61 GB download, no 1.5–4 GB temp copy. Validation is a fixed 300-image split, excluded from training. |
| D021 | 2026-12-14 | Publish a public benchmark dataset (100 val images x clean/easy/medium/hard) and a public Kaggle model per experiment. | User wants a public dataset/model presence; validation-only pairs cannot leak into training. |
| D022 | 2026-12-14 | The repo is delivered to kernels as a private Kaggle code dataset, with folder trees uploaded via `-r zip`. | The GitHub repo is private, so an anonymous clone on Kaggle is impossible. |
| D023 | 2026-12-14 | Paths can be overridden by `EDN_*` env vars; JPEGs are decoded at 1/2–1/4 resolution when the source is much larger than the crop. | The runner discovers the mount at runtime; decoding a 20 MP photo for a 256 px crop wasted most of the step time. |
| D024 | 2026-12-15 | Hardware profile is `gpu_15gb_t4` (2 × Tesla T4, 14.56 GiB each), training on **one** GPU. | Measured by the Phase 0 kernel. DDP is not implemented, so the second T4 idles; recorded as a known cost, not hidden. |
| D025 | 2026-12-15 | `/kaggle/temp` is not used. The writable data root is `/tmp/ednupscale`; checkpoints, logs and reports stay under `/kaggle/working`. | The measured report shows `/kaggle/temp` at 0 GiB. `/tmp` is the root filesystem (TB free) and is not collected as kernel output, unlike `/kaggle/working` (19.5 GiB, downloaded). |
| D026 | 2026-12-15 | Amends D020: default `data.pool: local` copies ~12k originals to `/tmp` (bytes only, header-only dims) instead of reading 110k random files off the mount. `pool: all` stays available. | v5 hung with zero output for 11 h on mount random access; a local copy keeps the T4 fed and costs ~5 GB of `/tmp` and ~5 min of prep. |
| D027 | 2026-12-15 | Training always runs with a stall watchdog (`stall_minutes: 20`), a 5-step preflight and per-step logging for the first 10 steps. | A silent hang must cost minutes and leave a readable log, not a whole GPU session. |
| D028 | 2026-12-15 | DataLoader workers use the `spawn` start method, with an automatic `num_workers=0` fallback if the first batch does not arrive within `first_batch_timeout_s`. | v6 proved the data path was fast (0.2 s for 5 samples) while forked workers delivered nothing for 20 min. Auto-fallback keeps a working path even if the environment changes again. |
| D029 | 2026-12-16 | Published as public: benchmark dataset `aymencharafedn/ednupscale-benchmark` (100 images × 4 folders) and model `aymencharafedn/ednupscale` with two PyTorch instances (A, B). A is the headline instance (better on every tier). | User goal: dataset creator + model creator. Model cards carry only measured numbers; LPIPS field is absent because it was not measured. |
| D030 | 2026-12-16 | LPIPS is installed by the runner (`pip install lpips==0.1.4`, 300 s timeout) just before evaluation; if installation fails the eval continues with LPIPS `null`. | The Kaggle image lacks `lpips`; the metric is part of the evaluation protocol and must be measured, not faked. |
| D031 | 2026-12-16 | B_swinir is kept at its 6 h-cap result (32,050 steps) for publication; finishing 60k steps would need ~11 h (under the 12 h cap, over the 6 h budget) and is optional. | B already beats A on SSIM at easy/medium and was ahead at equal steps; the missing 28k steps are documented, not hidden. |
| D034 | 2026-12-16 | GitHub repo made **public**; `src/` renamed to the installable package `ednupscale` with `pyproject.toml`, Apache-2.0 `LICENSE`, console script `ednupscale`, public lazy API, bundled `configs/config.yaml` (wheel `share/ednupscale`, overridable by `--config`/`EDN_CONFIG`). Legacy `enhance.py` delegates to the package CLI. | User request: public GitHub + Python package. Tests (83), sanity check, sdist/wheel build and an out-of-repo wheel install + CLI run all verified; Kaggle code dataset and runner updated to the new package path. |
| D035 | 2026-12-16 | The method is named **Reverse Degradation Training (RDT)**: clean image -> second-order synthetic degradation -> one model learns the inverse, L1 to the clean source. Documented in the README with a banner (`docs/assets/banner.png`, built from a real model-A output on a published benchmark image) and a method diagram (`docs/assets/method.png`). | User chose the name. It labels the setup, not a new algorithm: the degradation chain follows the second-order approach popularised by Real-ESRGAN; the benchmark, models and numbers are ours. The naming note is in the README to avoid over-claiming. |
