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
