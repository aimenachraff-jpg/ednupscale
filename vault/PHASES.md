---
tags:
  - phases
  - ednupscale
---

# Phases

Status: `done` means implemented **and** verified locally; `blocked` means waiting
on something external. Related: [[PROJECT]] · [[DECISIONS]] · [[EXPERIMENTS]]

| Phase | Scope | Status | Evidence |
| --- | --- | --- | --- |
| 0 | Repo, config, vault, Kaggle hardware cell | done — awaiting approval | `pytest tests` green, `scripts/sanity_phase0.py` green, pushed to GitHub |
| 1 | Clean dataset on Kaggle, provenance CSV | pending | — |
| 2 | 90/10 split by image, lists committed | pending | — |
| 3 | Second-order degradation + 20-sample realism grid | pending | — |
| 4 | Dataset/DataLoader + unit tests | pending | — |
| 5 | Experiments A (U-Net/NAFNet) and B (SwinIR) | pending | — |
| 6 | Evaluation: synthetic per tier, real photos, baselines | pending | — |
| 7 | Tiled CLI inference | pending | — |
| 8 | Optional: GAN fine-tune, curriculum, ONNX, Gradio | not started | — |

## Phase 0 — what was actually done

- Created `src/`, `configs/config.yaml`, `kaggle/`, `tests/`, `vault/`,
  `requirements.txt`, `README.md`, `.gitignore`, `pytest.ini`.
- Config covers every hyperparameter; hardware profiles override only
  `data.patch_size`, `train.batch_size`, `train.amp`, `train.num_workers`.
- `kaggle/phase0_hardware.py` is read-only: GPU/VRAM/CPU/RAM/disk/versions,
  prints JSON for copy-paste, writes nothing.
- `kaggle/run.ipynb` + `kaggle/CELLS.md`: clone private repo via the
  `GITHUB_TOKEN` Kaggle secret, verify imports, run the report.
- Private GitHub repo created and pushed.
- Local verification: unit tests + repo sanity script (see below).

## Phase 0 — pending

- Real hardware output from Kaggle → fill [[HARDWARE]].
- Confirm or change `hardware.profile` in `configs/config.yaml`.
- Explicit approval to start Phase 1.

## Commands

Local (no installs, no dataset):

```bash
python -m pytest tests -q
python scripts/sanity_phase0.py
```

Kaggle: `kaggle/CELLS.md`, cells 1 → 3.
