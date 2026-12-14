# Kaggle pipeline

Everything heavy runs on Kaggle. The GitHub repo is private, so the code is
delivered as a **private Kaggle code dataset** and attached read-only.

## Artifacts

| Name | Kind | Visibility |
| --- | --- | --- |
| `aymencharafedn/ednupscale-code` | dataset (repo tree) | private |
| `aymencharafedn/ednupscale-train-a-unet` | kernel | private |
| `aymencharafedn/ednupscale-train-b-swinir` | kernel | private |
| `aymencharafedn/ednupscale-benchmark` | dataset | public (after a real run) |
| `aymencharafedn/ednupscale` | model | public (after a real run) |

## Flow

1. `scripts/kaggle_push.py` stages the repo, uploads a new code-dataset version,
   builds the kernel and pushes it.
2. The kernel (`kaggle/run_experiment.py`) writes to `/kaggle/working`:
   - `results/summary.json`, `run.log`, `hardware.json`
   - `results/metadata.csv`, `train.txt`, `val.txt`, `selection.json`
   - `results/degradation_grid.png`, evaluation JSON/CSV/grids
   - `results/benchmark.zip` (clean + easy/medium/hard, validation only)
   - `ednupscale/checkpoints/<model>/{best,latest}.pt`
3. `scripts/kaggle_watch.py` retries the push while the 2-session GPU limit is
   reached, then polls until the run ends and downloads the outputs.

## Data

`data.pool: all` trains straight off the mounted mirror
`/kaggle/input/pexels-110k-768p-min-jpg/.../images`: 110k images, zero copies,
validation fixed at 300 names. `EDN_CLEAN_DIR` redirects the config at runtime;
JPEGs much larger than the crop are decoded at 1/2–1/4 resolution.

`data.pool: per_category` instead copies a filtered 375-per-category subset into
`/kaggle/temp`.

## Limits and gotchas

- 2 concurrent batch GPU sessions per account; the CLI has no cancel command.
- Kernel id must match the title slug, else Kaggle creates a different slug.
- Kaggle extracts uploaded zip trees server-side (`kaggle datasets ... -r zip`).
- `/kaggle/working` is the only directory collected as kernel output. The image
  corpus lives in `/kaggle/temp` or on the mount so it is never downloaded.