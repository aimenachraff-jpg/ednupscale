# data/ — Kaggle only

This folder is gitignored except this README, `metadata.csv`, `splits/` and
`.gitkeep`. Images are downloaded and processed **only on Kaggle**, never here.

Expected layout on `/kaggle/working/ednupscale/data`:

```
metadata.csv        provenance for every kept image (committed)
splits/             train.txt / val.txt (committed)
raw/                API downloads, gitignored
clean/              filtered, downscaled PNGs, gitignored
```

Rules: min 1024 px short side, blur filtered by Laplacian variance, duplicates
removed by perceptual hash, ~2x INTER_AREA downscale, PNG output.
