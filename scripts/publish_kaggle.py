"""Publish the benchmark dataset and a trained model to Kaggle.

    python scripts/publish_kaggle.py dataset --zip results/benchmark.zip
    python scripts/publish_kaggle.py model --model A_unet --checkpoint checkpoints/A_unet/best.pt
    python scripts/publish_kaggle.py model --model A_unet --checkpoint ... --eval results/eval_A_unet.json

Guards: refuses a smoke or untrained checkpoint, and a benchmark with fewer than
50 images. Publishing is public by default (that is the point); pass --private
to stage it privately first.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build" / "publish"
OWNER = "aymencharafedn"
DATASET_ID = f"{OWNER}/ednupscale-benchmark"
MODEL_SLUG = "ednupscale"
MODEL_TITLE = "ednupscale — blind image restoration"
INSTANCE_SLUGS = {"A_unet": "a-residual-unet", "B_swinir": "b-window-attention-unet"}
MIRROR_URL = "https://www.kaggle.com/datasets/innominate817/pexels-110k-768p-min-jpg"
BENCHMARK_URL = f"https://www.kaggle.com/datasets/{DATASET_ID}"
MODEL_URL = f"https://www.kaggle.com/models/{OWNER}/{MODEL_SLUG}"
REPO_URL = "https://github.com/aimenachraff-jpg/ednupscale"
DATASET_SUBTITLE = "100 photos x clean / easy / medium / hard synthetic degradation tiers"
DATASET_KEYWORDS = [
    "computer vision",
    "image",
    "deep learning",
    "denoising",
    "image super resolution",
]
DATASET_DESCRIPTION = """\
# ednupscale - blind image restoration benchmark

A deterministic **synthetic degradation benchmark** for blind restoration
(denoise, deblur, deresolve, deblock, colour) **without paired real data**.

100 Pexels photographs, published as a clean reference plus three severity tiers
of a second-order degradation chain (two passes, shuffled operators, random
severity): `clean/`, `easy/`, `medium/`, `hard/` (100 JPEG each, pixel-aligned).

Also included: `metadata.csv` (source URL, author, licence), `splits/val.txt`,
`config-degradation.yaml`, `benchmark.json`, `checksums.sha256`,
`LICENSE-IMAGES.md`.

## How it was made - Reverse Degradation Training (RDT)

Blur, noise, resize, JPEG (final pass, size preserved), colour, oversharpen,
banding, vignette - each with its own probability. Deterministic per file
(`seed = blake2b(name) + val_seed`). One model is trained to invert the chain.

## Baselines (100 images per tier)

Degraded input, measured **on these exact files at full resolution** (public
notebook): PSNR 24.38 / 21.98 / 20.08 dB, SSIM .744 / .615 / .589
(easy / medium / hard).

The project's models were evaluated on **256 px centre crops** with the chain
re-generated (input 21.61 / 20.35 / 18.79 dB; A_unet 23.13 / 21.56 / 20.43;
B_swinir 22.99 / 21.45 / 19.91); not directly comparable to the full-res row.

Notebook: https://www.kaggle.com/code/aymencharafedn/ednupscale-benchmark-baselines-psnr-ssim

LPIPS was not measured. Report per tier; do not train on these 100 images.

## Limits

Degradation removes information: a model can only estimate a plausible image and
may hallucinate texture. Not for forensic use.

## Licence

Images: Pexels License (attribution per image, see `LICENSE-IMAGES.md`).
Degradations, metadata and config: CC BY 4.0.

## Source

- Code and Python package: https://github.com/aimenachraff-jpg/ednupscale
- Models: https://www.kaggle.com/models/aymencharafedn/ednupscale
"""


def kaggle(args: list[str], timeout: int = 900) -> subprocess.CompletedProcess:
    print(f"$ kaggle {' '.join(args)}")
    result = subprocess.run(["kaggle", *args], capture_output=True, text=True, timeout=timeout)
    output = ((result.stdout or "") + (result.stderr or "")).strip()
    print("\n".join(line for line in output.splitlines() if "RequestsDependencyWarning" not in line)[-3000:])
    return result


def exists_in_my_listing(kind: str, ref: str) -> bool:
    result = kaggle([kind, "list", "-m", "--csv"], timeout=300)
    return ref.split("/")[-1] in (result.stdout or "")


def push_dataset(kind: str, folder: Path, message: str, public: bool) -> None:
    if exists_in_my_listing("datasets", DATASET_ID):
        kaggle(["datasets", "version", "-p", str(folder), "-m", message, "-r", "zip"])
    else:
        args = ["datasets", "create", "-p", str(folder), "-r", "zip"]
        if public:
            args.append("-u")
        result = kaggle(args)
        if result.returncode != 0:
            raise SystemExit("dataset create failed")


def dataset(args: argparse.Namespace) -> int:
    source = Path(args.zip)
    if not source.is_file():
        raise SystemExit(f"zip not found: {source}")
    folder = BUILD / "benchmark"
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    with zipfile.ZipFile(source) as handle:
        handle.extractall(folder)

    summary = json.loads((folder / "benchmark.json").read_text(encoding="utf-8"))
    if summary.get("images", 0) < 50:
        raise SystemExit(f"benchmark has {summary.get('images')} images; refusing to publish")

    metadata = {
        "title": "ednupscale blind restoration benchmark",
        "id": DATASET_ID,
        "subtitle": DATASET_SUBTITLE,
        "description": DATASET_DESCRIPTION,
        "keywords": DATASET_KEYWORDS,
        "licenses": [{"name": "other"}],
    }
    (folder / "dataset-metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    if args.dry_run:
        print(f"dry run: benchmark staged at {folder} ({summary['images']} images)")
        return 0
    push_dataset("datasets", folder, args.message, public=not args.private)
    print(f"dataset: https://www.kaggle.com/datasets/{DATASET_ID}")
    return 0


def _train_pool_size(cfg: dict) -> str:
    """Number of clean training images the checkpoint was trained on, from its own config."""
    data = cfg.get("data", {})
    pool = data.get("pool", "local")
    per_cat = int(data.get("local_pool_per_category", 1500)) if pool in ("local", "per_category") else None
    n_cat = len(data.get("categories", []))
    if per_cat and n_cat:
        return f"{per_cat * n_cat:,}"
    target = int(data.get("images_per_category_target", 0))
    return f"{target * n_cat:,}" if target and n_cat else "Pexels"


def model_description() -> str:
    """Model-level card shown on the model page (covers every variation)."""
    return "\n".join(
        [
            "# ednupscale — blind image restoration",
            "",
            "Two small PyTorch models for blind restoration of photographs degraded by a",
            "synthetic **second-order** chain (blur, noise, resize, JPEG, colour, oversharpen,",
            "banding, vignette; two passes in shuffled order, random severity tiers). Both are",
            "trained from scratch on synthetic pairs only (L1 loss, AdamW, cosine schedule,",
            "AMP, EMA) with no paired real data. We call this setup **Reverse Degradation",
            "Training (RDT)**: the model learns to invert a second-order synthetic",
            "degradation chain.",
            "",
            "## Variations",
            "",
            "| Variation | Architecture | Params | Training | Val PSNR easy / medium / hard | Val SSIM easy / medium / hard |",
            "| --- | --- | --- | --- | --- | --- |",
            "| `a-residual-unet` | `residual_unet` (residual U-Net) | 2.37 M | 60,000 steps, 152 min, 1x Tesla T4 | 23.13 / 21.56 / 20.43 | 0.7495 / 0.6649 / 0.6300 |",
            "| `b-window-attention-unet` | `swin_lite` (Swin-inspired window-attention U-Net) | 2.16 M | 32,050 steps (6 h budget cap), 360 min, 1x Tesla T4 | 22.99 / 21.45 / 19.91 | 0.7570 / 0.6669 / 0.6297 |",
            "",
            "Baselines measured on the same 100 validation images (256 px centre",
            "crops): degraded input 21.61 /",
            "20.35 / 18.79 dB PSNR (SSIM 0.6993 / 0.5939 / 0.5557); classical NLM + unsharp",
            "20.95 / 20.10 / 18.65 dB (SSIM 0.6869 / 0.6049 / 0.5702). LPIPS was not measured",
            "(package unavailable in that run); no perceptual metric is claimed.",
            "",
            "## Benchmark dataset",
            "",
            "The 100 held-out validation images with clean references and the same three",
            "degradation tiers are public: " + BENCHMARK_URL,
            "",
            "## Source & package",
            "",
            "- Code and Python package: " + REPO_URL,
            "",
            "Install the package from GitHub:",
            "",
            "```bash",
            f'pip install "ednupscale @ git+{REPO_URL}.git"',
            "ednupscale enhance --input photo.jpg --output out/ --model A_unet",
            "```",
            "",
            "Each variation ships `model.pt` (EMA weights + resolved config), `config.yaml`",
            "and `MODEL_CARD.md`. Load a checkpoint directly:",
            "",
            "```python",
            "import torch",
            "from ednupscale import build_model",
            "",
            "state = torch.load('model.pt', map_location='cpu', weights_only=False)",
            "model = build_model('A_unet', state['config']).eval()",
            "model.load_state_dict(state['ema'])",
            "```",
            "",
            "Use `B_swinir` for `b-window-attention-unet`.",
            "",
            "## Training data",
            "",
            "12,000-image Pexels subset (Pexels License), synthetic pairs only; source: "
            + MIRROR_URL + ".",
            "",
            "## Limits",
            "",
            "- Lost detail cannot be recovered: the network produces a plausible image and",
            "  may hallucinate texture.",
            "- Synthetic degradations do not cover every real camera / compression pipeline.",
            "- Not for forensic use.",
        ]
    )


def model_card(model: str, state: dict, params_mb: float, eval_summary: dict | None) -> str:
    cfg = state.get("config", {})
    psnr = float(state.get("psnr", 0.0))
    step = int(state.get("step", 0))
    lines = [
        f"# ednupscale — {model}",
        "",
        "Blind restoration of photographs degraded by a synthetic **second-order** chain",
        "(blur, noise, resize, JPEG, colour, oversharpen, banding, vignette; two passes,",
        "shuffled order, random severity tiers).",
        "",
        "## Architecture",
        f"`{cfg.get('models', {}).get(model, {}).get('arch', 'unknown')}`, {params_mb:.2f} M parameters,",
        "trained from scratch on 256 px crops. Output = input + learned correction.",
        "",
        "## Training",
        f"- checkpoint selected by validation PSNR: **{psnr:.2f} dB** at step {step}",
        f"- data: {_train_pool_size(cfg)}-image Pexels subset (Pexels License), synthetic pairs only",
        f"- loss L1, AdamW, cosine schedule, AMP, EMA",
        f"- source: {MIRROR_URL}",
        "",
        "## Evaluation (validation split, synthetic tiers)",
    ]
    if eval_summary:
        lines.append("")
        lines.append("| tier | model PSNR | input PSNR | model SSIM | input SSIM |")
        lines.append("| --- | --- | --- | --- | --- |")
        for tier, methods in eval_summary.get("tiers", {}).items():
            model_stats = methods.get("model", {})
            input_stats = methods.get("input", {})
            lines.append(
                f"| {tier} | {model_stats.get('psnr', 0):.2f} | {input_stats.get('psnr', 0):.2f} "
                f"| {model_stats.get('ssim', 0):.4f} | {input_stats.get('ssim', 0):.4f} |"
            )
        has_lpips = any(
            (methods.get("model", {}).get("lpips") is not None)
            for methods in eval_summary.get("tiers", {}).values()
        )
        lines += [
            "",
            ("LPIPS: " + ("measured" if has_lpips else "not measured (null); no perceptual metric is claimed.")),
        ]
    else:
        lines.append("No evaluation JSON attached to this version.")
    lines += [
        "",
        "## Benchmark",
        f"Held-out validation benchmark: {BENCHMARK_URL}",
        "",
        "## Source & package",
        f"Code: {REPO_URL}",
        "",
        "## Usage",
        "```bash",
        f'pip install "ednupscale @ git+{REPO_URL}.git"',
        "ednupscale enhance --input photo.jpg --output out/ --model " + model + " --ckpt model.pt",
        "```",
        "The checkpoint stores its own config; load it with `ednupscale.load_model`.",
        "",
        "## Limits",
        "Lost detail cannot be recovered: the network produces a plausible image, and may",
        "hallucinate texture. It was trained on synthetic degradations, so real-world",
        "artifacts outside that distribution are handled less well. Not for forensic use.",
    ]
    return "\n".join(lines)


def update_model_metadata(folder: Path) -> None:
    """Update an existing model's metadata with the CLI.

    `kaggle models update` sends `provenance_sources` in a FieldMask, which the
    server rejects (underscore in camelCase path). Provenance is set at creation
    and does not need resending, so drop it from the staged metadata for the
    update call and restore the local file afterwards.
    """
    metadata_path = folder / "model-metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    provenance = metadata.get("provenanceSources")
    if provenance:
        metadata["provenanceSources"] = ""
        metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    try:
        result = kaggle(["models", "update", "-p", str(folder)])
    finally:
        if provenance:
            metadata["provenanceSources"] = provenance
            metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    if result.returncode != 0:
        raise SystemExit("model metadata update failed")


def model(args: argparse.Namespace) -> int:
    checkpoint = Path(args.checkpoint)
    if not checkpoint.is_file():
        raise SystemExit(f"checkpoint not found: {checkpoint}")

    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if not isinstance(state, dict) or "model" not in state:
        raise SystemExit("not a training checkpoint")
    psnr = float(state.get("psnr", 0.0))
    patch = int(state.get("config", {}).get("data", {}).get("patch_size", 0))
    if psnr <= 0:
        raise SystemExit("checkpoint has no validation PSNR; refusing to publish untrained weights")
    if patch < 128 and not args.force:
        raise SystemExit(f"checkpoint looks like a smoke run (patch {patch}px); pass --force to override")

    sys.path.insert(0, str(ROOT))
    from ednupscale.models.build import build_model, count_params
    from ednupscale.utils.config import DEFAULT_CONFIG_PATH

    cfg = state["config"]
    params_mb = count_params(build_model(args.model, cfg)) / 1e6
    eval_summary = json.loads(Path(args.eval).read_text(encoding="utf-8")) if args.eval else None

    model_dir = BUILD / "model"
    model_dir.mkdir(parents=True, exist_ok=True)
    model_metadata = {
        "ownerSlug": OWNER,
        "title": MODEL_TITLE,
        "slug": MODEL_SLUG,
        "subtitle": "Blind restoration trained on synthetic second-order degradation",
        "isPrivate": args.private,
        "description": model_description(),
        "publishTime": "",
        "provenanceSources": MIRROR_URL,
    }
    (model_dir / "model-metadata.json").write_text(json.dumps(model_metadata, indent=2), encoding="utf-8")

    slug = args.instance or INSTANCE_SLUGS.get(args.model, args.model.lower())
    instance_dir = BUILD / f"instance_{slug}"
    if instance_dir.exists():
        shutil.rmtree(instance_dir)
    instance_dir.mkdir(parents=True)
    shutil.copy2(checkpoint, instance_dir / "model.pt")
    shutil.copy2(DEFAULT_CONFIG_PATH, instance_dir / "config.yaml")
    (instance_dir / "MODEL_CARD.md").write_text(model_metadata["description"], encoding="utf-8")

    instance_metadata = {
        "ownerSlug": OWNER,
        "modelSlug": MODEL_SLUG,
        "instanceSlug": slug,
        "framework": "PyTorch",
        "overview": model_card(args.model, state, params_mb, eval_summary),
        "usage": "```python\n"
                 "from ednupscale import build_model\n"
                 "import torch\n"
                 f"state = torch.load('model.pt', map_location='cpu', weights_only=False)\n"
                 f"model = build_model('{args.model}', state['config']).eval()\n"
                 "model.load_state_dict(state['ema'])\n"
                 "```",
        "licenseName": "Apache 2.0",
        "fineTunable": True,
        "trainingData": [MIRROR_URL],
        "modelInstanceType": "Unspecified",
        "baseModelInstanceId": 0,
        "externalBaseModelUrl": "",
    }
    (instance_dir / "model-instance-metadata.json").write_text(
        json.dumps(instance_metadata, indent=2), encoding="utf-8"
    )

    if args.dry_run:
        print(f"dry run: model staged at {model_dir}, instance at {instance_dir}")
        print(f"  params {params_mb:.2f} M, psnr {psnr:.2f} dB, step {int(state.get('step', 0))}")
        return 0

    kaggle(["models", "create", "-p", str(model_dir)])
    # Create the model or refresh its metadata when it already exists.
    update_model_metadata(model_dir)

    create_instance = kaggle(["models", "instances", "create", "-p", str(instance_dir)])
    if create_instance.returncode != 0:
        version = kaggle(["models", "instances", "versions", "create", "-p", str(instance_dir)])
        if version.returncode != 0:
            raise SystemExit("model instance create/version failed")
    # Always apply metadata (overview, usage, licence, ...), even on an existing instance.
    update_instance = kaggle(["models", "instances", "update", "-p", str(instance_dir)])
    if update_instance.returncode != 0:
        raise SystemExit("model instance metadata update failed")

    print(f"model: https://www.kaggle.com/models/{OWNER}/{MODEL_SLUG}/PyTorch/{slug}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Publish to Kaggle")
    parser.add_argument("--private", action="store_true", help="stage privately instead of public")
    parser.add_argument("--dry-run", action="store_true", help="stage locally, upload nothing")
    parser.add_argument("--message", default="update")
    sub = parser.add_subparsers(dest="command", required=True)

    dataset_parser = sub.add_parser("dataset")
    dataset_parser.add_argument("--zip", required=True)
    dataset_parser.set_defaults(func=dataset)

    model_parser = sub.add_parser("model")
    model_parser.add_argument("--model", required=True, choices=sorted(INSTANCE_SLUGS))
    model_parser.add_argument("--checkpoint", required=True)
    model_parser.add_argument("--eval", default=None)
    model_parser.add_argument("--instance", default=None)
    model_parser.add_argument("--force", action="store_true")
    model_parser.set_defaults(func=model)

    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
