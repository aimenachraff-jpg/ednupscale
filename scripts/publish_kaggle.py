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
    else:
        lines.append("No evaluation JSON attached to this version.")
    lines += [
        "",
        "## Usage",
        "```bash",
        "python enhance.py --input photo.jpg --output out/ --model " + model,
        "```",
        "The checkpoint stores its own config; load it with `src.metrics.evaluate.load_model`.",
        "",
        "## Limits",
        "Lost detail cannot be recovered: the network produces a plausible image, and may",
        "hallucinate texture. It was trained on synthetic degradations, so real-world",
        "artifacts outside that distribution are handled less well. Not for forensic use.",
    ]
    return "\n".join(lines)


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
    from src.models.build import build_model, count_params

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
        "description": model_card(args.model, state, params_mb, eval_summary),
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
    shutil.copy2(ROOT / "configs" / "config.yaml", instance_dir / "config.yaml")
    (instance_dir / "MODEL_CARD.md").write_text(model_metadata["description"], encoding="utf-8")

    instance_metadata = {
        "ownerSlug": OWNER,
        "modelSlug": MODEL_SLUG,
        "instanceSlug": slug,
        "framework": "PyTorch",
        "overview": f"{args.model} residual restoration network, {params_mb:.2f} M params, "
                    f"validation PSNR {psnr:.2f} dB. Checkpoint stores its resolved config.",
        "usage": "```python\n"
                 "from src.models.build import build_model\n"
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

    create_model = kaggle(["models", "create", "-p", str(model_dir)])
    if create_model.returncode != 0 and "exists" in ((create_model.stdout or "") + (create_model.stderr or "")).lower():
        kaggle(["models", "update", "-p", str(model_dir)])
    elif create_model.returncode != 0:
        raise SystemExit("model create failed")

    create_instance = kaggle(["models", "instances", "create", "-p", str(instance_dir)])
    if create_instance.returncode != 0 and "exists" in (
        (create_instance.stdout or "") + (create_instance.stderr or "")
    ).lower():
        kaggle(["models", "instances", "versions", "create", "-p", str(instance_dir)])
    elif create_instance.returncode != 0:
        raise SystemExit("model instance create failed")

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
