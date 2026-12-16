"""Evaluation on synthetic validation (full-reference) and real photos (visual).

    python -m ednupscale.metrics.evaluate --model A_unet
    python -m ednupscale.metrics.evaluate --model A_unet --real

Synthetic: PSNR / SSIM / LPIPS per severity tier + baselines + failure cases.
Real: no ground truth, side-by-side images only; no-reference metrics are
supplementary when ``pyiqa`` is installed.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from ednupscale.data.dataset import center_crop, list_images, read_rgb, read_rgb_capped, resize_min_side, seed_for
from ednupscale.data.split import read_list
from ednupscale.degradations.pipeline import DegradationPipeline
from ednupscale.inference.tiled import enhance_image
from ednupscale.metrics.classical import nlm_unsharp
from ednupscale.metrics.psnr_ssim import psnr, ssim
from ednupscale.models.build import build_model, count_params
from ednupscale.utils.config import apply_path_root, apply_profile, get, load_config

METHODS = ("model", "input", "nlm_unsharp")


def load_model(cfg: dict, model_name: str, checkpoint: Path, device: torch.device) -> torch.nn.Module:
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    # A checkpoint from a smoke run carries its own (smaller) architecture.
    build_cfg = state.get("config") if isinstance(state.get("config"), dict) else cfg
    model = build_model(model_name, build_cfg)
    weights = state.get("ema") if isinstance(state.get("ema"), dict) else state["model"]
    weights = {key.replace("module.", ""): value for key, value in weights.items()}
    model.load_state_dict(weights)
    model.to(device).eval()
    print(f"loaded {model_name} from {checkpoint} ({count_params(model) / 1e6:.2f} M params)")
    return model


def tier_items(cfg: dict, paths: list[Path], tier: str, limit: int):
    """Same crop and seed as the validation dataset, so numbers stay comparable."""
    patch = int(cfg["data"]["patch_size"])
    base = int(cfg["project"]["val_seed"])
    for path in paths[:limit]:
        clean = center_crop(resize_min_side(read_rgb_capped(path, patch), patch), patch)
        pipeline = DegradationPipeline(cfg["degradation"], seed=seed_for(path.name, base))
        yield path.name, pipeline(clean, tier=tier), clean


def _tensor(image: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1))).float().div(255.0).unsqueeze(0)


def _grid(degraded: np.ndarray, prediction: np.ndarray, clean: np.ndarray, path: Path) -> None:
    row = np.concatenate([degraded, prediction, clean], axis=1)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), cv2.cvtColor(row, cv2.COLOR_RGB2BGR))


def evaluate_synthetic(cfg: dict, model_name: str, model: torch.nn.Module, device: torch.device,
                       tiers: list[str], limit: int, use_lpips: bool) -> dict:
    paths = [Path(get(cfg, "paths.clean_dir")) / name
             for name in read_list(Path(get(cfg, "paths.splits_dir")) / "val.txt")]
    out_dir = Path(get(cfg, "paths.output_dir")) / "eval"
    out_dir.mkdir(parents=True, exist_ok=True)

    lpips_fn = None
    if use_lpips:
        try:
            import lpips

            lpips_fn = lpips.LPIPS(net=str(get(cfg, "eval.lpips_net"))).to(device).eval()
            print("LPIPS: enabled")
        except Exception as exc:  # noqa: BLE001
            print(f"LPIPS unavailable, skipping ({exc})")

    results: dict[str, dict[str, list[float]]] = {}
    failures: list[dict] = []

    for tier in tiers:
        scores = {method: {"psnr": [], "ssim": [], "lpips": []} for method in METHODS}
        samples: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []

        for name, degraded, clean in tier_items(cfg, paths, tier, limit):
            candidates = {
                "model": None,
                "input": degraded,
                "nlm_unsharp": nlm_unsharp(degraded),
            }
            with torch.no_grad():
                tensor = _tensor(degraded).to(device)
                prediction = model(tensor).clamp(0, 1).cpu()
            candidates["model"] = (prediction[0].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)

            clean_tensor = _tensor(clean)
            for method, image in candidates.items():
                tensor = _tensor(image)
                scores[method]["psnr"].append(float(psnr(tensor, clean_tensor)))
                scores[method]["ssim"].append(float(ssim(tensor, clean_tensor)))
                if lpips_fn is not None:
                    with torch.no_grad():
                        value = lpips_fn(tensor.to(device) * 2 - 1, clean_tensor.to(device) * 2 - 1)
                    scores[method]["lpips"].append(float(value))

            delta = scores["model"]["psnr"][-1] - scores["input"]["psnr"][-1]
            if delta < 0:
                failures.append({"image": name, "tier": tier, "delta_psnr": round(delta, 3)})

            if len(samples) < 4:
                samples.append((degraded, candidates["model"], clean))

        results[tier] = scores
        for index, (degraded, prediction, clean) in enumerate(samples):
            _grid(degraded, prediction, clean, out_dir / f"grid_{tier}_{index}.png")

        print(f"\n{tier.upper()}  ({len(scores['model']['psnr'])} images)")
        for method in METHODS:
            mean_psnr = float(np.mean(scores[method]["psnr"]))
            mean_ssim = float(np.mean(scores[method]["ssim"]))
            line = f"  {method:14s} PSNR {mean_psnr:6.2f} dB   SSIM {mean_ssim:.4f}"
            if scores[method]["lpips"]:
                line += f"   LPIPS {float(np.mean(scores[method]['lpips'])):.4f}"
            print(line)

    summary = {
        "model": model_name,
        "tiers": {
            tier: {
                method: {
                    key: (float(np.mean(values)) if values else None)
                    for key, values in stats.items()
                }
                for method, stats in per_method.items()
            }
            for tier, per_method in results.items()
        },
        "failures": sorted(failures, key=lambda item: item["delta_psnr"])[:20],
    }

    (out_dir / f"eval_{model_name}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with (out_dir / f"eval_{model_name}.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["tier", "method", "psnr", "ssim", "lpips"])
        for tier, methods in summary["tiers"].items():
            for method, metrics in methods.items():
                writer.writerow([tier, method, metrics["psnr"], metrics["ssim"], metrics["lpips"]])
    print(f"\nwritten: {out_dir / f'eval_{model_name}.json'}")
    if failures:
        print(f"failure cases (worse than input): {len(failures)}")
    return summary


def evaluate_real(cfg: dict, model: torch.nn.Module, device: torch.device, limit: int) -> None:
    real_dir = Path(get(cfg, "paths.real_test_dir"))
    if not real_dir.is_dir():
        print(f"real photos not found at {real_dir}; skipping")
        return

    out_dir = Path(get(cfg, "paths.output_dir")) / "real"
    out_dir.mkdir(parents=True, exist_ok=True)
    inference = cfg["inference"]
    for path in list_images(real_dir)[:limit]:
        image = read_rgb(path)
        restored = enhance_image(
            model, image, device,
            tile_size=int(inference["tile_size"]),
            overlap=int(inference["tile_overlap"]),
            fp16=bool(inference["fp16"]),
            tta=str(inference["tta"]),
        )
        comparison = np.concatenate([image, restored], axis=1)
        cv2.imwrite(str(out_dir / f"{path.stem}_compare.png"), cv2.cvtColor(comparison, cv2.COLOR_RGB2BGR))
    print(f"real comparisons written to {out_dir} (no full-reference metrics on real photos)")


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate a restoration model")
    parser.add_argument("--model", default="A_unet")
    parser.add_argument("--config", default=None)
    parser.add_argument("--profile", default=None)
    parser.add_argument("--ckpt", default=None)
    parser.add_argument("--tiers", nargs="+", default=["easy", "medium", "hard"])
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--real", action="store_true")
    parser.add_argument("--no-lpips", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="use outputs/smoke paths")
    args = parser.parse_args()

    cfg = apply_profile(load_config(args.config), args.profile)
    if args.smoke:
        cfg = apply_path_root(cfg, Path(__file__).resolve().parents[2] / "outputs" / "smoke")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = Path(args.ckpt) if args.ckpt else Path(get(cfg, "paths.checkpoint_dir")) / args.model / "best.pt"
    if not checkpoint.is_file():
        raise FileNotFoundError(f"checkpoint not found: {checkpoint}")

    model = load_model(cfg, args.model, checkpoint, device)
    limit = args.limit or int(get(cfg, "eval.max_val_images"))
    evaluate_synthetic(cfg, args.model, model, device, list(args.tiers), limit, not args.no_lpips)
    if args.real:
        evaluate_real(cfg, model, device, limit)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
