"""Training entry point for experiments A and B.

    python -m ednupscale.train.run --model A_unet
    python -m ednupscale.train.run --model B_swinir
    python -m ednupscale.train.run --model A_unet --smoke   # CPU sanity, tiny data

Checkpoints: ``<checkpoint_dir>/<model>/latest.pt`` and ``best.pt``.
Resume is automatic unless ``train.resume`` is false.
"""

from __future__ import annotations

import argparse
import copy
import csv
import math
import os
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from ednupscale.data.dataset import RestorationDataset, list_images
from ednupscale.data.split import read_list
from ednupscale.metrics.psnr_ssim import psnr
from ednupscale.models.build import build_model, count_params
from ednupscale.utils.config import apply_path_root, apply_profile, get, load_config
from ednupscale.utils.seed import set_seed, worker_init_fn

REPO_ROOT = Path(__file__).resolve().parents[2]
_PROGRESS = [time.time()]


def start_watchdog(stall_minutes: float) -> None:
    """Abort the process if no training step completes for a long time.

    A hung read on Kaggle's dataset filesystem must not burn a 12 h session:
    exiting writes the log and lets the kernel finish with a clear error.
    """
    limit = max(60.0, float(stall_minutes) * 60.0)

    def loop() -> None:
        while True:
            time.sleep(30)
            idle = time.time() - _PROGRESS[0]
            if idle > limit:
                print(f"WATCHDOG: no progress for {idle / 60:.1f} min; aborting run", flush=True)
                os._exit(3)

    threading.Thread(target=loop, daemon=True).start()


class ModelEMA:
    """Exponential moving average kept as a frozen model copy."""

    def __init__(self, model: torch.nn.Module, decay: float = 0.999) -> None:
        self.module = copy.deepcopy(model).eval()
        for parameter in self.module.parameters():
            parameter.requires_grad_(False)
        self.decay = float(decay)

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        decay = self.decay
        for averaged, current in zip(self.module.state_dict().values(), model.state_dict().values()):
            if averaged.dtype.is_floating_point:
                averaged.mul_(decay).add_(current.detach(), alpha=1.0 - decay)
            else:
                averaged.copy_(current)


def _autocast(device: torch.device, enabled: bool):
    return torch.amp.autocast(device_type=device.type, enabled=enabled)


def _scaler(device: torch.device, enabled: bool):
    """AMP grad scaler across torch versions (2.11 deprecates torch.cuda.amp)."""
    active = enabled and device.type == "cuda"
    try:
        return torch.amp.GradScaler(device.type, enabled=active)
    except (AttributeError, TypeError):  # pragma: no cover - older torch
        return torch.cuda.amp.GradScaler(enabled=active)


def _resolve_paths(cfg: dict, smoke_root: Path | None) -> None:
    if smoke_root is None:
        return
    cfg["paths"].update(apply_path_root(cfg, smoke_root)["paths"])


def _make_synthetic_images(root: Path, count: int, size: int, seed: int) -> list[Path]:
    """Tiny shape images for the local smoke test; no dataset involved."""
    rng = np.random.default_rng(seed)
    root.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for index in range(count):
        image = np.full((size, size, 3), rng.integers(20, 235, 3), dtype=np.uint8)
        for _ in range(6):
            color = tuple(int(v) for v in rng.integers(0, 255, 3))
            x0, y0 = int(rng.integers(0, size - 8)), int(rng.integers(0, size - 8))
            x1, y1 = int(rng.integers(x0 + 4, size)), int(rng.integers(y0 + 4, size))
            if rng.random() < 0.5:
                cv2.rectangle(image, (x0, y0), (x1, y1), color, -1)
            else:
                cv2.circle(image, (x0, y0), max(3, (x1 - x0) // 2), color, -1)
        path = root / f"synthetic_{index:03d}.png"
        cv2.imwrite(str(path), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
        paths.append(path)
    return paths


def _smoke_overrides(cfg: dict) -> None:
    cfg["data"]["patch_size"] = 64
    cfg["train"].update(
        {
            "batch_size": 2,
            "num_workers": 0,
            "epochs": 1,
            "iters_per_epoch": 12,
            "val_every_steps": 6,
            "ckpt_every_steps": 12,
            "log_every_steps": 3,
            "warmup_iters": 2,
            "max_hours_per_run": 0.05,
            "early_stop_patience": 2,
            "ema_decay": 0.9,
        }
    )
    cfg["eval"]["max_val_images"] = 4
    cfg["models"]["A_unet"].update({"base_width": 16, "depth": 2})
    cfg["models"]["B_swinir"].update({"dims": [16, 32], "blocks": [1, 1], "heads": [2, 4]})


def build_loaders(
    cfg: dict, train_paths: list[Path], val_paths: list[Path], workers: int | None = None
) -> tuple[DataLoader, DataLoader]:
    train_dataset = RestorationDataset(train_paths, cfg, train=True)
    val_dataset = RestorationDataset(val_paths, cfg, train=False)
    num_workers = int(get(cfg, "train.num_workers")) if workers is None else int(workers)
    pin = torch.cuda.is_available()
    train_loader = DataLoader(
        train_dataset,
        batch_size=int(get(cfg, "train.batch_size")),
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin,
        drop_last=len(train_dataset) >= int(get(cfg, "train.batch_size")),
        worker_init_fn=worker_init_fn if num_workers > 0 else None,
        persistent_workers=False,
    )
    val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False, num_workers=0)
    return train_loader, val_loader


def use_spawn_start_method() -> None:
    """DataLoader workers on this Kaggle image deadlock with the fork method."""
    try:
        import torch.multiprocessing as mp

        mp.set_start_method("spawn", force=True)
        print("loader: multiprocessing start method = spawn", flush=True)
    except Exception as exc:  # noqa: BLE001
        print(f"loader: could not set spawn ({exc}); keeping default", flush=True)


def first_batch(iterator, timeout: float):
    """Return the first batch, or None if the loader does not deliver in time."""
    box: dict = {}

    def pull() -> None:
        try:
            box["batch"] = next(iterator)
        except Exception as exc:  # noqa: BLE001
            box["error"] = exc

    thread = threading.Thread(target=pull, daemon=True)
    thread.start()
    thread.join(timeout)
    return box.get("batch")


def _lr_lambda(warmup: int, total: int, min_ratio: float):
    def schedule(step: int) -> float:
        if step < warmup:
            return max(1e-3, step / max(1, warmup))
        progress = (step - warmup) / max(1, total - warmup)
        return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    return schedule


@torch.no_grad()
def validate(model: torch.nn.Module, loader: DataLoader, device: torch.device, max_images: int) -> float:
    model.eval()
    total, count = 0.0, 0
    for batch in loader:
        if count >= max_images:
            break
        degraded = batch["degraded"].to(device)
        clean = batch["clean"].to(device)
        prediction = model(degraded).clamp(0, 1)
        total += float(psnr(prediction, clean).sum())
        count += degraded.size(0)
    model.train()
    return total / max(1, count)


def _save_grid(degraded: torch.Tensor, prediction: torch.Tensor, clean: torch.Tensor, path: Path, n: int = 4) -> None:
    def to_u8(tensor: torch.Tensor) -> np.ndarray:
        array = tensor.detach().clamp(0, 1).mul(255).round().byte().cpu().numpy()
        return array.transpose(0, 2, 3, 1)

    rows = [to_u8(degraded[:n]), to_u8(prediction[:n]), to_u8(clean[:n])]
    grid = np.concatenate([np.concatenate(list(row), axis=1) for row in rows], axis=0)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))


def _append_csv(path: Path, row: dict[str, float | int | str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        if new:
            writer.writeheader()
        writer.writerow(row)


def train(cfg: dict, model_name: str, device: torch.device) -> None:
    train_cfg = cfg["train"]
    ckpt_dir = Path(get(cfg, "paths.checkpoint_dir")) / model_name
    log_dir = Path(get(cfg, "paths.log_dir"))
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    model = build_model(model_name, cfg).to(device)
    print(f"model: {model_name}  params: {count_params(model) / 1e6:.2f} M  device: {device}")
    ema = ModelEMA(model, decay=float(train_cfg["ema_decay"]))

    optimizer = torch.optim.Adam(model.parameters(), lr=float(train_cfg["lr"]), weight_decay=float(train_cfg["weight_decay"]))
    total_steps = int(train_cfg["epochs"]) * int(train_cfg["iters_per_epoch"])
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        _lr_lambda(int(train_cfg["warmup_iters"]), total_steps, float(train_cfg["cosine_min_lr"]) / float(train_cfg["lr"])),
    )
    amp = bool(train_cfg["amp"]) and device.type == "cuda"
    scaler = _scaler(device, amp)

    best_psnr = 0.0
    start_epoch, step, stale = 0, 0, 0
    latest = ckpt_dir / "latest.pt"
    if bool(train_cfg["resume"]) and latest.is_file():
        state = torch.load(latest, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        ema.module.load_state_dict(state["ema"])
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        scheduler.load_state_dict(state["scheduler"])
        start_epoch = int(state["epoch"])
        step = int(state["step"])
        best_psnr = float(state["best_psnr"])
        stale = int(state.get("stale", 0))
        print(f"resumed from {latest} at epoch {start_epoch}, step {step}, best {best_psnr:.3f} dB")

    train_names = read_list(Path(get(cfg, "paths.splits_dir")) / "train.txt")
    val_names = read_list(Path(get(cfg, "paths.splits_dir")) / "val.txt")
    clean_dir = Path(get(cfg, "paths.clean_dir"))
    train_paths = [clean_dir / name for name in train_names]
    val_paths = [clean_dir / name for name in val_names]

    if int(get(cfg, "train.num_workers")) > 0:
        use_spawn_start_method()
    train_loader, val_loader = build_loaders(cfg, train_paths, val_paths)
    start_watchdog(float(train_cfg.get("stall_minutes", 20)))

    # Preflight: touch a few real samples before the GPU starts. A stalled or
    # pathologically slow data path must fail here (or trip the watchdog), never
    # silently sit for hours.
    preflight = time.time()
    for _ in range(5):
        train_loader.dataset[int(np.random.randint(len(train_loader.dataset)))]
        _PROGRESS[0] = time.time()
    print(f"preflight: 5 samples in {time.time() - preflight:.1f}s", flush=True)
    val_batch = next(iter(val_loader))
    _PROGRESS[0] = time.time()

    started = time.time()
    iterator = iter(train_loader)
    timeout = float(train_cfg.get("first_batch_timeout_s", 240))
    pending = first_batch(iterator, timeout)
    if pending is None:
        workers = int(get(cfg, "train.num_workers"))
        print(f"loader: no batch within {timeout:.0f}s with {workers} workers; "
              f"continuing in-process (num_workers=0)", flush=True)
        _PROGRESS[0] = time.time()
        cfg["train"]["num_workers"] = 0
        train_loader, val_loader = build_loaders(cfg, train_paths, val_paths, workers=0)
        iterator = iter(train_loader)
        pending = first_batch(iterator, 600)
        if pending is None:
            raise RuntimeError("data loader delivered no batch even with num_workers=0")
        print("loader: in-process loading works", flush=True)
    _PROGRESS[0] = time.time()

    model.train()
    heartbeat = int(train_cfg.get("heartbeat_steps", 10))
    print(f"data: {len(train_loader.dataset)} train images, {len(val_loader.dataset)} val images, "
          f"batch {train_cfg['batch_size']}, workers {train_cfg['num_workers']}", flush=True)

    for epoch in range(start_epoch, int(train_cfg["epochs"])):
        for _ in range(int(train_cfg["iters_per_epoch"])):
            step += 1
            wait_started = time.time()
            if pending is not None:
                batch, pending = pending, None
            else:
                try:
                    batch = next(iterator)
                except StopIteration:
                    iterator = iter(train_loader)
                    batch = next(iterator)
            batch_wait = time.time() - wait_started
            _PROGRESS[0] = time.time()
            degraded = batch["degraded"].to(device, non_blocking=True)
            clean = batch["clean"].to(device, non_blocking=True)

            with _autocast(device, amp):
                prediction = model(degraded)
                loss = F.l1_loss(prediction, clean)

            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(train_cfg["grad_clip"]))
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            ema.update(model)

            if step <= heartbeat:
                print(f"step {step:6d}  loss {loss.item():.4f}  data {batch_wait:5.2f}s  "
                      f"total {time.time() - wait_started:5.2f}s", flush=True)

            if step % int(train_cfg["log_every_steps"]) == 0:
                elapsed = (time.time() - started) / 60.0
                lr = scheduler.get_last_lr()[0]
                print(f"step {step:6d}  loss {loss.item():.4f}  lr {lr:.2e}  {elapsed:.1f} min")
                _append_csv(log_dir / f"{model_name}_train.csv", {
                    "step": step, "epoch": epoch, "loss": round(loss.item(), 6), "lr": lr, "minutes": round(elapsed, 3),
                })

            if step % int(train_cfg["val_every_steps"]) == 0:
                score = validate(ema.module, val_loader, device, int(cfg["eval"]["max_val_images"]))
                print(f"  val PSNR {score:.3f} dB  (best {max(best_psnr, score):.3f})")
                _append_csv(log_dir / f"{model_name}_val.csv", {"step": step, "epoch": epoch, "psnr": round(score, 4)})
                with torch.no_grad():
                    with _autocast(device, amp):
                        prediction = ema.module(val_batch["degraded"].to(device)).clamp(0, 1)
                improved = score > best_psnr
                if improved:
                    _save_grid(
                        val_batch["degraded"], prediction.cpu(), val_batch["clean"],
                        log_dir / "samples" / f"{model_name}_step{step}.png",
                    )
                if improved:
                    best_psnr, stale = score, 0
                    torch.save({"model": model.state_dict(), "ema": ema.module.state_dict(),
                                "config": cfg, "step": step, "psnr": score, "model_name": model_name},
                               ckpt_dir / "best.pt")
                else:
                    stale += 1

            if step % int(train_cfg["ckpt_every_steps"]) == 0 or step == total_steps:
                torch.save({"model": model.state_dict(), "ema": ema.module.state_dict(),
                            "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                            "scaler": scaler.state_dict(), "epoch": epoch, "step": step,
                            "best_psnr": best_psnr, "stale": stale, "config": cfg, "model_name": model_name},
                           latest)

            if (time.time() - started) / 3600.0 > float(train_cfg["max_hours_per_run"]):
                print("time budget reached; saving and stopping cleanly")
                torch.save({"model": model.state_dict(), "ema": ema.module.state_dict(),
                            "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                            "scaler": scaler.state_dict(), "epoch": epoch, "step": step,
                            "best_psnr": best_psnr, "stale": stale, "config": cfg, "model_name": model_name},
                           latest)
                return

            if stale >= int(train_cfg["early_stop_patience"]):
                print(f"early stopping after {stale} validations without improvement")
                return

        if step >= total_steps:
            break

    print(f"done: best val PSNR {best_psnr:.3f} dB  checkpoints in {ckpt_dir}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Train a restoration model")
    parser.add_argument("--model", default="A_unet")
    parser.add_argument("--config", default=None)
    parser.add_argument("--profile", default=None)
    parser.add_argument("--smoke", action="store_true", help="tiny synthetic CPU run")
    parser.add_argument("--hours", type=float, default=None, help="override the per-run time budget")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    cfg = apply_profile(load_config(args.config), args.profile)
    if args.hours is not None:
        cfg["train"]["max_hours_per_run"] = float(args.hours)
    if args.smoke:
        _smoke_overrides(cfg)
        _resolve_paths(cfg, REPO_ROOT / "outputs" / "smoke")
        cfg["train"]["resume"] = False

    set_seed(int(cfg["project"]["seed"]), bool(cfg["project"]["deterministic"]))
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    if args.smoke:
        root = Path(get(cfg, "paths.data_root"))
        train_paths = _make_synthetic_images(root / "clean", 6, 96, seed=1)
        val_paths = _make_synthetic_images(root / "val_clean", 4, 96, seed=2)
        splits = Path(get(cfg, "paths.splits_dir"))
        splits.mkdir(parents=True, exist_ok=True)
        (splits / "train.txt").write_text("\n".join(p.name for p in train_paths) + "\n", encoding="utf-8")
        (splits / "val.txt").write_text("\n".join(p.name for p in val_paths) + "\n", encoding="utf-8")
        # val images live beside the train set for the smoke run
        for path in val_paths:
            (root / "clean" / path.name).write_bytes(path.read_bytes())
        cfg["paths"]["clean_dir"] = str(root / "clean")

    train(cfg, args.model, device)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
