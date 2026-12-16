"""Kaggle batch runner: select data, split, train one model, evaluate, summarise.

Pushed through the Kaggle API by ``scripts/kaggle_push.py``. The repository is
delivered as a private code dataset (a single zip) and the image corpus is the
public Pexels mirror dataset, mounted read-only. Nothing large is written to
/kaggle/working except checkpoints and small reports.

Environment:
    EDN_MODEL           A_unet (default) or B_swinir
    EDN_HOURS           training time budget (default 6)
    EDN_PER_CATEGORY    images per category in the subset (default data.local_pool_per_category = 1500)
    EDN_EVAL_LIMIT      validation images per tier (default 100)
    EDN_SKIP_TRAIN      1 = data + hardware only
    EDN_INSTALL_LPIPS   1 = pip install lpips before evaluation (default 1)
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

REPO = Path("/kaggle/working/ednupscale")
RESULTS = Path("/kaggle/working/results")
INPUT = Path("/kaggle/input")
MIRROR_ROOT = Path("/kaggle/input/pexels-110k-768p-min-jpg")
PY = sys.executable or "python"
TIMINGS: dict[str, float] = {}


class Tee:
    def __init__(self, path: Path) -> None:
        self.handle = path.open("a", encoding="utf-8", buffering=1)

    def __call__(self, message: str = "") -> None:
        print(message, flush=True)
        self.handle.write(str(message) + "\n")

    def close(self) -> None:
        self.handle.close()


def run(command: list[str], log: Tee, cwd: Path = REPO, timeout: float | None = None) -> None:
    log(f"$ {' '.join(command)}")
    started = time.time()
    env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONPATH=str(cwd))
    process = subprocess.Popen(
        command, cwd=str(cwd), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1
    )
    assert process.stdout is not None
    try:
        for line in process.stdout:
            log(line.rstrip())
        code = process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        process.kill()
        raise RuntimeError(f"command timed out after {timeout}s: {' '.join(command)}")
    if code != 0:
        raise RuntimeError(f"command failed with exit code {code}: {' '.join(command)}")
    log(f"  ({time.time() - started:.1f}s)")


def _list_input() -> str:
    if not INPUT.is_dir():
        return "missing"
    return ", ".join(sorted(path.name for path in INPUT.iterdir())) or "empty"


def _zip_has_repo(archive: Path) -> bool:
    import zipfile

    try:
        with zipfile.ZipFile(archive) as handle:
            return any(name.startswith("ednupscale/data/select.py") for name in handle.namelist())
    except Exception:  # noqa: BLE001
        return False


def _iter_dirs(root: Path, max_depth: int = 5, cap: int = 600):
    """Breadth-first directory walk that never descends into image folders."""
    queue: list[tuple[Path, int]] = [(root, 0)]
    visited = 0
    while queue and visited < cap:
        current, depth = queue.pop(0)
        visited += 1
        yield current
        if depth >= max_depth:
            continue
        try:
            children = [path for path in current.iterdir() if path.is_dir()]
        except OSError:
            continue
        for child in children:
            if child.name == "images":
                continue
            queue.append((child, depth + 1))


def _is_repo(folder: Path) -> bool:
    return (folder / "ednupscale" / "data" / "select.py").is_file()


def locate_code(log: Tee, attempts: int = 30, delay: int = 5) -> Path:
    """Find the attached code dataset anywhere under /kaggle/input.

    Measured 2026-12-15: kernels see `/kaggle/input/datasets/<owner>/<slug>/...`
    instead of `/kaggle/input/<slug>`, and the mount appears after the script
    starts. So: wait, then walk a bounded tree instead of guessing one path.
    """
    for attempt in range(1, attempts + 1):
        if INPUT.is_dir():
            for folder in _iter_dirs(INPUT):
                if _is_repo(folder):
                    return folder
                for archive in folder.glob("*.zip"):
                    if _zip_has_repo(archive):
                        return archive
        log(f"code dataset not visible yet (attempt {attempt}/{attempts}); /kaggle/input = {_list_input()}")
        time.sleep(delay)
    raise FileNotFoundError(f"code dataset never appeared; /kaggle/input = {_list_input()}")


def bootstrap(log: Tee) -> None:
    if REPO.exists():
        shutil.rmtree(REPO)
    REPO.mkdir(parents=True)
    source = locate_code(log)
    if source.is_dir():
        shutil.copytree(source, REPO, dirs_exist_ok=True)
    else:
        shutil.unpack_archive(str(source), str(REPO))
        log(f"code: unpacked {source.name}")
    missing = [name for name in ("ednupscale", "configs", "kaggle/phase0_hardware.py") if not (REPO / name).exists()]
    if missing:
        raise RuntimeError(f"code dataset incomplete, missing: {missing}")
    log(f"code: {len(list(REPO.rglob('*.py')))} python files from {source} into {REPO}")


def _search_images_root() -> Path | None:
    known = [
        MIRROR_ROOT / "images",
        MIRROR_ROOT / MIRROR_ROOT.name / "images",
        MIRROR_ROOT / "pexels-110k-768p-min-jpg" / "images",
    ]
    for candidate in known:
        if candidate.is_dir() and next(candidate.glob("*.jpg"), None) is not None:
            return candidate
    if INPUT.is_dir():
        for folder in _iter_dirs(INPUT):
            images = folder / "images"
            if images.is_dir() and next(images.glob("*.jpg"), None) is not None:
                return images
    return None


def find_images_root(log: Tee, attempts: int = 60, delay: int = 5) -> Path:
    for attempt in range(1, attempts + 1):
        found = _search_images_root()
        if found is not None:
            log(f"images: {found}")
            return found
        log(f"image mount not visible yet (attempt {attempt}/{attempts}); /kaggle/input = {_list_input()}")
        time.sleep(delay)
    raise FileNotFoundError(f"cannot locate the image folder under {MIRROR_ROOT}; /kaggle/input = {_list_input()}")


def stage_hardware(log: Tee) -> None:
    run([PY, "kaggle/phase0_hardware.py", "--out", str(RESULTS / "hardware.json")], log)


def prepare_paths(log: Tee) -> None:
    """Pick a writable data root for splits + metadata.

    Measured 2026-12-15: `/kaggle/temp` reports 0 GiB, `/kaggle/working` is
    capped at ~19.5 GiB and is collected as output. `/tmp` sits on the root
    filesystem, so the copied image pool can live there for free.
    """
    for root in (Path("/tmp/ednupscale/data"), Path("/kaggle/working/ednupscale/data")):
        try:
            root.mkdir(parents=True, exist_ok=True)
            probe = root / ".write_test"
            probe.write_text("ok", encoding="utf-8")
            probe.unlink()
        except OSError as exc:
            log(f"data root {root} not writable ({exc})")
            continue
        os.environ.setdefault("EDN_DATA_ROOT", str(root))
        os.environ.setdefault("EDN_METADATA_CSV", str(root / "metadata.csv"))
        os.environ.setdefault("EDN_SPLITS_DIR", str(root / "splits"))
        log(f"data root: {root} (writable)")
        return
    raise RuntimeError("no writable data root")


def _config_value(dotted: str, default):
    try:
        sys.path.insert(0, str(REPO))
        from ednupscale.utils.config import get, load_config

        return get(load_config(), dotted)
    except Exception:  # noqa: BLE001
        return default


def stage_data(log: Tee) -> Path:
    """Prepare the corpus, then the split.

    pool=local (default) : copy a fast header-checked subset (original JPEG bytes,
                          no decode) into the writable data root. Local reads keep
                          the GPU fed; reading 110k random files off the mount
                          stalled a run.
    pool=all             : no copy, train straight off the read-only mount.
    """
    pool = os.environ.get("EDN_POOL", "local")
    root = find_images_root(log)
    if pool == "all":
        os.environ["EDN_CLEAN_DIR"] = str(root)
        log(f"pool=all: training reads directly from {root}")
        run([PY, "-m", "ednupscale.data.split", "--clean-dir", str(root)], log)
        run([PY, "-m", "ednupscale.data.select", "--attach", str(root)], log)
    else:
        per_category = int(
            os.environ.get("EDN_PER_CATEGORY", "0") or 0
        ) or int(_config_value("data.local_pool_per_category", 1500))
        log(f"pool=local: copying {per_category}/category from {root}")
        run([PY, "-m", "ednupscale.data.select", "--source", str(root), "--per-category", str(per_category)], log)
        run([PY, "-m", "ednupscale.data.split"], log)
    return root


def stage_preview(log: Tee) -> None:
    run([PY, "-m", "ednupscale.degradations.preview", "--n", "8", "--out", "outputs/degradation_grid.png"], log)
    target = RESULTS / "degradation_grid.png"
    source = REPO / "outputs" / "degradation_grid.png"
    if source.is_file():
        shutil.copy2(source, target)
        log(f"grid -> {target}")


def stage_train(log: Tee, model: str, hours: float) -> None:
    run([PY, "-m", "ednupscale.train.run", "--model", model, "--hours", str(hours)], log, timeout=hours * 3600 + 1800)


def stage_lpips(log: Tee) -> None:
    """Install LPIPS when the kernel has internet; evaluation skips it gracefully if not.

    Measured 2026-12-16: the image has no `lpips` module, so every LPIPS value
    in eval_*.json came out null (P012).
    """
    if os.environ.get("EDN_INSTALL_LPIPS", "1") != "1":
        return
    try:
        result = subprocess.run(
            [PY, "-m", "pip", "install", "--quiet", "--no-input", "--disable-pip-version-check", "lpips==0.1.4"],
            capture_output=True,
            text=True,
            timeout=300,
        )
        log(f"lpips install: rc={result.returncode}")
        if result.returncode != 0:
            log(((result.stderr or "") + (result.stdout or "")).strip()[-600:])
    except Exception as exc:  # noqa: BLE001
        log(f"lpips install skipped: {exc}")


def stage_eval(log: Tee, model: str) -> None:
    limit = int(os.environ.get("EDN_EVAL_LIMIT", "100"))
    run([PY, "-m", "ednupscale.metrics.evaluate", "--model", model, "--limit", str(limit), "--real"], log)


def stage_benchmark(log: Tee) -> None:
    if os.environ.get("EDN_BENCHMARK", "1") != "1":
        return
    limit = int(os.environ.get("EDN_EVAL_LIMIT", "100"))
    out = Path("/kaggle/working/benchmark")
    run([PY, "-m", "ednupscale.data.benchmark", "--limit", str(limit), "--out", str(out)], log)
    shutil.make_archive(str(RESULTS / "benchmark"), "zip", root_dir=str(out))
    log(f"benchmark zip -> {RESULTS / 'benchmark.zip'}")


def copy_artifacts(log: Tee, model: str) -> None:
    cfg = load_config()
    pairs = [
        (Path(cfg["paths"]["metadata_csv"]), RESULTS / "metadata.csv"),
        (Path(cfg["paths"]["splits_dir"]) / "train.txt", RESULTS / "train.txt"),
        (Path(cfg["paths"]["splits_dir"]) / "val.txt", RESULTS / "val.txt"),
        (Path(cfg["paths"]["data_root"]) / "selection.json", RESULTS / "selection.json"),
        (Path(cfg["paths"]["output_dir"]) / "eval" / f"eval_{model}.json", RESULTS / f"eval_{model}.json"),
        (Path(cfg["paths"]["output_dir"]) / "eval" / f"eval_{model}.csv", RESULTS / f"eval_{model}.csv"),
        (Path(cfg["paths"]["log_dir"]) / f"{model}_train.csv", RESULTS / f"{model}_train.csv"),
        (Path(cfg["paths"]["log_dir"]) / f"{model}_val.csv", RESULTS / f"{model}_val.csv"),
    ]
    for source, target in pairs:
        if source.is_file():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
            log(f"copied {source.name}")

    for folder, pattern in (
        (Path(cfg["paths"]["log_dir"]) / "samples", f"{model}_*.png"),
        (Path(cfg["paths"]["output_dir"]) / "eval", "grid_*.png"),
        (Path(cfg["paths"]["output_dir"]) / "real", "*_compare.png"),
    ):
        if folder.is_dir():
            for source in sorted(folder.glob(pattern))[:8]:
                target = RESULTS / "samples" / source.name
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, target)
                log(f"copied sample {source.name}")


def load_config() -> dict:
    sys.path.insert(0, str(REPO))
    from ednupscale.utils.config import load_config as loader

    return loader()


def summarise(log: Tee, model: str, started: float) -> None:
    cfg = load_config()
    summary: dict = {
        "model": model,
        "hours_budget": float(os.environ.get("EDN_HOURS", "6")),
        "pool": os.environ.get("EDN_POOL", "local"),
        "per_category": int(os.environ.get("EDN_PER_CATEGORY", "0")),
        "total_seconds": round(time.time() - started, 1),
        "timings": {key: round(value, 1) for key, value in TIMINGS.items()},
    }
    for name in ("hardware.json", "selection.json", f"eval_{model}.json"):
        path = RESULTS / name
        if path.is_file():
            summary[name.replace(".json", "")] = json.loads(path.read_text(encoding="utf-8"))

    splits = Path(cfg["paths"]["splits_dir"])
    for name in ("train", "val"):
        path = splits / f"{name}.txt"
        if path.is_file():
            summary[f"{name}_images"] = len([line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()])

    best = Path(cfg["paths"]["checkpoint_dir"]) / model / "best.pt"
    if best.is_file():
        import torch

        state = torch.load(best, map_location="cpu", weights_only=False)
        summary["best_val_psnr"] = round(float(state.get("psnr", 0.0)), 3)
        summary["best_step"] = int(state.get("step", 0))
        summary["best_gb"] = round(best.stat().st_size / 1024**3, 3)
    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log(json.dumps(summary, indent=2))


def main() -> int:
    RESULTS.mkdir(parents=True, exist_ok=True)
    log = Tee(RESULTS / "run.log")
    started = time.time()
    model = os.environ.get("EDN_MODEL", "A_unet")
    hours = float(os.environ.get("EDN_HOURS", "6"))
    skip_train = os.environ.get("EDN_SKIP_TRAIN", "0") == "1"

    log(f"model={model} hours={hours} skip_train={skip_train} python={sys.version.split()[0]}")
    try:
        marks = {}

        bootstrap(log)
        marks["bootstrap"] = time.time()
        prepare_paths(log)
        stage_hardware(log)
        marks["hardware"] = time.time()
        stage_data(log)
        marks["data"] = time.time()
        stage_preview(log)
        marks["preview"] = time.time()

        TIMINGS.clear()
        TIMINGS.update(
            {
                "bootstrap": marks["bootstrap"] - started,
                "hardware": marks["hardware"] - marks["bootstrap"],
                "data": marks["data"] - marks["hardware"],
                "preview": marks["preview"] - marks["data"],
            }
        )

        if not skip_train:
            stage_train(log, model, hours)
            TIMINGS["train"] = time.time() - marks["preview"]
            stage_lpips(log)
            stage_eval(log, model)
            TIMINGS["eval"] = time.time() - marks["preview"] - TIMINGS["train"]
            stage_benchmark(log)
            TIMINGS["benchmark"] = time.time() - marks["preview"] - TIMINGS["train"] - TIMINGS["eval"]

        copy_artifacts(log, model)
        summarise(log, model, started)
        log("finished")
        return 0
    except Exception as exc:  # noqa: BLE001
        log(f"FAILED: {type(exc).__name__}: {exc}")
        (RESULTS / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        log(traceback.format_exc())
        return 1
    finally:
        log.close()


if __name__ == "__main__":
    raise SystemExit(main())
