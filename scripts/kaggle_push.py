"""Package the repo as a private Kaggle code dataset and push a training kernel.

    python scripts/kaggle_push.py --model A_unet --hours 6
    python scripts/kaggle_push.py --model B_swinir --hours 6 --per-category 375

Why a code dataset: the GitHub repo is private, so a Kaggle kernel cannot clone
it anonymously. The zip is attached read-only and unpacked to /kaggle/working.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build" / "kaggle"
CODE_ID = "aymencharafedn/ednupscale-code"
MIRROR_ID = "innominate817/pexels-110k-768p-min-jpg"
INCLUDE = [
    "ednupscale",
    "configs",
    "kaggle",
    "scripts",
    "tests",
    "enhance.py",
    "requirements.txt",
    "pyproject.toml",
    "LICENSE",
    "MANIFEST.in",
    "pytest.ini",
    "README.md",
]
SKIP_DIRS = {"__pycache__", ".pytest_cache", ".mypy_cache"}


def kaggle(args: list[str], timeout: int = 900) -> subprocess.CompletedProcess:
    print(f"$ kaggle {' '.join(args)}")
    result = subprocess.run(["kaggle", *args], capture_output=True, text=True, timeout=timeout)
    output = (result.stdout or "") + (result.stderr or "")
    print("\n".join(line for line in output.splitlines() if "RequestsDependencyWarning" not in line)[-4000:])
    return result


def iter_files() -> list[Path]:
    files: list[Path] = []
    for entry in INCLUDE:
        path = ROOT / entry
        if path.is_file():
            files.append(path)
        elif path.is_dir():
            files.extend(
                item
                for item in path.rglob("*")
                if item.is_file() and not SKIP_DIRS & set(item.parts) and item.suffix != ".pyc"
            )
    return sorted(files)


def stage_code() -> Path:
    folder = BUILD / "code_dataset"
    if folder.exists():
        import shutil

        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    for path in iter_files():
        target = folder / path.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(path.read_bytes())
    metadata = {
        "title": "ednupscale code",
        "id": CODE_ID,
        "licenses": [{"name": "MIT"}],
    }
    (folder / "dataset-metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"code: {len(iter_files())} files staged as a tree")
    return folder


def dataset_exists() -> bool:
    result = kaggle(["datasets", "list", "-m", "--csv"], timeout=300)
    return CODE_ID in (result.stdout or "")


def wait_ready(attempts: int = 40) -> None:
    for _ in range(attempts):
        result = kaggle(["datasets", "status", CODE_ID], timeout=300)
        text = ((result.stdout or "") + (result.stderr or "")).lower()
        if "ready" in text or "ok" in text:
            return
        time.sleep(15)
    print("warning: dataset status not confirmed ready; pushing anyway")


def publish_code(folder: Path, message: str) -> None:
    if dataset_exists():
        result = kaggle(["datasets", "version", "-p", str(folder), "-m", message, "-r", "zip"])
    else:
        result = kaggle(["datasets", "create", "-p", str(folder), "-r", "zip"])
    if result.returncode != 0 and "already exists" in ((result.stdout or "") + (result.stderr or "")).lower():
        kaggle(["datasets", "version", "-p", str(folder), "-m", message, "-r", "zip"])
    wait_ready()


def stage_kernel(
    model: str, hours: float, per_category: int, eval_limit: int, slug: str, pool: str, kernel_type: str = "script"
) -> Path:
    folder = BUILD / f"kernel_{slug}"
    folder.mkdir(parents=True, exist_ok=True)
    source = (ROOT / "kaggle" / "run_experiment.py").read_text(encoding="utf-8")
    injected = (
        "import os as _os\n"
        f'_os.environ.setdefault("EDN_MODEL", "{model}")\n'
        f'_os.environ.setdefault("EDN_HOURS", "{hours}")\n'
        f'_os.environ.setdefault("EDN_POOL", "{pool}")\n'
        f'_os.environ.setdefault("EDN_PER_CATEGORY", "{per_category}")\n'
        f'_os.environ.setdefault("EDN_EVAL_LIMIT", "{eval_limit}")\n'
    )
    marker = 'if __name__ == "__main__":'
    index = source.rfind(marker)
    if index < 0:
        raise SystemExit("run_experiment.py has no __main__ block")
    body = source[:index] + injected

    if kernel_type == "notebook":
        code_file = f"{slug}.ipynb"
        cell_source = [line + "\n" for line in (body + 'print("exit code", main())').split("\n")]
        cell_source[-1] = cell_source[-1].rstrip("\n")
        notebook = {
            "cells": [
                {
                    "cell_type": "code",
                    "execution_count": None,
                    "id": "runner",
                    "metadata": {},
                    "outputs": [],
                    "source": cell_source,
                }
            ],
            "metadata": {
                "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                "language_info": {"name": "python", "version": "3.13"},
            },
            "nbformat": 4,
            "nbformat_minor": 5,
        }
        (folder / code_file).write_text(json.dumps(notebook, indent=1), encoding="utf-8")
    else:
        code_file = "kernel.py"
        (folder / code_file).write_text(source[:index] + injected + source[index:], encoding="utf-8")

    metadata = {
        "id": f"aymencharafedn/{slug}",
        "title": f"ednupscale train {model}"
        + (" nb" if kernel_type == "notebook" else ""),
        "code_file": code_file,
        "language": "python",
        "kernel_type": kernel_type,
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
        "dataset_sources": [CODE_ID, MIRROR_ID],
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }
    (folder / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return folder


def main() -> int:
    parser = argparse.ArgumentParser(description="Push the training kernel to Kaggle")
    parser.add_argument("--model", default="A_unet", choices=["A_unet", "B_swinir"])
    parser.add_argument("--hours", type=float, default=6.0)
    parser.add_argument("--pool", default="local", choices=["local", "all", "per_category"])
    parser.add_argument("--per-category", type=int, default=0, help="0 = use data.local_pool_per_category")
    parser.add_argument("--eval-limit", type=int, default=100)
    parser.add_argument("--slug", default=None)
    parser.add_argument("--kernel-type", default="script", choices=["script", "notebook"])
    parser.add_argument("--message", default=None)
    parser.add_argument("--dry-run", action="store_true", help="stage locally, do not upload")
    parser.add_argument("--no-code", action="store_true", help="reuse the current code dataset version")
    args = parser.parse_args()

    slug = args.slug or (
        ("ednupscale-train-a-unet" if args.model == "A_unet" else "ednupscale-train-b-swinir")
        + ("-nb" if args.kernel_type == "notebook" else "")
    )
    if args.no_code:
        code_folder = BUILD / "code_dataset"
        if not (code_folder / "dataset-metadata.json").is_file():
            raise SystemExit("--no-code needs a previous staging; run without it once")
        print("code dataset: reused (--no-code)")
    else:
        code_folder = stage_code()
    if args.dry_run:
        kernel_folder = stage_kernel(
            args.model, args.hours, args.per_category, args.eval_limit, slug, args.pool, args.kernel_type
        )
        print(f"dry run: code at {code_folder}, kernel at {kernel_folder}")
        return 0
    if not args.no_code:
        publish_code(code_folder, args.message or f"code update for {slug}")

    kernel_folder = stage_kernel(
        args.model, args.hours, args.per_category, args.eval_limit, slug, args.pool, args.kernel_type
    )
    result = kaggle(["kernels", "push", "-p", str(kernel_folder), "-t", str(int(args.hours * 3600 + 3600))])
    if result.returncode != 0:
        return result.returncode
    print(f"pushed: https://www.kaggle.com/code/aymencharafedn/{slug}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
