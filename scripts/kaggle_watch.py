"""Watch Kaggle kernels, fetch their outputs when they finish.

Also doubles as the queue-aware pusher: Kaggle allows 2 concurrent batch GPU
sessions per account and the CLI has no cancel, so a stale queued kernel can
block a fix. `--no-push` watches kernels that are already queued.

    python scripts/kaggle_watch.py --model A_unet --hours 6
    python scripts/kaggle_watch.py --no-push --model A_unet --extra-slug ednupscale-train-b-swinir
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OWNER = "aymencharafedn"
STATUS = re.compile(r'status "([^"]+)"')
DONE = ("COMPLETE", "ERROR", "CANCEL")
DEFAULT_SLUGS = {"A_unet": "ednupscale-train-a-unet", "B_swinir": "ednupscale-train-b-swinir"}


def kaggle(args: list[str], timeout: int = 600) -> subprocess.CompletedProcess:
    return subprocess.run(["kaggle", *args], capture_output=True, text=True, timeout=timeout)


def status(slug: str) -> str:
    result = kaggle(["kernels", "status", f"{OWNER}/{slug}"], timeout=180)
    match = STATUS.search((result.stdout or "") + (result.stderr or ""))
    return match.group(1).replace("KernelWorkerStatus.", "") if match else "UNKNOWN"


def stamp(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def push(model: str, hours: float) -> bool:
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "kaggle_push.py"), "--model", model,
         "--hours", str(hours), "--no-code"],
        capture_output=True, text=True, timeout=1800,
    )
    output = (result.stdout or "") + (result.stderr or "")
    if "Maximum batch GPU session count" in output:
        return False
    if result.returncode != 0:
        stamp("push failed:")
        print(output[-1200:], flush=True)
        return False
    line = [item for item in output.splitlines() if item.startswith("pushed:")]
    stamp(line[0] if line else "pushed")
    return True


def fetch(slug: str, folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    result = kaggle(["kernels", "output", f"{OWNER}/{slug}", "-p", str(folder)], timeout=1800)
    if result.returncode != 0:
        stamp(f"{slug}: output fetch failed: {((result.stdout or '') + (result.stderr or ''))[-300:]}")
        return
    files = [path for path in folder.rglob("*") if path.is_file()]
    total = sum(path.stat().st_size for path in files) / 1024**2
    stamp(f"{slug}: downloaded {len(files)} files ({total:.1f} MiB) -> {folder}")
    for name in ("results/summary.json", "results/error.txt", "results/run.log"):
        if (folder / name).is_file():
            stamp(f"{slug}: {name} present")


def main() -> int:
    parser = argparse.ArgumentParser(description="Queue-aware Kaggle watcher")
    parser.add_argument("--model", default="A_unet")
    parser.add_argument("--hours", type=float, default=6.0)
    parser.add_argument("--slug", default=None)
    parser.add_argument("--extra-slug", action="append", default=[])
    parser.add_argument("--out", default=None)
    parser.add_argument("--poll", type=int, default=120)
    parser.add_argument("--max-hours", type=float, default=11.0)
    parser.add_argument("--no-push", action="store_true", help="watch an already-pushed kernel")
    args = parser.parse_args()

    primary = args.slug or DEFAULT_SLUGS.get(args.model, args.model)
    targets: list[tuple[str, Path]] = [(primary, Path(args.out or ROOT / "outputs" / f"kaggle_{primary}"))]
    for slug in args.extra_slug:
        targets.append((slug, ROOT / "outputs" / f"kaggle_{slug}"))

    deadline = time.time() + args.max_hours * 3600
    stamped: dict[str, str] = {}
    pushed = bool(args.no_push)

    while not pushed and time.time() < deadline:
        pushed = push(args.model, args.hours)
        if not pushed:
            time.sleep(args.poll)
    if not pushed:
        stamp("gave up waiting for a session slot")
        return 2

    pending = dict(targets)
    while pending and time.time() < deadline:
        for slug in list(pending):
            value = status(slug)
            if stamped.get(slug) != value:
                stamp(f"{slug}: {value}")
                stamped[slug] = value
            if value in DONE:
                fetch(slug, pending.pop(slug))
        if pending:
            time.sleep(args.poll)

    stamp("done" if not pending else "timed out with kernels still pending")
    return 0 if not pending else 3


if __name__ == "__main__":
    sys.exit(main())