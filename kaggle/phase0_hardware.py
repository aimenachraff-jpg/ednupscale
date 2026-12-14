#!/usr/bin/env python
"""Phase 0 hardware report — read-only, prints to stdout, writes nothing.

Run on Kaggle:
    python /kaggle/working/ednupscale/kaggle/phase0_hardware.py

Paste the whole output back. It contains no secrets.
"""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path
from typing import Any


def _run(cmd: list[str], timeout: int = 15) -> str:
    """Run a command and return stdout, or an error marker. Never raises."""
    try:
        result = subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout, check=False
        )
        out = (result.stdout or "").strip()
        return out if out else (result.stderr or "").strip()
    except Exception as exc:  # noqa: BLE001 - report, never crash the phase
        return f"<failed: {exc}>"


def gpu_report() -> list[dict[str, Any]]:
    """One entry per GPU, preferring torch but keeping nvidia-smi raw output."""
    gpus: list[dict[str, Any]] = []
    try:
        import torch
    except ImportError:
        return gpus

    if not torch.cuda.is_available():
        return gpus

    for index in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(index)
        free, total = torch.cuda.mem_get_info(index)
        gpus.append(
            {
                "index": index,
                "name": props.name,
                "vram_total_gib": round(total / 1024**3, 2),
                "vram_free_gib": round(free / 1024**3, 2),
                "compute_capability": f"{props.major}.{props.minor}",
                "sm_count": props.multi_processor_count,
                "torch_total_gib": round(props.total_memory / 1024**3, 2),
            }
        )
    return gpus


def ram_report() -> dict[str, float]:
    """Total/available RAM in GiB using psutil when present, /proc otherwise."""
    try:
        import psutil

        mem = psutil.virtual_memory()
        return {
            "total_gib": round(mem.total / 1024**3, 2),
            "available_gib": round(mem.available / 1024**3, 2),
        }
    except Exception:  # noqa: BLE001
        pass

    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as handle:
            values = {}
            for line in handle:
                key, _, rest = line.partition(":")
                values[key.strip()] = int(rest.split()[0])  # kB
        return {
            "total_gib": round(values["MemTotal"] / 1024**2, 2),
            "available_gib": round(values["MemAvailable"] / 1024**2, 2),
        }
    except Exception:  # noqa: BLE001
        return {"total_gib": 0.0, "available_gib": 0.0}


def cpu_report() -> dict[str, Any]:
    """Logical/physical cores and the CPU model string."""
    logical = os.cpu_count() or 0
    physical = 0
    try:
        import psutil

        physical = psutil.cpu_count(logical=False) or 0
    except Exception:  # noqa: BLE001
        pass

    model = platform.processor() or "unknown"
    try:
        with open("/proc/cpuinfo", "r", encoding="utf-8") as handle:
            for line in handle:
                if line.lower().startswith("model name"):
                    model = line.split(":", 1)[1].strip()
                    break
    except Exception:  # noqa: BLE001
        pass

    return {"logical": logical, "physical": physical, "model": model}


def disk_report() -> dict[str, dict[str, float]]:
    """Disk usage for the Kaggle mount points, in GiB."""
    report: dict[str, dict[str, float]] = {}
    for label, path in (
        ("working", "/kaggle/working"),
        ("temp", "/kaggle/temp"),
        ("input", "/kaggle/input"),
        ("root", "/"),
    ):
        try:
            usage = shutil.disk_usage(path)
            report[label] = {
                "path": path,
                "total_gib": round(usage.total / 1024**3, 2),
                "used_gib": round(usage.used / 1024**3, 2),
                "free_gib": round(usage.free / 1024**3, 2),
            }
        except Exception:  # noqa: BLE001
            report[label] = {"path": path, "total_gib": 0.0, "used_gib": 0.0, "free_gib": 0.0}
    return report


def internet_ok() -> bool:
    """A 5 s HEAD to GitHub; no payload is downloaded or stored."""
    try:
        request = urllib.request.Request("https://github.com", method="HEAD")
        with urllib.request.urlopen(request, timeout=5) as response:
            return 200 <= response.status < 400
    except Exception:  # noqa: BLE001
        return False


def suggest_profile(gpus: list[dict[str, Any]]) -> str:
    """Map the largest GPU to a config profile (conservative on the edges)."""
    if not gpus:
        return "cpu"
    vram = max(gpu["vram_total_gib"] for gpu in gpus)
    if vram < 8:
        return "gpu_4_6gb"
    if vram < 16:
        return "gpu_8_12gb"
    if vram < 24:
        return "gpu_16_24gb"
    return "gpu_24gb_plus"


def main(out_path: str | None = None) -> int:
    try:
        import torch

        torch_version = torch.__version__
        cuda_version = torch.version.cuda
        cudnn_version = torch.backends.cudnn.version()
    except ImportError:
        torch_version, cuda_version, cudnn_version = "not installed", None, None

    gpus = gpu_report()
    report: dict[str, Any] = {
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "torch": torch_version,
        "cuda_toolkit": cuda_version,
        "cudnn": cudnn_version,
        "cuda_available": bool(gpus),
        "gpu_count": len(gpus),
        "gpus": gpus,
        "cpu": cpu_report(),
        "ram": ram_report(),
        "disk": disk_report(),
        "internet": internet_ok(),
        "nvidia_smi_list": _run(["nvidia-smi", "-L"]),
        "nvidia_smi_driver": _run(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
             "--format=csv,noheader"]
        ),
    }
    report["suggested_profile"] = suggest_profile(gpus)
    report["total_vram_gib"] = round(
        sum(gpu["vram_total_gib"] for gpu in gpus), 2
    )

    print("=" * 68)
    print("ednupscale / Phase 0 hardware report")
    print("=" * 68)
    print(f"platform      : {report['platform']}")
    print(f"python        : {report['python']}")
    print(f"torch         : {report['torch']}  (cuda {report['cuda_toolkit']}, cudnn {report['cudnn']})")
    print(f"cuda available: {report['cuda_available']}  ({report['gpu_count']} GPU(s))")
    for gpu in gpus:
        print(
            f"  gpu{gpu['index']}        : {gpu['name']} | {gpu['vram_total_gib']} GiB "
            f"| sm_{gpu['compute_capability'].replace('.', '')} | {gpu['sm_count']} SMs "
            f"| free {gpu['vram_free_gib']} GiB"
        )
    if not gpus:
        print("  gpu         : none visible to torch")
    print(f"nvidia-smi -L : {report['nvidia_smi_list'].replace(chr(10), ' | ')}")
    print(f"cpu           : {report['cpu']['physical']} physical / {report['cpu']['logical']} logical")
    print(f"cpu model     : {report['cpu']['model']}")
    print(f"ram           : {report['ram']['total_gib']} GiB total, {report['ram']['available_gib']} GiB free")
    for label, usage in report["disk"].items():
        print(
            f"disk {label:<8}: {usage['total_gib']} GiB total, "
            f"{usage['free_gib']} GiB free ({usage['path']})"
        )
    print(f"internet      : {report['internet']}")
    print(f"total vram    : {report['total_vram_gib']} GiB")
    print(f"suggested     : hardware.profile = {report['suggested_profile']}")
    print()
    print("--- JSON (copy from here to the next marker) ---")
    print(json.dumps(report, indent=2))
    print("--- end JSON ---")

    if out_path:
        target = Path(out_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"wrote: {target}")
    return 0


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Phase 0 hardware report")
    parser.add_argument("--out", default=None, help="optional JSON output path")
    args = parser.parse_args()
    raise SystemExit(main(args.out))
