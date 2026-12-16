#!/usr/bin/env python
"""Phase 0 sanity check — no GPU, no dataset, no network.

    python scripts/sanity_phase0.py
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ednupscale.utils.config import apply_profile, load_config  # noqa: E402

SECRET_PATTERNS = (
    re.compile(r"ghp_[A-Za-z0-9]{20,}"),
    re.compile(r"github_pat_[A-Za-z0-9_]{20,}"),
    re.compile(r"sk-ant-[A-Za-z0-9_-]{20,}"),
    re.compile(r"AKIA[0-9A-Z]{16}"),
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
)
SKIP_DIRS = {".git", "data", "outputs", "checkpoints", "build", "results", "__pycache__", ".pytest_cache"}
MAX_BYTES = 2 * 1024 * 1024


def check(condition: bool, label: str) -> bool:
    print(f"[{'PASS' if condition else 'FAIL'}] {label}")
    return condition


def main() -> int:
    ok = True
    config = load_config()

    profiles = sorted(config["hardware"]["profiles"])
    ok &= check(profiles == sorted(["cpu", "gpu_4_6gb", "gpu_8_12gb", "gpu_15gb_t4", "gpu_16_24gb", "gpu_24gb_plus"]),
                f"config: {len(profiles)} hardware profiles")
    for name in profiles:
        resolved = apply_profile(config, name)
        ok &= check(resolved["data"]["patch_size"] % 16 == 0, f"profile {name}: patch divisible by 16")

    for rel in ("ednupscale", "configs", "kaggle", "tests", "vault", "scripts", "data"):
        ok &= check((ROOT / rel).is_dir(), f"layout: {rel}/")

    notes = {path.stem for path in (ROOT / "vault").glob("*.md")}
    ok &= check(len(notes) >= 8, f"vault: {len(notes)} notes")
    link_re = re.compile(r"\[\[([^\]|#]+)")
    broken = [
        f"{note.name}->{target}"
        for note in (ROOT / "vault").glob("*.md")
        for target in link_re.findall(note.read_text(encoding="utf-8"))
        if target.strip().split("/")[-1] not in notes
    ]
    ok &= check(not broken, f"vault: wikilinks resolve ({broken})" if broken else "vault: wikilinks resolve")

    secrets: list[str] = []
    big: list[str] = []
    for path in ROOT.rglob("*"):
        if not path.is_file() or any(part in SKIP_DIRS for part in path.relative_to(ROOT).parts):
            continue
        size = path.stat().st_size
        if size > MAX_BYTES:
            big.append(f"{path.relative_to(ROOT)} ({size / 1024**2:.1f} MiB)")
            continue
        if path.suffix.lower() in {".md", ".py", ".yaml", ".yml", ".txt", ".json", ".ipynb", ".ini"}:
            text = path.read_text(encoding="utf-8", errors="ignore")
            secrets += [f"{path.relative_to(ROOT)}:{pattern}" for pattern in SECRET_PATTERNS if pattern.search(text)]
    ok &= check(not secrets, f"no secret patterns ({secrets})" if secrets else "no secret patterns")
    ok &= check(not big, f"no file over 2 MiB ({big})" if big else "no file over 2 MiB")

    ok &= check((ROOT / "kaggle" / "run.ipynb").is_file(), "kaggle: run.ipynb present")
    ok &= check((ROOT / "pyproject.toml").is_file(), "package: pyproject.toml present")
    ok &= check((ROOT / "LICENSE").is_file(), "package: LICENSE present")
    print("\nphase 0 sanity:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
