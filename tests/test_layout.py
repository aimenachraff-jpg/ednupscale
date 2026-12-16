"""Repo skeleton and ignore rules."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_expected_directories_exist() -> None:
    for name in ("ednupscale", "configs", "kaggle", "tests", "vault", "scripts", "data"):
        assert (ROOT / name).is_dir(), f"missing directory: {name}"


def test_phase0_files_exist() -> None:
    for name in ("README.md", "requirements.txt", ".gitignore", "pytest.ini", "pyproject.toml", "LICENSE"):
        assert (ROOT / name).is_file(), f"missing file: {name}"


def test_gitignore_covers_heavy_artifacts() -> None:
    rules = (ROOT / ".gitignore").read_text(encoding="utf-8")
    for pattern in ("data/*", "checkpoints/", "outputs/", "*.pth", "*.pt", ".env"):
        assert pattern in rules, f".gitignore missing {pattern}"


def test_no_dataset_files_in_repo() -> None:
    heavy = {".png", ".jpg", ".jpeg", ".webp", ".pth", ".pt", ".ckpt"}
    ignored = {"data", "outputs", "checkpoints", "build", "__pycache__", ".pytest_cache"}
    # Small, hand-made documentation assets (README banner and method diagram) are
    # allowed; they are not dataset or checkpoint files.
    doc_assets = ("docs", "assets")
    offenders = [
        path
        for path in ROOT.rglob("*")
        if path.is_file()
        and path.suffix.lower() in heavy
        and ".git" not in path.parts
        and not ignored & set(path.relative_to(ROOT).parts)
        and path.relative_to(ROOT).parts[:2] != doc_assets
        and not any(part.startswith("test_out") for part in path.relative_to(ROOT).parts)
        and "test_images" not in path.relative_to(ROOT).parts
    ]
    assert not offenders, f"unexpected binary files: {offenders}"
