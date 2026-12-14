"""Vault notes exist and every wikilink resolves."""

from __future__ import annotations

import re
from pathlib import Path

VAULT = Path(__file__).resolve().parents[1] / "vault"
LINK = re.compile(r"\[\[([^\]|#]+)")

REQUIRED = {
    "PROJECT",
    "DECISIONS",
    "HARDWARE",
    "PHASES",
    "EXPERIMENTS",
    "PROBLEMS",
    "DATASET",
    "PUBLISHING",
    "Index",
}


def test_required_notes_exist() -> None:
    present = {path.stem for path in VAULT.glob("*.md")}
    assert REQUIRED <= present, f"missing notes: {REQUIRED - present}"


def test_wikilinks_resolve() -> None:
    present = {path.stem for path in VAULT.glob("*.md")}
    broken: list[str] = []
    for note in VAULT.glob("*.md"):
        for target in LINK.findall(note.read_text(encoding="utf-8")):
            name = target.strip().split("/")[-1]
            if name not in present:
                broken.append(f"{note.name} -> {target}")
    assert not broken, f"broken wikilinks: {broken}"


def test_no_secrets_in_vault() -> None:
    patterns = ("ghp_", "github_pat_", "sk-ant-", "AKIA", "-----BEGIN")
    for note in VAULT.glob("*.md"):
        text = note.read_text(encoding="utf-8")
        for pattern in patterns:
            assert pattern not in text, f"{note.name} contains '{pattern}'"
