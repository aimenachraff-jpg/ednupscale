"""Packaging surface: version, lazy public API, bundled config and CLI parser."""

from __future__ import annotations

import ednupscale
from ednupscale import cli
from ednupscale.utils.config import DEFAULT_CONFIG_PATH


def test_package_version_and_public_api() -> None:
    assert isinstance(ednupscale.__version__, str) and ednupscale.__version__
    for name in ("load_config", "apply_profile", "build_model", "enhance_image", "load_model", "restore_images"):
        assert name in ednupscale.__all__
        assert callable(getattr(ednupscale, name))


def test_default_config_resolves() -> None:
    assert DEFAULT_CONFIG_PATH.is_file()
    assert ednupscale.load_config()["project"]["name"] == "ednupscale"


def test_cli_parser_defaults() -> None:
    args = cli.build_parser().parse_args(["--input", "in.jpg", "--output", "out"])
    assert args.model == "A_unet"
    assert args.fp32 is False
    assert args.input == "in.jpg"
