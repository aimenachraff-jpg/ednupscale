"""Config loading, validation and hardware-profile resolution.

Every hyperparameter lives in ``configs/config.yaml``. A hardware profile may
override only the four runtime keys listed in ``_PROFILE_KEYS``, so model,
loss and evaluation settings stay identical across GPUs.
"""

from __future__ import annotations

import copy
import os
import sys
import sysconfig
from pathlib import Path
from typing import Any, Mapping, MutableMapping

import yaml

PACKAGE_ROOT = Path(__file__).resolve().parents[2]


def _find_default_config() -> Path:
    """Locate the single-source config in a checkout or an installed wheel."""
    candidates = [
        PACKAGE_ROOT / "configs" / "config.yaml",
        Path(sysconfig.get_path("data")) / "share" / "ednupscale" / "config.yaml",
        Path(sys.prefix) / "share" / "ednupscale" / "config.yaml",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return candidates[0]


DEFAULT_CONFIG_PATH = _find_default_config()

# Keys a hardware profile is allowed to override: (section, key).
_PROFILE_KEYS: tuple[tuple[str, str], ...] = (
    ("data", "patch_size"),
    ("train", "batch_size"),
    ("train", "amp"),
    ("train", "num_workers"),
)

# Dotted paths that must exist, with the type they must have.
_REQUIRED: dict[str, type | tuple[type, ...]] = {
    "project.seed": int,
    "project.val_seed": int,
    "paths.data_root": str,
    "paths.clean_dir": str,
    "paths.splits_dir": str,
    "paths.checkpoint_dir": str,
    "paths.output_dir": str,
    "hardware.profile": str,
    "hardware.profiles": dict,
    "data.patch_size": int,
    "data.val_fraction": float,
    "data.min_short_side": int,
    "degradation.tiers": dict,
    "degradation.op_prob": dict,
    "models": dict,
    "train.lr": (int, float),
    "train.batch_size": int,
    "train.epochs": int,
    "eval.metrics": list,
    "inference.tile_size": int,
}

_MISSING = object()


class ConfigError(ValueError):
    """Raised when the config file is structurally invalid."""


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load the YAML config as a plain dict (no profile applied).

    A few path keys can be overridden by environment variables so one image of
    the code can be pointed at a different corpus without editing the file
    (used by the Kaggle runner, which discovers the mounted dataset at runtime).
    """
    explicit = path if path is not None else os.environ.get("EDN_CONFIG")
    config_path = Path(explicit) if explicit is not None else DEFAULT_CONFIG_PATH
    if not config_path.is_file():
        raise ConfigError(f"config not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ConfigError(f"config root must be a mapping, got {type(data).__name__}")
    return apply_env_overrides(data)


_ENV_PATHS: dict[str, str] = {
    "EDN_CLEAN_DIR": "paths.clean_dir",
    "EDN_DATA_ROOT": "paths.data_root",
    "EDN_METADATA_CSV": "paths.metadata_csv",
    "EDN_SPLITS_DIR": "paths.splits_dir",
    "EDN_CHECKPOINT_DIR": "paths.checkpoint_dir",
    "EDN_OUTPUT_DIR": "paths.output_dir",
    "EDN_LOG_DIR": "paths.log_dir",
    "EDN_REAL_DIR": "paths.real_test_dir",
}


def apply_env_overrides(config: Mapping[str, Any]) -> dict[str, Any]:
    """Apply ``EDN_*`` environment path overrides; no-op when none are set."""
    resolved = copy.deepcopy(dict(config))
    for variable, dotted in _ENV_PATHS.items():
        value = os.environ.get(variable)
        if value:
            section, key = dotted.split(".")
            resolved.setdefault(section, {})[key] = value
    return resolved


def get(config: Mapping[str, Any], dotted: str, default: Any = _MISSING) -> Any:
    """Read a nested key with ``"a.b.c"`` syntax."""
    node: Any = config
    for part in dotted.split("."):
        if not isinstance(node, Mapping) or part not in node:
            if default is _MISSING:
                raise KeyError(f"missing config key: {dotted}")
            return default
        node = node[part]
    return node


def apply_profile(
    config: Mapping[str, Any], profile: str | None = None
) -> dict[str, Any]:
    """Return a deep copy with the hardware profile merged in.

    The source config is never mutated, so tests and experiments can build
    several resolved configs from one file.
    """
    resolved = copy.deepcopy(dict(config))
    profiles = get(resolved, "hardware.profiles")
    name = profile or get(resolved, "hardware.profile")

    if name not in profiles:
        available = ", ".join(sorted(profiles))
        raise ConfigError(f"unknown hardware profile '{name}' (available: {available})")

    values = profiles[name]
    for section, key in _PROFILE_KEYS:
        if key in values:
            resolved.setdefault(section, {})[key] = values[key]

    resolved["hardware"]["resolved_profile"] = name
    validate_config(resolved)
    return resolved


def apply_path_root(config: Mapping[str, Any], root: str | Path) -> dict[str, Any]:
    """Rewrite the mutable paths under ``root`` (local smoke runs, tests)."""
    resolved = copy.deepcopy(dict(config))
    base = Path(root)
    resolved.setdefault("paths", {}).update(
        {
            "repo_root": str(base),
            "data_root": str(base / "data"),
            "clean_dir": str(base / "data" / "clean"),
            "metadata_csv": str(base / "data" / "metadata.csv"),
            "splits_dir": str(base / "data" / "splits"),
            "checkpoint_dir": str(base / "checkpoints"),
            "output_dir": str(base / "outputs"),
            "log_dir": str(base / "outputs" / "logs"),
        }
    )
    return resolved


def validate_config(config: Mapping[str, Any]) -> None:
    """Fail fast on structural mistakes; keep checks cheap and explicit."""
    for dotted, expected in _REQUIRED.items():
        try:
            value = get(config, dotted)
        except KeyError as exc:
            raise ConfigError(str(exc)) from None
        if not isinstance(value, expected):
            raise ConfigError(
                f"{dotted} must be {expected}, got {type(value).__name__}"
            )

    patch = get(config, "data.patch_size")
    if patch <= 0 or patch % 16 != 0:
        raise ConfigError(f"data.patch_size must be a positive multiple of 16, got {patch}")

    fraction = float(get(config, "data.val_fraction"))
    if not 0.0 < fraction < 1.0:
        raise ConfigError(f"data.val_fraction must be in (0, 1), got {fraction}")

    tiers: MutableMapping[str, Any] = get(config, "degradation.tiers")
    if not tiers:
        raise ConfigError("degradation.tiers is empty")
    weights = [float(spec["weight"]) for spec in tiers.values()]
    if abs(sum(weights) - 1.0) > 1e-6:
        raise ConfigError(f"degradation tier weights must sum to 1.0, got {sum(weights)}")
    for name, spec in tiers.items():
        low, high = spec["ops_per_pass"]
        if not 1 <= low <= high:
            raise ConfigError(f"tier '{name}' has invalid ops_per_pass: {spec['ops_per_pass']}")

    for op, prob in get(config, "degradation.op_prob").items():
        if not 0.0 <= float(prob) <= 1.0:
            raise ConfigError(f"degradation.op_prob.{op} must be in [0, 1], got {prob}")

    if float(get(config, "train.lr")) <= 0:
        raise ConfigError("train.lr must be positive")
    if int(get(config, "train.batch_size")) <= 0:
        raise ConfigError("train.batch_size must be positive")
    if int(get(config, "inference.tile_size")) <= 0:
        raise ConfigError("inference.tile_size must be positive")
