"""ednupscale — blind image restoration with second-order synthetic degradation.

The public API is imported lazily so ``import ednupscale`` stays lightweight
(config-only scripts do not need to import torch/cv2).
"""

from __future__ import annotations

import importlib
from typing import Any

from ednupscale._version import __version__

_EXPORTS: dict[str, tuple[str, str]] = {
    "ConfigError": ("ednupscale.utils.config", "ConfigError"),
    "apply_env_overrides": ("ednupscale.utils.config", "apply_env_overrides"),
    "apply_path_root": ("ednupscale.utils.config", "apply_path_root"),
    "apply_profile": ("ednupscale.utils.config", "apply_profile"),
    "build_model": ("ednupscale.models.build", "build_model"),
    "count_params": ("ednupscale.models.build", "count_params"),
    "enhance_image": ("ednupscale.inference.tiled", "enhance_image"),
    "get": ("ednupscale.utils.config", "get"),
    "load_config": ("ednupscale.utils.config", "load_config"),
    "load_model": ("ednupscale.metrics.evaluate", "load_model"),
    "restore_images": ("ednupscale.enhance", "restore_images"),
    "set_seed": ("ednupscale.utils.seed", "set_seed"),
    "validate_config": ("ednupscale.utils.config", "validate_config"),
    "worker_init_fn": ("ednupscale.utils.seed", "worker_init_fn"),
}

__all__ = ["__version__", *_EXPORTS]


def __getattr__(name: str) -> Any:
    if name not in _EXPORTS:
        raise AttributeError(f"module 'ednupscale' has no attribute {name!r}")
    module_name, attribute = _EXPORTS[name]
    value = getattr(importlib.import_module(module_name), attribute)
    globals()[name] = value
    return value
