"""Deterministic seeding for python, numpy and torch.

Torch is imported lazily so config-only tests stay fast and work on a machine
without a GPU build.
"""

from __future__ import annotations

import os
import random

import numpy as np


def set_seed(seed: int, deterministic: bool = False) -> None:
    """Seed every RNG the pipeline uses.

    ``deterministic=True`` also disables cuDNN autotuning, which makes runs
    reproducible at a small speed cost. Default is fast-but-close.
    """
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

    try:
        import torch
    except ImportError:  # pragma: no cover - torch is present on Kaggle
        return

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if deterministic:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except (AttributeError, TypeError):
            pass


def worker_init_fn(worker_id: int) -> None:
    """Give every DataLoader worker its own reproducible seed."""
    try:
        import torch
    except ImportError:  # pragma: no cover
        return

    base = torch.initial_seed() % (2**32)
    seed = (base + int(worker_id)) % (2**32)
    np.random.seed(seed)
    random.seed(seed)

    # One OpenCV thread per worker: 3 workers on a 4-vCPU Kaggle box otherwise
    # oversubscribe and the degradation chain gets slower, not faster.
    try:
        import cv2

        cv2.setNumThreads(1)
    except ImportError:  # pragma: no cover
        pass
