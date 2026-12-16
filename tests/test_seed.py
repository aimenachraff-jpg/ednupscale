"""Seeding must make the RNG streams reproducible."""

from __future__ import annotations

import random

import numpy as np

from ednupscale.utils.seed import set_seed, worker_init_fn


def test_python_and_numpy_reproducible() -> None:
    set_seed(123)
    first = (random.random(), float(np.random.rand()))
    set_seed(123)
    second = (random.random(), float(np.random.rand()))
    assert first == second


def test_torch_reproducible() -> None:
    torch = __import__("torch")

    set_seed(7)
    a = torch.rand(4)
    set_seed(7)
    b = torch.rand(4)
    assert torch.equal(a, b)


def test_worker_init_fn_is_callable() -> None:
    worker_init_fn(0)  # must not raise outside a DataLoader
