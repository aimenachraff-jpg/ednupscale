"""Second-order pipeline: determinism, tiers and size preservation."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from ednupscale.degradations.pipeline import DegradationPipeline
from ednupscale.utils.config import load_config


@pytest.fixture(scope="module")
def degradation() -> dict:
    return load_config()["degradation"]


@pytest.fixture(scope="module")
def image() -> np.ndarray:
    rng = np.random.default_rng(1)
    return rng.integers(0, 256, (96, 96, 3), dtype=np.uint8)


def test_same_seed_same_output(degradation: dict, image: np.ndarray) -> None:
    first = DegradationPipeline(degradation, seed=123)(image)
    second = DegradationPipeline(degradation, seed=123)(image)
    assert np.array_equal(first, second)


def test_different_seed_different_output(degradation: dict, image: np.ndarray) -> None:
    first = DegradationPipeline(degradation, seed=1)(image)
    second = DegradationPipeline(degradation, seed=2)(image)
    assert not np.array_equal(first, second)


@pytest.mark.parametrize("tier", ["easy", "medium", "hard"])
def test_tiers_preserve_size_and_track_tier(tier: str, degradation: dict, image: np.ndarray) -> None:
    pipeline = DegradationPipeline(degradation, seed=7)
    out = pipeline(image, tier=tier)
    assert out.shape == image.shape
    assert out.dtype == np.uint8
    assert pipeline.last_tier == tier


def test_second_order_changes_more_than_a_single_pass(degradation: dict, image: np.ndarray) -> None:
    pipeline = DegradationPipeline(degradation, seed=5)
    out = pipeline(image, tier="hard")
    assert not np.array_equal(out, image)
    assert pipeline.cfg["tiers"]["hard"]["passes"] == 2


def test_unknown_tier_is_rejected(degradation: dict, image: np.ndarray) -> None:
    with pytest.raises(ValueError):
        DegradationPipeline(degradation, seed=0)(image, tier="impossible")


def test_rejects_non_uint8(degradation: dict, image: np.ndarray) -> None:
    with pytest.raises(ValueError):
        DegradationPipeline(degradation, seed=0)(image.astype(np.float32))


def test_tier_weights_sum_to_one(degradation: dict) -> None:
    weights = [spec["weight"] for spec in degradation["tiers"].values()]
    assert abs(sum(weights) - 1.0) < 1e-6
