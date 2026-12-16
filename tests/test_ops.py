"""Operators keep shape/dtype/range and actually change the image."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from ednupscale.degradations.ops import OPS
from ednupscale.utils.config import load_config


@pytest.fixture(scope="module")
def cfg() -> dict:
    return load_config()["degradation"]


@pytest.fixture(scope="module")
def image() -> np.ndarray:
    rng = np.random.default_rng(0)
    img = np.full((96, 96, 3), 128, np.uint8)
    cv2.rectangle(img, (10, 10), (60, 60), (200, 40, 40), -1)
    cv2.circle(img, (70, 70), 18, (20, 200, 60), -1)
    img = np.clip(img.astype(np.int16) + rng.integers(-20, 20, img.shape), 0, 255).astype(np.uint8)
    return img


def _section(name: str) -> str:
    return "banding" if name == "chroma_banding" else name


@pytest.mark.parametrize("name", sorted(OPS))
def test_op_shape_dtype_range(name: str, image: np.ndarray, cfg: dict) -> None:
    out, severity = OPS[name](image.copy(), np.random.default_rng(3), cfg[_section(name)])
    assert out.shape == image.shape
    assert out.dtype == np.uint8
    assert out.min() >= 0 and out.max() <= 255
    assert 0.0 <= severity <= 1.0


def test_blur_reduces_detail(image: np.ndarray, cfg: dict) -> None:
    out, _ = OPS["blur"](image.copy(), np.random.default_rng(5), cfg["blur"])
    before = cv2.Laplacian(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY), cv2.CV_64F).var()
    after = cv2.Laplacian(cv2.cvtColor(out, cv2.COLOR_RGB2GRAY), cv2.CV_64F).var()
    assert after < before


def test_jpeg_changes_pixels(image: np.ndarray, cfg: dict) -> None:
    out, _ = OPS["jpeg"](image.copy(), np.random.default_rng(7), cfg["jpeg"])
    assert not np.array_equal(out, image)


def test_noise_increases_variance(image: np.ndarray, cfg: dict) -> None:
    out, _ = OPS["noise"](image.copy(), np.random.default_rng(9), cfg["noise"])
    assert out.astype(np.float32).std() > image.astype(np.float32).std()


def test_banding_quantises(image: np.ndarray, cfg: dict) -> None:
    out, _ = OPS["chroma_banding"](image.copy(), np.random.default_rng(11), cfg["banding"])
    assert out.shape == image.shape
    assert not np.array_equal(out, image)


def test_vignette_darkens_corners(image: np.ndarray, cfg: dict) -> None:
    out, _ = OPS["vignette"](image.copy(), np.random.default_rng(13), cfg["vignette"])
    corners = np.concatenate([out[:8, :8].ravel(), out[:8, -8:].ravel(), out[-8:, :8].ravel(), out[-8:, -8:].ravel()])
    center = out[40:56, 40:56].ravel()
    assert corners.mean() < center.mean()


def test_size_is_never_changed(image: np.ndarray, cfg: dict) -> None:
    out, _ = OPS["resize"](image.copy(), np.random.default_rng(17), cfg["resize"])
    assert out.shape == image.shape
