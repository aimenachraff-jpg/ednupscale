"""Classical baseline: non-local-means denoise + unsharp mask (OpenCV only)."""

from __future__ import annotations

import cv2
import numpy as np


def nlm_unsharp(image_rgb: np.ndarray) -> np.ndarray:
    """Deterministic baseline; operates on uint8 RGB and returns the same size."""
    denoised = cv2.fastNlMeansDenoisingColored(image_rgb, None, 5, 5, 7, 21)
    blurred = cv2.GaussianBlur(denoised, (0, 0), 1.2)
    sharpened = cv2.addWeighted(denoised, 1.5, blurred, -0.5, 0.0)
    return np.clip(sharpened, 0, 255).astype(np.uint8)
