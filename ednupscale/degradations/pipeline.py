"""Second-order degradation: the chain is applied twice with new parameters.

The image size never changes. A final JPEG pass is applied with probability
``degradation.final_jpeg_prob``. Everything is driven by ``configs/config.yaml``.
"""

from __future__ import annotations

import numpy as np

from ednupscale.degradations.ops import CONFIG_SECTION, OPS, _jpeg_once

Array = np.ndarray


class DegradationPipeline:
    """Seeded, config-driven, size-preserving degradation chain."""

    def __init__(self, cfg: dict, seed: int = 0) -> None:
        self.cfg = cfg
        self.rng = np.random.default_rng(int(seed))
        self.tiers = list(cfg["tiers"])
        self.last_tier: str | None = None
        weights = np.array([cfg["tiers"][tier]["weight"] for tier in self.tiers], dtype=np.float64)
        self.weights = weights / weights.sum()

    def __call__(self, img: Array, tier: str | None = None) -> Array:
        if img.ndim != 3 or img.shape[2] != 3 or img.dtype != np.uint8:
            raise ValueError(f"expected uint8 HxWx3, got {img.dtype} {img.shape}")

        name = tier if tier is not None else str(self.rng.choice(self.tiers, p=self.weights))
        if name not in self.cfg["tiers"]:
            raise ValueError(f"unknown tier: {name}")
        self.last_tier = name

        spec = self.cfg["tiers"][name]
        out = img
        for _ in range(int(spec["passes"])):
            out = self._one_pass(out, spec)

        if self.rng.random() < float(self.cfg["final_jpeg_prob"]):
            lo, hi = self.cfg["jpeg"]["quality"]
            quality = int(self.rng.integers(max(30, int(lo)), max(31, int(hi))))
            out = _jpeg_once(out, quality, ".jpg")

        if out.shape != img.shape:
            raise RuntimeError(f"degradation changed the size: {img.shape} -> {out.shape}")
        return out

    def _one_pass(self, img: Array, spec: dict) -> Array:
        probs = self.cfg["op_prob"]
        chosen = [name for name, prob in probs.items() if self.rng.random() < float(prob)]
        self.rng.shuffle(chosen)

        low, high = spec["ops_per_pass"]
        count = int(self.rng.integers(int(low), int(high) + 1))
        if not chosen:
            chosen = [str(self.rng.choice(list(probs)))]
        ops = chosen[: max(1, count)]

        guard = self.cfg.get("realism_guard", {})
        max_extremes = int(guard.get("max_simultaneous_extremes", 1))
        min_laplacian = float(guard.get("min_laplacian_after", 0.0))

        out = img
        previous = img
        extremes = 0
        scale = 1.0

        for op_name in ops:
            section = CONFIG_SECTION.get(op_name, op_name)
            previous = out
            out, severity = OPS[op_name](out, self.rng, self.cfg[section], scale)
            if severity >= 0.75:
                extremes += 1
                if extremes > max_extremes:
                    scale = 0.5  # soften everything that follows

        if min_laplacian > 0 and _laplacian(out) < min_laplacian and previous is not out:
            out = previous
        return out


def _laplacian(img: Array) -> float:
    import cv2

    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())
