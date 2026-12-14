"""Classical degradation operators on uint8 HxWx3 RGB arrays.

Each operator returns ``(image, severity)`` with severity in [0, 1]. Severity
only feeds the realism guard; it is not a quality score.
"""

from __future__ import annotations

import cv2
import numpy as np

Array = np.ndarray


def _u8(img: Array) -> Array:
    return np.clip(img, 0, 255).astype(np.uint8)


def _lin(rng: np.random.Generator, lo: float, hi: float, scale: float = 1.0) -> float:
    """Uniform in [lo, hi]; ``scale`` < 1 shrinks the range toward the mild end."""
    return float(lo) + (float(hi) - float(lo)) * float(rng.random()) * float(scale)


def _shrink(rng: np.random.Generator, lo: float, hi: float, neutral: float, scale: float) -> float:
    """Sample around a neutral value, shrinking toward neutral with ``scale``."""
    lo2 = neutral + (float(lo) - neutral) * scale
    hi2 = neutral + (float(hi) - neutral) * scale
    return float(rng.uniform(lo2, hi2))


def _odd(value: float, cap: int = 51) -> int:
    size = int(round(max(3.0, value)))
    if size % 2 == 0:
        size += 1
    return min(size, cap)


def _gauss_kernel(sx: float, sy: float, angle: float = 0.0) -> Array:
    size = _odd(6.0 * max(sx, sy))
    axis = (size - 1) / 2.0
    yy, xx = np.mgrid[-axis : axis + 1, -axis : axis + 1]
    theta = np.deg2rad(angle)
    xr = xx * np.cos(theta) + yy * np.sin(theta)
    yr = -xx * np.sin(theta) + yy * np.cos(theta)
    kernel = np.exp(-(xr**2 / (2 * sx**2) + yr**2 / (2 * sy**2)))
    return (kernel / kernel.sum()).astype(np.float32)


def _filter(img: Array, kernel: Array) -> Array:
    return cv2.filter2D(img, -1, kernel, borderType=cv2.BORDER_REFLECT_101)


def blur(img: Array, rng: np.random.Generator, cfg: dict, scale: float = 1.0) -> tuple[Array, float]:
    """Gaussian (iso/aniso), motion or defocus blur."""
    kind = int(rng.integers(0, 3))
    if kind == 0:
        lo, hi = cfg["gaussian_sigma"]
        sigma = _lin(rng, lo, hi, scale)
        sy = sigma if rng.random() > cfg["iso_prob"] else sigma * rng.uniform(1.8, 3.2)
        out = _filter(img, _gauss_kernel(sigma, sy, float(rng.uniform(0, 180))))
        sev = (sigma - lo) / max(hi - lo, 1e-6)
    elif kind == 1:
        lo, hi = cfg["motion_length"]
        length = int(rng.integers(int(lo), int(hi) + 1))
        kernel = np.zeros((length, length), np.float32)
        kernel[length // 2, :] = 1.0
        rot = cv2.getRotationMatrix2D((length / 2 - 0.5, length / 2 - 0.5), float(rng.uniform(0, 180)), 1.0)
        kernel = cv2.warpAffine(kernel, rot, (length, length))
        out = _filter(img, kernel / max(kernel.sum(), 1e-6))
        sev = (length - lo) / max(hi - lo, 1e-6)
    else:
        lo, hi = cfg["defocus_radius"]
        radius = int(round(_lin(rng, lo, hi, scale)))
        yy, xx = np.mgrid[-radius : radius + 1, -radius : radius + 1]
        kernel = ((xx**2 + yy**2) <= radius**2).astype(np.float32)
        out = _filter(img, kernel / kernel.sum())
        sev = (radius - lo) / max(hi - lo, 1e-6)
    return _u8(out), float(np.clip(sev, 0.0, 1.0))


def noise(img: Array, rng: np.random.Generator, cfg: dict, scale: float = 1.0) -> tuple[Array, float]:
    """Gaussian, Poisson or ISO-style grain; gray or colour."""
    kind = int(rng.integers(0, 3))
    color = bool(rng.random() < cfg["color_prob"])
    x = img.astype(np.float32)
    if kind == 0:
        lo, hi = cfg["gaussian_sigma"]
        sigma = _lin(rng, lo, hi, scale)
        shape = x.shape if color else (*x.shape[:2], 1)
        out = x + rng.normal(0.0, sigma, shape).astype(np.float32)
        sev = (sigma - lo) / max(hi - lo, 1e-6)
    elif kind == 1:
        lo, hi = cfg["poisson_scale"]
        k = _lin(rng, lo, hi, scale)  # low k = strong noise
        out = rng.poisson(np.clip(x, 0, 255) * k) / max(k, 1e-3)
        sev = 1.0 - (k - lo) / max(hi - lo, 1e-6)
    else:
        lo, hi = cfg["iso_grain"]
        amount = _lin(rng, lo, hi, scale)
        luma = rng.normal(0.0, 255.0 * amount * 0.12, x.shape[:2]).astype(np.float32)
        chroma = rng.normal(0.0, 255.0 * amount * 0.05, x.shape).astype(np.float32)
        out = x + luma[..., None] + (chroma if color else 0.0)
        sev = (amount - lo) / max(hi - lo, 1e-6)
    return _u8(out), float(np.clip(sev, 0.0, 1.0))


def resize(img: Array, rng: np.random.Generator, cfg: dict, scale: float = 1.0) -> tuple[Array, float]:
    """Downscale then restore the original size with a random interpolation."""
    lo, hi = cfg["downscale"]
    factor = _lin(rng, lo, hi, scale)
    interpolations = {"area": cv2.INTER_AREA, "bilinear": cv2.INTER_LINEAR, "bicubic": cv2.INTER_CUBIC}
    down = interpolations[str(rng.choice(list(cfg["interpolation"])))]
    up = cv2.INTER_LINEAR if down == cv2.INTER_AREA else down
    height, width = img.shape[:2]
    small = (max(1, int(round(width / factor))), max(1, int(round(height / factor))))
    out = cv2.resize(img, small, interpolation=down)
    out = cv2.resize(out, (width, height), interpolation=up)
    return _u8(out), float(np.clip((factor - lo) / max(hi - lo, 1e-6), 0.0, 1.0))


def _jpeg_once(img: Array, quality: int, ext: str) -> Array:
    params = (
        [cv2.IMWRITE_WEBP_QUALITY, int(quality)]
        if ext == ".webp"
        else [cv2.IMWRITE_JPEG_QUALITY, int(quality)]
    )
    ok, buffer = cv2.imencode(ext, img, params)
    if not ok:
        return img
    return cv2.imdecode(buffer, cv2.IMREAD_COLOR)


def jpeg(img: Array, rng: np.random.Generator, cfg: dict, scale: float = 1.0) -> tuple[Array, float]:
    """Repeated JPEG (or WebP) recompression at low quality."""
    lo, hi = cfg["quality"]
    quality = int(round(hi - (hi - lo) * float(rng.random()) * float(scale)))
    repeats_lo, repeats_hi = cfg["repeats"]
    out = img
    for _ in range(int(rng.integers(int(repeats_lo), int(repeats_hi) + 1))):
        ext = ".webp" if rng.random() < cfg["webp_prob"] else ".jpg"
        out = _jpeg_once(out, quality, ext)
    sev = (hi - quality) / max(hi - lo, 1e-6)
    return _u8(out), float(np.clip(sev, 0.0, 1.0))


def color(img: Array, rng: np.random.Generator, cfg: dict, scale: float = 1.0) -> tuple[Array, float]:
    """Exposure, contrast, gamma, saturation and a colour cast."""
    brightness = _shrink(rng, *cfg["brightness"], 1.0, scale)
    contrast = _shrink(rng, *cfg["contrast"], 1.0, scale)
    gamma = _shrink(rng, *cfg["gamma"], 1.0, scale)
    saturation = _shrink(rng, *cfg["saturation"], 1.0, scale)
    x = (img.astype(np.float32) - 127.5) * contrast + 127.5
    x *= brightness
    x = np.clip(x / 255.0, 0.0, 1.0) ** gamma * 255.0
    gray = x @ np.array([0.299, 0.587, 0.114], np.float32)
    x = gray[..., None] + saturation * (x - gray[..., None])
    cast = rng.uniform(-1.0, 1.0, 3) * _lin(rng, *cfg["cast_strength"], scale) * 255.0
    x += cast.astype(np.float32)
    sev = max(abs(brightness - 1), abs(contrast - 1), abs(gamma - 1), abs(saturation - 1))
    return _u8(x), float(np.clip(sev / 0.5, 0.0, 1.0))


def oversharpen(img: Array, rng: np.random.Generator, cfg: dict, scale: float = 1.0) -> tuple[Array, float]:
    """Unsharp mask with visible halos."""
    lo, hi = cfg["amount"]
    amount = _lin(rng, lo, hi, scale)
    radius = _lin(rng, *cfg["radius"], scale)
    blurred = cv2.GaussianBlur(img, (0, 0), radius)
    out = img.astype(np.float32) + amount * (img.astype(np.float32) - blurred.astype(np.float32))
    return _u8(out), float(np.clip((amount - lo) / max(hi - lo, 1e-6), 0.0, 1.0))


def banding(img: Array, rng: np.random.Generator, cfg: dict, scale: float = 1.0) -> tuple[Array, float]:
    """Bit-depth reduction, optionally with chroma subsampling."""
    lo, hi = cfg["bits"]
    bits = int(rng.integers(int(lo), int(hi) + 1))
    step = 256.0 / float(2**bits)
    out = np.round(img.astype(np.float32) / step) * step
    sev = (hi - bits) / max(hi - lo, 1e-6)

    if rng.random() < 0.5:
        mode = 420 if rng.random() < 0.5 else 422
        ycc = cv2.cvtColor(_u8(out), cv2.COLOR_RGB2YCrCb)
        y, cr, cb = cv2.split(ycc)
        height, width = y.shape
        small = (max(1, width // 2), max(1, height // 2)) if mode == 420 else (max(1, width // 2), height)
        cr = cv2.resize(cv2.resize(cr, small, interpolation=cv2.INTER_AREA), (width, height), interpolation=cv2.INTER_LINEAR)
        cb = cv2.resize(cv2.resize(cb, small, interpolation=cv2.INTER_AREA), (width, height), interpolation=cv2.INTER_LINEAR)
        out = cv2.cvtColor(cv2.merge([y, cr, cb]), cv2.COLOR_YCrCb2RGB)
        sev = max(sev, 0.6)

    return _u8(out), float(np.clip(sev, 0.0, 1.0))


def vignette(img: Array, rng: np.random.Generator, cfg: dict, scale: float = 1.0) -> tuple[Array, float]:
    """Radial darkening, strongest at the corners."""
    strength = _lin(rng, *cfg["strength"], scale)
    height, width = img.shape[:2]
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    cy, cx = (height - 1) / 2.0, (width - 1) / 2.0
    radius = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    mask = 1.0 - strength * (radius / max(radius.max(), 1e-6)) ** 2
    out = img.astype(np.float32) * mask[..., None]
    sev = (strength - cfg["strength"][0]) / max(cfg["strength"][1] - cfg["strength"][0], 1e-6)
    return _u8(out), float(np.clip(sev, 0.0, 1.0))


OPS = {
    "blur": blur,
    "noise": noise,
    "resize": resize,
    "jpeg": jpeg,
    "color": color,
    "oversharpen": oversharpen,
    "chroma_banding": banding,
    "vignette": vignette,
}

# operator name -> config section
CONFIG_SECTION = {"chroma_banding": "banding"}
