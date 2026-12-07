"""Deterministic image-perturbation suite (robustness axis).

Each perturbation is a pure function of ``(image, kind, severity, seed)``. Severities 1-3 are mild,
moderate, severe. Output keeps the original pixel dimensions (low-resolution effects are produced by
down- then up-sampling) so the same prompt/vision budget applies.
"""
from __future__ import annotations

import io

import numpy as np
from PIL import Image, ImageFilter

from ..core.rng import make_np_rng

KINDS = ("jpeg", "blur", "downscale", "rotate", "noise", "contrast", "screenshot")
SEVERITIES = (1, 2, 3)

LEVELS: dict[str, list] = {
    "jpeg": [60, 30, 10],                       # JPEG quality
    "blur": [1.0, 2.0, 3.5],                    # gaussian radius (px)
    "downscale": [0.6, 0.4, 0.25],              # linear scale factor
    "rotate": [1.5, 3.0, 5.0],                  # degrees (sign drawn from the seed)
    "noise": [8, 16, 28],                       # gaussian sigma on 0-255
    "contrast": [0.7, 0.5, 0.3],                # contrast multiplier
    "screenshot": [(0.75, 80), (0.55, 55), (0.4, 35)],  # (scale, jpeg quality)
}


def describe(kind: str, severity: int) -> str:
    return f"{kind}:{LEVELS[kind][severity - 1]}"


def _jpeg(img: Image.Image, q: int) -> Image.Image:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=int(q))
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def _down_up(img: Image.Image, f: float) -> Image.Image:
    w, h = img.size
    small = img.resize((max(1, int(w * f)), max(1, int(h * f))), Image.LANCZOS)
    return small.resize((w, h), Image.BILINEAR)


def apply(img: Image.Image, kind: str, severity: int, seed: int) -> Image.Image:
    if kind not in LEVELS:
        raise ValueError(f"unknown perturbation {kind!r}")
    if severity not in SEVERITIES:
        raise ValueError(f"severity must be one of {SEVERITIES}")
    img = img.convert("RGB")
    lv = LEVELS[kind][severity - 1]
    if kind == "jpeg":
        return _jpeg(img, lv)
    if kind == "blur":
        return img.filter(ImageFilter.GaussianBlur(radius=lv))
    if kind == "downscale":
        return _down_up(img, lv)
    if kind == "rotate":
        rng = make_np_rng("rotate", seed, severity)
        sign = 1 if rng.random() < 0.5 else -1
        return img.rotate(sign * lv, resample=Image.BICUBIC, expand=False, fillcolor=(255, 255, 255))
    if kind == "noise":
        rng = make_np_rng("noise", seed, severity)
        arr = np.asarray(img).astype(np.float32)
        arr = arr + rng.normal(0.0, lv, arr.shape)
        return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    if kind == "contrast":
        arr = np.asarray(img).astype(np.float32)
        mean = arr.mean()
        return Image.fromarray(np.clip(mean + (arr - mean) * lv, 0, 255).astype(np.uint8))
    scale, q = lv  # screenshot: lossy re-encode at reduced resolution
    return _jpeg(_down_up(img, scale), q)
