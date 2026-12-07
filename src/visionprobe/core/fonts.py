"""Deterministic font access (DejaVu ships with matplotlib, so output is platform-stable)."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from PIL import ImageFont


def _font_dir() -> Path:
    import matplotlib

    return Path(matplotlib.get_data_path()) / "fonts" / "ttf"


@lru_cache(maxsize=64)
def get_font(size: int, bold: bool = False, mono: bool = False) -> ImageFont.FreeTypeFont:
    """Return a cached DejaVu font at ``size`` pixels."""
    name = "DejaVuSansMono.ttf" if mono else ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")
    if mono and bold:
        name = "DejaVuSansMono-Bold.ttf"
    return ImageFont.truetype(str(_font_dir() / name), size)
