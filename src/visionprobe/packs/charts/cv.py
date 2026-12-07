"""V5: classical-CV recovery of chart values from raw pixels (numpy/OpenCV).

Independent of the renderer's geometry log: it finds gridline rows by colour, series by exact fill
colour, bars by connected components, markers by morphological opening and pie slices by pixel area.
Supports bar/grouped/stacked/line (linear, upright) and pie; returns ``None`` for the rest.
"""
from __future__ import annotations

import cv2
import numpy as np
from PIL import Image

from .data import axis_ticks
from .render import GRID_COLOR, H, LAYOUT, W, series_color


def _hex_rgb(h: str) -> np.ndarray:
    return np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)])


def _mask(arr: np.ndarray, rgb: np.ndarray, tol: int = 2) -> np.ndarray:
    return (np.abs(arr - rgb).max(axis=2) <= tol).astype(np.uint8)


def _grid_rows(arr: np.ndarray, expected: int) -> list[float] | None:
    top = int(H * (1 - LAYOUT["top"])) - 2
    bot = int(H * (1 - (LAYOUT["bottom_legend"] if expected else LAYOUT["bottom"]))) + 2
    m = _mask(arr, _hex_rgb(GRID_COLOR), tol=3)
    counts = m[:, int(W * 0.10):int(W * 0.96)].sum(axis=1)
    rows = [y for y in range(max(top, 0), min(bot, H)) if counts[y] > 0.12 * W]
    if not rows:
        return None
    groups, cur = [], [rows[0]]
    for y in rows[1:]:
        if y - cur[-1] <= 1:
            cur.append(y)
        else:
            groups.append(cur)
            cur = [y]
    groups.append(cur)
    return [float(np.mean(g)) + 0.5 for g in groups]


def cv_table(image: Image.Image, spec: dict) -> dict | None:
    """Recover ``{"vals": {(series, cat): value}}`` from pixels, or None if unsupported/unreadable."""
    ct = spec["chart_type"]
    if ct == "dual_axis":
        return None
    arr = np.asarray(image.convert("RGB")).astype(int)
    cats = spec["categories"]
    series = spec["series"]
    if ct == "pie":
        masks = [_mask(arr[:, : int(W * 0.66)], _hex_rgb(series_color(spec, i)), 3).sum() for i in range(len(cats))]
        tot = float(sum(masks))
        if tot <= 0:
            return None
        return {"vals": {("share", c): 100.0 * m / tot for c, m in zip(cats, masks)}, "cats": cats}
    axis = spec["axis"]
    if axis["log"] or axis.get("inverted"):
        return None
    shown = spec["categories"]
    if spec.get("shown_range"):
        shown = shown[spec["shown_range"][0]:spec["shown_range"][1]]
    ticks = axis_ticks(axis)
    rows = _grid_rows(arr, 1 if len(series) > 1 else 0)
    if rows is None or len(rows) != len(ticks):
        return None
    rows = sorted(rows, reverse=True)  # bottom -> top, aligned with ascending ticks
    y_lo, y_hi, v_lo, v_hi = rows[0], rows[-1], ticks[0], ticks[-1]

    def val(y: float) -> float:
        return v_lo + (y_lo - y) * (v_hi - v_lo) / (y_lo - y_hi)

    vals: dict = {}
    n = len(shown)
    for si, s in enumerate(series):
        rgb = _hex_rgb(series_color(spec, si))
        m = _mask(arr, rgb)
        if ct in ("bar", "grouped", "stacked"):
            num, _, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=4)
            comps = [stats[i] for i in range(1, num) if stats[i][cv2.CC_STAT_AREA] > 60 and stats[i][cv2.CC_STAT_TOP] < H * 0.85]
            comps = [c for c in comps if c[cv2.CC_STAT_TOP] + c[cv2.CC_STAT_HEIGHT] > 0 and c[cv2.CC_STAT_LEFT] > W * 0.09]
            comps.sort(key=lambda c: c[cv2.CC_STAT_LEFT])
            if len(comps) != n:
                return None
            for cat, c in zip(shown, comps):
                top = float(c[cv2.CC_STAT_TOP])
                bottom = float(c[cv2.CC_STAT_TOP] + c[cv2.CC_STAT_HEIGHT])
                vals[(s["name"], cat)] = (val(top) - val(bottom)) if ct == "stacked" else val(top)
        else:
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
            op = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)
            num, _, stats, cent = cv2.connectedComponentsWithStats(op, connectivity=8)
            comps = sorted([(cent[i][0], cent[i][1]) for i in range(1, num) if stats[i][cv2.CC_STAT_AREA] > 25])
            if len(comps) != n:
                return None
            for cat, (_, cy) in zip(shown, comps):
                vals[(s["name"], cat)] = val(cy + 0.5)
    return {"vals": vals, "cats": shown}
