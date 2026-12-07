"""V2: recover a ``{(series, category): value}`` table from *drawn* geometry only.

Uses pixel positions of drawn bars/points/wedges, the pixel positions of the drawn tick marks and
the *text actually rendered* on tick labels (parsed back to numbers). Nothing is read from the spec
except the lattice used to snap measurement noise (``snap_table``).
"""
from __future__ import annotations

import math
import re

from .data import parse_num, snap_linear, snap_log


class GeometryError(ValueError):
    """Raised when drawn geometry cannot be interpreted (itself a V2 failure)."""


def calibrator(ticks: list[dict], log: bool):
    """Return f(pixel_y) -> value from drawn tick marks (first/last labelled tick)."""
    pts = []
    for t in ticks:
        try:
            pts.append((parse_num(t["text"]), t["y"]))
        except ValueError as e:
            raise GeometryError(f"unparseable tick label {t['text']!r}") from e
    if len(pts) < 2:
        raise GeometryError("fewer than two readable ticks")
    (v0, y0), (v1, y1) = pts[0], pts[-1]
    if log:
        l0, l1 = math.log10(v0), math.log10(v1)
        return lambda y: 10 ** (l0 + (y - y0) * (l1 - l0) / (y1 - y0))
    return lambda y: v0 + (y - y0) * (v1 - v0) / (y1 - y0)


def _nearest(xpx: float, xticks: list[dict]) -> str:
    return min(xticks, key=lambda t: abs(t["x"] - xpx))["text"]


def table_from_geom(geom: dict) -> dict:
    """Build the value table. Raises GeometryError if evidence is missing."""
    ct = geom["chart_type"]
    legend = {l["color"]: l["name"] for l in geom["legend"]}
    if ct == "pie":
        if not legend:
            raise GeometryError("no legend: slices cannot be named")
        vals = {}
        for w in geom["wedges"]:
            vals[("share", legend[w["color"]])] = w["frac"] * 100.0
        return {"kind": ct, "vals": vals, "cats": [l["name"] for l in geom["legend"]], "series": ["share"], "axis_of": {}}
    if not geom["yticks"] and not geom["yticks2"]:
        raise GeometryError("no y tick labels drawn")
    log = geom["yscale"] == "log"
    cal = calibrator(geom["yticks"], log) if geom["yticks"] else None
    cal2 = calibrator(geom["yticks2"], False) if geom["yticks2"] else None
    xt = geom["xticks"]
    if not xt:
        raise GeometryError("no x tick labels drawn")
    cats = [t["text"] for t in sorted(xt, key=lambda t: t["x"])]
    single = None
    if not legend:
        single = re.split(r"\s\(", geom["ylabel"])[0]
    vals: dict = {}
    axis_of: dict = {}
    if ct in ("bar", "grouped", "stacked"):
        if cal is None:
            raise GeometryError("no left axis calibration")
        inverted = cal(100.0) < cal(200.0)  # value increases with pixel y => inverted axis
        for b in geom["bars"]:
            name = legend.get(b["color"], single)
            if name is None:
                raise GeometryError("bar colour not in legend")
            x0, y0, x1, y1 = b["bbox"]
            cat = _nearest((x0 + x1) / 2, xt)
            if ct == "stacked":
                v = abs(cal(y0) - cal(y1))
            else:
                v = cal(y1) if inverted else cal(y0)
            vals[(name, cat)] = v
    else:
        for ln in geom["lines"]:
            name = legend.get(ln["color"], single)
            if name is None:
                raise GeometryError("line colour not in legend")
            f = cal2 if (ln["axis"] == "right" and cal2) else cal
            axis_of[name] = ln["axis"]
            for (px, py) in ln["points"]:
                vals[(name, _nearest(px, xt))] = f(py)
    series = sorted({k[0] for k in vals})
    return {"kind": ct, "vals": vals, "cats": cats, "series": series, "axis_of": axis_of}


def axis_start_value(geom: dict) -> float:
    """Value at the bottom edge of the drawn plot area (used to test 'does the axis start at zero')."""
    log = geom["yscale"] == "log"
    cal = calibrator(geom["yticks"], log)
    _, y0, _, y1 = geom["axes_bbox"]
    inverted = cal(100.0) < cal(200.0)
    return cal(y0 if inverted else y1)


def snap_table(tbl: dict, grid: str, step) -> tuple[dict, float]:
    """Snap measured values onto the generator lattice; returns (table, max residual in lattice units)."""
    out = dict(tbl)
    out["vals"] = {}
    worst = 0.0
    for k, v in tbl["vals"].items():
        st = step.get(k[0]) if isinstance(step, dict) else step
        if grid == "log_mantissa":
            s = snap_log(v)
            worst = max(worst, abs(math.log10(max(v, 1e-9)) - math.log10(s)))
        elif grid == "pie5":
            s = snap_linear(v, 5.0)
            worst = max(worst, abs(v - s) / 5.0)
        else:
            s = snap_linear(v, st or 1.0)
            worst = max(worst, abs(v - s) / (st or 1.0))
        out["vals"][k] = s
    return out, worst
