"""Synthetic (fictional) data themes and axis helpers for the charts pack."""
from __future__ import annotations

import math
import random

MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
QUARTERS = ["Q1 24", "Q2 24", "Q3 24", "Q4 24", "Q1 25", "Q2 25", "Q3 25", "Q4 25", "Q1 26"]
REGIONS = ["North", "South", "East", "West", "Central", "Coast", "Hills", "Delta", "Plains"]
FIRMS = ["Alderan", "Borviq", "Caldrex", "Dunmore", "Elvato", "Farrow", "Gantry", "Hollin", "Ivarro"]

FINANCE_SERIES = [("Revenue", "$M"), ("Operating costs", "$M"), ("Net profit", "$M"), ("Online sales", "$M"),
                  ("Store sales", "$M"), ("Marketing spend", "$M")]
HEALTH_PCT = [("Vaccination coverage", "%"), ("Screening uptake", "%"), ("Treatment completion", "%")]
HEALTH_RATE = [("Hospital admissions", "per 100k"), ("Clinic visits", "per 100k"), ("Referrals", "per 100k")]

PIE_FINANCE = ("Revenue by segment", ["Retail", "Wholesale", "Online", "Services", "Licensing", "Other"], "$M")
PIE_HEALTH = ("Cases by age group", ["0-17", "18-39", "40-59", "60-74", "75+", "Unknown"], "%")

PALETTE = ["#1f77b4", "#e8710a", "#2ca02c", "#9467bd", "#d62728", "#8c564b"]

TICK_STEPS = [10, 20, 25, 50, 100, 200, 250, 500]
LOG_MANTISSAS = [1, 2, 3, 5, 7]


def fmt_num(v: float) -> str:
    """Format a tick/axis value the way the renderer prints it."""
    if abs(v) >= 1000:
        return f"{v:,.0f}"
    if abs(v - round(v)) < 1e-9:
        return str(int(round(v)))
    return f"{v:g}"


def parse_num(text: str) -> float:
    """Parse a drawn numeric label (commas allowed)."""
    return float(text.replace(",", "").replace("%", "").replace("$", "").replace("−", "-").strip())


def linear_axis(ymax: float, tick: float, ymin: float = 0.0) -> dict:
    return {"ymin": ymin, "ymax": ymax, "tick": tick, "log": False, "labeled_log": False, "inverted": False}


def log_axis(vmin: float, vmax: float, labeled: bool) -> dict:
    lo = 10 ** math.floor(math.log10(vmin))
    if vmin <= lo * 1.0001:
        lo = lo / 10  # a value sitting exactly on the axis floor would draw a zero-height bar
    hi = 10 ** math.ceil(math.log10(vmax * 1.0001))
    return {"ymin": lo, "ymax": hi, "tick": 10, "log": True, "labeled_log": labeled, "inverted": False}


def axis_ticks(axis: dict) -> list[float]:
    """Tick values for an axis spec (decades for log axes)."""
    if axis.get("log"):
        out, v = [], axis["ymin"]
        while v <= axis["ymax"] * 1.0001:
            out.append(float(v))
            v *= 10
        return out
    n = int(round((axis["ymax"] - axis["ymin"]) / axis["tick"]))
    return [round(axis["ymin"] + i * axis["tick"], 6) for i in range(n + 1)]


def snap_linear(v: float, step: float) -> float:
    return round(round(v / step) * step, 6)


def snap_log(v: float) -> float:
    """Snap to the nearest value on the mantissa x decade lattice (log-space distance)."""
    best, bd = v, 1e9
    for e in range(-2, 7):
        for m in LOG_MANTISSAS:
            c = m * 10.0 ** e
            d = abs(math.log10(max(v, 1e-9)) - math.log10(c))
            if d < bd:
                best, bd = c, d
    return round(best, 6)


def gen_levels(rng: random.Random, n: int, lo: int, hi: int, min_gap: int = 0) -> list[int]:
    """n integer levels in [lo, hi]; if min_gap>0 the top two are at least min_gap apart."""
    for _ in range(200):
        lv = [rng.randint(lo, hi) for _ in range(n)]
        if not min_gap:
            return lv
        s = sorted(lv, reverse=True)
        if len(s) < 2 or s[0] - s[1] >= min_gap:
            return lv
    return lv
