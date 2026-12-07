"""PIL renderers for fictional medication labels, blister packs and weekly dosing grids.

Everything drawn here is synthetic. Each renderer records the text it draws (with role tags) and
structural geometry (cells, boxes) so verification can recompute answers from the drawing.
"""
from __future__ import annotations

from PIL import Image, ImageDraw

from ...core.fonts import get_font
from ...core.pack import Rendered, text_record

INK = (25, 25, 25)
OCC = (74, 74, 74)
PILL = (230, 168, 23)
TEAL = (22, 92, 110)
DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
SLOTS = [("Morning", "08:00"), ("Noon", "12:00"), ("Evening", "18:00"), ("Bedtime", "22:00")]


def tablets_word(n: int) -> str:
    return f"{n} tablet" + ("" if n == 1 else "s")


def times_word(t: int) -> str:
    return {1: "once daily", 2: "twice daily"}.get(t, f"{t} times daily")


def instruction_text(instr: dict) -> str:
    base = f"Take {tablets_word(instr['n'])} "
    if instr["mode"] == "times":
        return base + times_word(instr["times"])
    return base + f"every {instr['hours']} hours"


def sticker_text(m: int) -> str:
    return f"Do not exceed {m} tablets in 24 hours."


class _Pen:
    def __init__(self, d: ImageDraw.ImageDraw, hide: set[str]):
        self.d, self.hide = d, hide
        self.texts: list[dict] = []
        self.occluders: list[dict] = []

    def text(self, x: float, y: float, s: str, size: int, role: str, bold: bool = False, fill=INK, anchor="l", **meta):
        """Draw text at left (or center) x / top y; returns bbox. Honors ``occlude:<role>``."""
        f = get_font(size, bold=bold)
        b = self.d.textbbox((0, 0), s, font=f)
        w, h = b[2] - b[0], b[3] - b[1]
        px = x - w / 2 if anchor == "c" else x
        bb = (px, y, px + w, y + h)
        if f"occlude:{role}" in self.hide:
            pad = 4
            box = (bb[0] - pad, bb[1] - pad, bb[2] + pad, bb[3] + pad)
            self.d.rectangle(box, fill=OCC)
            self.occluders.append({"role": role, "bbox": list(box)})
            return bb
        self.d.text((px - b[0], y - b[1]), s, font=f, fill=fill)
        self.texts.append(text_record(s, bb, size, role, **meta))
        return bb


# ---------------------------------------------------------------- label
def render_label(spec: dict, seed: int) -> Rendered:
    W, H = 780, 470
    img = Image.new("RGB", (W, H), (250, 250, 247))
    d = ImageDraw.Draw(img)
    pen = _Pen(d, set(spec.get("hide", [])))
    d.rectangle([6, 6, W - 7, H - 7], outline=INK, width=3)
    d.rectangle([6, 6, W - 7, 58], fill=TEAL)
    pen.text(24, 22, "SAMPLE PHARMACY (FICTIONAL)", 22, "header", bold=True, fill=(255, 255, 255))
    pen.text(24, 74, f"Patient: {spec['patient']}", 18, "patient")
    pen.text(24, 102, f"Rx: {spec['rx']}    Date: {spec['date']}", 18, "rx")
    x = 24
    bb = pen.text(x, 146, spec["drug"], 32, "drug_name", bold=True)
    bb = pen.text(bb[2] + 14, 146, f"{spec['strength']} mg", 32, "strength", bold=True)
    pen.text(bb[2] + 14, 146, "tablets", 32, "form", bold=True)
    pen.text(24, 206, "Directions:", 20, "dir_label", bold=True)
    pen.text(24, 234, instruction_text(spec["instr"]), 26, "instruction", bold=True)
    pen.text(24, 292, f"Qty: {spec['qty']} tablets", 20, "qty")
    pen.text(300, 292, f"Refills: {spec['refills']}", 20, "refills")
    d.rectangle([24, 336, W - 24, 384], fill=(255, 235, 140), outline=(160, 120, 0), width=2)
    pen.text(36, 349, sticker_text(spec["sticker_max"]), 22, "sticker", bold=True)
    pen.text(24, 420, "Fictional sample label for AI evaluation. Not medical advice.", 14, "footer", decorative=True)
    geom = {"canvas": [W, H], "kind": "label", "texts": pen.texts, "occluders": pen.occluders}
    return Rendered(img, geom)


# ---------------------------------------------------------------- blister
def render_blister(spec: dict, seed: int) -> Rendered:
    rows, cols = spec["rows"], spec["cols"]
    cell = 84
    W, H = max(60 + cols * cell + 60, 720), 200 + rows * cell
    img = Image.new("RGB", (W, H), (250, 250, 247))
    d = ImageDraw.Draw(img)
    pen = _Pen(d, set(spec.get("hide", [])))
    pen.text(30, 22, f"{spec['drug']} {spec['strength']} mg  (FICTIONAL SAMPLE)", 22, "drug", bold=True)
    pen.text(30, 58, f"Take {tablets_word(spec['per_day'])} daily", 22, "directions", bold=True)
    pen.text(30, 96, "Push tablet through foil. Not medical advice.", 14, "footer", decorative=True)
    d.rounded_rectangle([20, 130, W - 20, H - 20], radius=16, fill=(222, 226, 234), outline=(120, 126, 140), width=3)
    cells = []
    for r in range(rows):
        for c in range(cols):
            x0, y0 = 40 + c * cell, 150 + r * cell
            cx, cy = x0 + cell // 2 - 6, y0 + cell // 2 - 6
            d.ellipse([cx - 30, cy - 30, cx + 30, cy + 30], fill=(244, 246, 250), outline=(140, 146, 160), width=2)
            has = bool(spec["cells"][r][c])
            if has:
                d.ellipse([cx - 22, cy - 22, cx + 22, cy + 22], fill=PILL, outline=(150, 100, 0), width=2)
            else:
                d.line([(cx - 14, cy - 14), (cx + 14, cy + 14)], fill=(170, 176, 190), width=3)
            cells.append({"r": r, "c": c, "bbox": [cx - 30.0, cy - 30.0, cx + 30.0, cy + 30.0], "pill": has})
    occ = []
    for key in sorted(spec.get("hide", [])):
        if key.startswith("occlude:col:"):
            j = int(key.rsplit(":", 1)[1])
            box = (40 + j * cell, 134, 40 + (j + 1) * cell - 4, H - 24)
            d.rectangle(box, fill=OCC)
            occ.append({"col": j, "bbox": [float(v) for v in box]})
    # hidden cells: remove pill evidence from geometry as it is not visible
    for o in occ:
        for ce in cells:
            if ce["c"] == o["col"]:
                ce["pill"] = None
    geom = {"canvas": [W, H], "kind": "blister", "texts": pen.texts, "cells": cells, "occluders": pen.occluders + occ, "rows": rows, "cols": cols}
    return Rendered(img, geom)


# ---------------------------------------------------------------- weekly grid
def render_weekly(spec: dict, seed: int) -> Rendered:
    cw, rh, x0, y0 = 120, 52, 110, 130
    W, H = max(x0 + cw * 4 + 30, 720), y0 + rh * 8 + 50
    img = Image.new("RGB", (W, H), (250, 250, 247))
    d = ImageDraw.Draw(img)
    pen = _Pen(d, set(spec.get("hide", [])))
    pen.text(24, 18, f"Weekly schedule: {spec['drug']} (FICTIONAL SAMPLE)", 22, "title", bold=True)
    pen.text(24, 54, "Numbers show tablets per dose; - means none.", 15, "note")
    now = f"Now: {DAYS[spec['now']['day']]} {spec['now']['time']}"
    pen.text(W - 24 - 190, 86, now, 20, "now", bold=True)
    # headers
    for j, (name, t) in enumerate(SLOTS):
        cx = x0 + j * cw + cw / 2
        pen.text(cx, y0 + 4, name, 17, "col_head", bold=True, anchor="c")
        pen.text(cx, y0 + 26, t, 15, "col_time", anchor="c")
    d.line([(24, y0 + 50), (W - 24, y0 + 50)], fill=INK, width=2)
    cells = []
    for i, day in enumerate(DAYS):
        ry = y0 + 56 + i * rh
        pen.text(30, ry + 12, day, 20, "row_head", bold=True)
        for j in range(4):
            n = spec["grid"][i][j]
            cx = x0 + j * cw + cw / 2
            hidden = f"occlude:row:{day}" in pen.hide and j == 1
            if hidden:  # cover the whole cell (including the tint that would reveal "non-zero")
                box = (cx - 44, ry, cx + 44, ry + rh - 4)
                d.rectangle(box, fill=OCC)
                pen.occluders.append({"row": i, "col": j, "bbox": [float(v) for v in box]})
                cells.append({"row": i, "col": j, "text": None, "bbox": [float(v) for v in box]})
                continue
            if n:
                d.rounded_rectangle([cx - 40, ry + 2, cx + 40, ry + rh - 8], radius=8, fill=(210, 230, 247))
            bb = pen.text(cx, ry + 10, str(n) if n else "-", 22, "cell", bold=True, anchor="c")
            cells.append({"row": i, "col": j, "text": str(n) if n else "-", "bbox": [float(v) for v in bb]})
    geom = {"canvas": [W, H], "kind": "weekly", "texts": pen.texts, "cells": cells, "occluders": pen.occluders}
    return Rendered(img, geom)


def render_medlabel(spec: dict, seed: int) -> Rendered:
    return {"label": render_label, "blister": render_blister, "weekly": render_weekly}[spec["kind"]](spec, seed)
