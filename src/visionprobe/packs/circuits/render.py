"""PIL schematic renderer for series-parallel circuits; records every wire, terminal and label drawn."""
from __future__ import annotations

from PIL import Image, ImageDraw

from ...core.fonts import get_font
from ...core.pack import Rendered, text_record
from .logic import fmt_ohms

CW, CH, TY, HALF = 130, 86, 43, 30
BUS_PAD, GAP = 16, 6
INK = (20, 20, 20)
FILL = {"resistor": (207, 227, 247), "lamp": (255, 242, 179), "motor": (200, 240, 208), "fuse": (224, 224, 224)}
OCCLUDER = (74, 74, 74)
LW = 3


def layout(node: dict) -> tuple[int, int, int]:
    """(width, height, terminal y offset)."""
    if node["t"] == "C":
        return CW, CH, TY
    ls = [layout(c) for c in node["c"]]
    if node["t"] == "S":
        ty = max(l[2] for l in ls)
        return sum(l[0] for l in ls), max(ty - l[2] + l[1] for l in ls), ty
    inner = max(l[0] for l in ls)
    h = sum(l[1] for l in ls) + GAP * (len(ls) - 1)
    ys, cur = [], 0
    for l in ls:
        ys.append(cur + l[2])
        cur += l[1] + GAP
    return inner + 2 * BUS_PAD, h, int((ys[0] + ys[-1]) / 2)


class _Ctx:
    def __init__(self, draw: ImageDraw.ImageDraw, hide: set[str]):
        self.d = draw
        self.hide = hide
        self.wires: list[list[float]] = []
        self.comps: list[dict] = []
        self.texts: list[dict] = []
        self.occluders: list[dict] = []

    def wire(self, x0, y0, x1, y1):
        if (x0, y0) == (x1, y1):
            return
        self.d.line([(x0, y0), (x1, y1)], fill=INK, width=LW)
        self.wires.append([float(x0), float(y0), float(x1), float(y1)])

    def text(self, xy_center, s, size, role, bold=False):
        f = get_font(size, bold=bold)
        x0, y0, x1, y1 = self.d.textbbox((0, 0), s, font=f)
        w, h = x1 - x0, y1 - y0
        cx, cy = xy_center
        px, py = cx - w / 2 - x0, cy - h / 2 - y0
        self.d.text((px, py), s, font=f, fill=INK)
        bb = (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)
        self.texts.append(text_record(s, bb, size, role))
        return bb


def _draw_symbol(ctx: _Ctx, typ: str, state: str | None, cx: int, ty: int) -> None:
    d = ctx.d
    if typ == "resistor":
        d.rectangle([cx - HALF, ty - 12, cx + HALF, ty + 12], fill=FILL[typ], outline=INK, width=2)
    elif typ == "lamp":
        d.ellipse([cx - 18, ty - 18, cx + 18, ty + 18], fill=FILL[typ], outline=INK, width=2)
        d.line([(cx - 12, ty - 12), (cx + 12, ty + 12)], fill=INK, width=2)
        d.line([(cx - 12, ty + 12), (cx + 12, ty - 12)], fill=INK, width=2)
    elif typ == "motor":
        d.ellipse([cx - 20, ty - 20, cx + 20, ty + 20], fill=FILL[typ], outline=INK, width=2)
        f = get_font(18, bold=True)
        d.text((cx - 8, ty - 12), "M", font=f, fill=INK)
    elif typ == "fuse":
        d.rectangle([cx - HALF, ty - 8, cx + HALF, ty + 8], fill=FILL[typ], outline=INK, width=2)
        d.line([(cx - HALF, ty), (cx + HALF, ty)], fill=INK, width=2)
    elif typ == "switch":
        d.ellipse([cx - HALF - 4, ty - 4, cx - HALF + 4, ty + 4], fill=INK)
        d.ellipse([cx + HALF - 4, ty - 4, cx + HALF + 4, ty + 4], fill=INK)
        if state == "open":
            d.line([(cx - HALF, ty), (cx + HALF - 6, ty - 22)], fill=INK, width=LW)
        else:
            d.line([(cx - HALF, ty), (cx + HALF, ty)], fill=INK, width=LW)


def _draw_comp(ctx: _Ctx, node: dict, x: int, y: int) -> None:
    cid, typ = node["id"], node["type"]
    ty = y + TY
    cx = x + CW // 2
    ctx.wire(x, ty, cx - HALF, ty)
    ctx.wire(cx + HALF, ty, x + CW, ty)
    rec = {"label": cid, "symbol": typ, "tin": [float(cx - HALF), float(ty)], "tout": [float(cx + HALF), float(ty)],
           "open": typ == "switch" and node.get("state") == "open", "value_text": None,
           "bbox": [float(cx - HALF - 6), float(y + 4), float(cx + HALF + 6), float(y + CH - 4)], "occluded": False}
    occl = f"occlude:{cid}" in ctx.hide
    label_hidden = f"label:{cid}" in ctx.hide
    if occl:
        ctx.d.rectangle(rec["bbox"], fill=OCCLUDER)
        ctx.occluders.append({"target": cid, "bbox": list(rec["bbox"])})
        rec.update(label=None, symbol=None, open=False, occluded=True)
        ctx.comps.append(rec)
        return
    _draw_symbol(ctx, typ, node.get("state"), cx, ty)
    if label_hidden:
        bb = (cx - 26, y + 6, cx + 26, y + 26)
        ctx.d.rectangle(bb, fill=OCCLUDER)
        ctx.occluders.append({"target": f"label:{cid}", "bbox": list(bb)})
        rec["label"] = None
    else:
        ctx.text((cx, y + 15), cid, 15, "label", bold=True)
    if typ == "resistor":
        rec["value_text"] = fmt_ohms(node["ohms"])
        ctx.text((cx, y + CH - 14), rec["value_text"], 14, "value")
    ctx.comps.append(rec)


def _draw(ctx: _Ctx, node: dict, x: int, y: int) -> None:
    if node["t"] == "C":
        _draw_comp(ctx, node, x, y)
        return
    w, h, ty = layout(node)
    ls = [layout(c) for c in node["c"]]
    if node["t"] == "S":
        cx = x
        for c, l in zip(node["c"], ls):
            _draw(ctx, c, cx, y + ty - l[2])
            cx += l[0]
        return
    inner = max(l[0] for l in ls)
    xl, xr = x + BUS_PAD, x + w - BUS_PAD
    cur = y
    attach = {y + ty}
    ctx.wire(x, y + ty, xl, y + ty)
    ctx.wire(xr, y + ty, x + w, y + ty)
    for c, l in zip(node["c"], ls):
        cxo = xl + (inner - l[0]) // 2
        yt = cur + l[2]
        attach.add(yt)
        _draw(ctx, c, cxo, cur)
        ctx.wire(xl, yt, cxo, yt)
        ctx.wire(cxo + l[0], yt, xr, yt)
        cur += l[1] + GAP
    ys = sorted(attach)
    for a, b in zip(ys, ys[1:]):
        ctx.wire(xl, a, xl, b)
        ctx.wire(xr, a, xr, b)
    for yy in ys:
        for xx in (xl, xr):
            ctx.d.ellipse([xx - 4, yy - 4, xx + 4, yy + 4], fill=INK)


def render_circuit(spec: dict, seed: int) -> Rendered:
    tree = spec["tree"]
    tw, th, tty = layout(tree)
    xb = 60
    x0 = xb + 110
    y0 = 40
    y_ret = y0 + th + 34
    x_r = x0 + tw + 36
    W, H = x_r + 40, y_ret + 40
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    hide = set(spec.get("hide", []))
    ctx = _Ctx(d, hide)
    _draw(ctx, tree, x0, y0)
    ty_abs = y0 + tty
    ymid = (ty_abs + y_ret) // 2
    y_bt, y_bb = ymid - 22, ymid + 22
    ctx.wire(xb, y_bt, xb, ty_abs)
    ctx.wire(xb, ty_abs, x0, ty_abs)
    ctx.wire(x0 + tw, ty_abs, x_r, ty_abs)
    ctx.wire(x_r, ty_abs, x_r, y_ret)
    ctx.wire(x_r, y_ret, xb, y_ret)
    ctx.wire(xb, y_ret, xb, y_bb)
    d.line([(xb - 22, y_bt + 0), (xb + 22, y_bt + 0)], fill=INK, width=LW)  # long plate (+)
    d.line([(xb - 12, y_bb), (xb + 12, y_bb)], fill=INK, width=LW)  # short plate (-)
    bid, volts = spec["source"]["id"], f"{spec['source']['volts']:g} V"
    bat_occl = "occlude:" + bid in hide
    battery = {"label": bid, "symbol": "battery", "tpos": [float(xb), float(y_bt)], "tneg": [float(xb), float(y_bb)],
               "volts_text": volts, "bbox": [float(xb + 24), float(ymid - 30), float(xb + 100), float(ymid + 30)]}
    d.text((xb - 38, y_bt - 24), "+", font=get_font(18, bold=True), fill=INK)
    if bat_occl:
        d.rectangle(battery["bbox"], fill=OCCLUDER)
        ctx.occluders.append({"target": bid, "bbox": list(battery["bbox"])})
        battery.update(label=None, volts_text=None, occluded=True)
    else:
        ctx.text((xb + 52, ymid - 12), bid, 15, "label", bold=True)
        ctx.text((xb + 52, ymid + 12), volts, 14, "value")
    geom = {"canvas": [W, H], "wires": ctx.wires, "comps": ctx.comps, "battery": battery, "texts": ctx.texts,
            "occluders": ctx.occluders}
    return Rendered(img, geom)
