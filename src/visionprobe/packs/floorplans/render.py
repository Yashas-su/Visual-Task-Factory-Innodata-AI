"""PIL renderer for procedural floor plans (records rooms, doors, exits, icons and scale bar as drawn)."""
from __future__ import annotations

from PIL import Image, ImageDraw

from ...core.fonts import get_font
from ...core.pack import Rendered, text_record
from .logic import BAR_CELLS, CELL, OX, OY

INK = (25, 25, 25)
FLOOR = (246, 244, 238)
GREEN = (0, 150, 60)
BLOCK = (230, 80, 40)
FIRE = (200, 30, 30)
OCC = (74, 74, 74)
DOOR_HALF = 0.6  # half door width, in cells


def px(v: float) -> float:
    return float(v) * CELL


def render_plan(spec: dict, seed: int) -> Rendered:
    Wc, Hc = spec["W"], spec["H"]
    W, H = OX * 2 + Wc * CELL, OY + Hc * CELL + 110
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    hide = set(spec.get("hide", []))
    texts: list[dict] = []
    occluders: list[dict] = []

    def text(cx, cy, s, size, role, bold=False, fill=INK, **meta):
        f = get_font(size, bold=bold)
        b = d.textbbox((0, 0), s, font=f)
        w, h = b[2] - b[0], b[3] - b[1]
        x0, y0 = cx - w / 2, cy - h / 2
        d.text((x0 - b[0], y0 - b[1]), s, font=f, fill=fill)
        texts.append(text_record(s, (x0, y0, x0 + w, y0 + h), size, role, **meta))
        return (x0, y0, x0 + w, y0 + h)

    def box_text_hidden(cx, cy, s, size, bold=True):
        f = get_font(size, bold=bold)
        b = d.textbbox((0, 0), s, font=f)
        w, h = b[2] - b[0], b[3] - b[1]
        return (cx - w / 2 - 3, cy - h / 2 - 3, cx + w / 2 + 3, cy + h / 2 + 3)

    text(W / 2, 22, "Floor plan, Level 1 (fictional)", 20, "title", bold=True)
    d.rectangle([OX, OY, OX + Wc * CELL, OY + Hc * CELL], fill=FLOOR)
    rooms_rec = []
    for r in spec["rooms"]:
        x0, y0, x1, y1 = px(r["x"]) + OX, px(r["y"]) + OY, px(r["x"] + r["w"]) + OX, px(r["y"] + r["h"]) + OY
        d.rectangle([x0, y0, x1, y1], outline=INK, width=4)
        rooms_rec.append({"label": r["id"], "rect": [x0, y0, x1, y1]})
    doors_rec, exits_rec, ext_rec = [], [], []

    def gap_rect(cx, cy, orient):
        gx, gy = px(cx) + OX, px(cy) + OY
        hw = DOOR_HALF * CELL
        return (gx - 3 - 1, gy - hw, gx + 3 + 1, gy + hw) if orient == "v" else (gx - hw, gy - 3 - 1, gx + hw, gy + 3 + 1)

    for dd in spec["doors"]:
        rect = gap_rect(dd["cx"], dd["cy"], dd["orient"])
        blocked = bool(dd["blocked"])
        hidden_marker = f"occlude:blocked:{dd['id']}" in hide
        d.rectangle(rect, fill=BLOCK if (blocked and not hidden_marker) else FLOOR)
        if blocked and not hidden_marker:
            d.line([(rect[0], rect[1]), (rect[2], rect[3])], fill=INK, width=2)
            d.line([(rect[0], rect[3]), (rect[2], rect[1])], fill=INK, width=2)
        elif hidden_marker:
            bx = (rect[0] - 4, rect[1] - 4, rect[2] + 4, rect[3] + 4)
            d.rectangle(bx, fill=OCC)
            occluders.append({"target": f"blocked:{dd['id']}", "bbox": list(bx)})
        cx, cy = (rect[0] + rect[2]) / 2, (rect[1] + rect[3]) / 2
        lab_xy = (cx + 17, cy) if dd["orient"] == "v" else (cx, cy + 15)
        lab_xy = (lab_xy[0] * (1 if dd.get("lab", 1) > 0 else 1), lab_xy[1])
        if dd["orient"] == "v" and dd.get("lab", 1) < 0:
            lab_xy = (cx - 17, cy)
        if dd["orient"] == "h" and dd.get("lab", 1) < 0:
            lab_xy = (cx, cy - 15)
        if f"label:door:{dd['id']}" in hide:
            bb = box_text_hidden(lab_xy[0], lab_xy[1], dd["id"], 12)
            d.rectangle(bb, fill=OCC)
            occluders.append({"target": f"label:door:{dd['id']}", "bbox": list(bb)})
            label = None
        else:
            text(lab_xy[0], lab_xy[1], dd["id"], 12, "door_label", bold=True)
            label = dd["id"]
        doors_rec.append({"label": label, "center": [cx, cy], "orient": dd["orient"], "rect": list(rect), "blocked": blocked and not hidden_marker if not hidden_marker else None})
    for k, e in enumerate(spec["exits"]):
        rect = gap_rect(e["cx"], e["cy"], e["orient"])
        cx, cy = (rect[0] + rect[2]) / 2, (rect[1] + rect[3]) / 2
        out = e["out"]  # outward direction: (dx, dy)
        tx, ty = cx + out[0] * 30, cy + out[1] * 20
        if f"occlude:exit:{k}" in hide:
            bx = (rect[0] - 6, rect[1] - 6, rect[2] + 6, rect[3] + 6)
            bw = (tx - 24, ty - 10, tx + 24, ty + 10)
            for b in (bx, bw):
                d.rectangle(b, fill=OCC)
                occluders.append({"target": f"exit:{k}", "bbox": list(b)})
            exits_rec.append({"center": [cx, cy], "orient": e["orient"], "rect": list(rect), "occluded": True})
            continue
        d.rectangle(rect, fill=GREEN)
        text(tx, ty, "EXIT", 14, "exit_label", bold=True, fill=GREEN)
        exits_rec.append({"center": [cx, cy], "orient": e["orient"], "rect": list(rect), "occluded": False})
    for r in spec["rooms"]:
        cx, cy = px(r["x"] + r["w"] / 2) + OX, px(r["y"] + r["h"] / 2) + OY
        text(cx, cy, r["id"], 26, "room_label", bold=True, fill=(60, 60, 60))
    for k, fe in enumerate(spec["extinguishers"]):
        cx, cy = px(fe["x"]) + OX, px(fe["y"]) + OY
        bb = (cx - 8, cy - 8, cx + 8, cy + 8)
        if f"occlude:ext:{k}" in hide:
            ob = (cx - 14, cy - 14, cx + 14, cy + 14)
            d.rectangle(ob, fill=OCC)
            occluders.append({"target": f"ext:{k}", "bbox": list(ob)})
            ext_rec.append({"bbox": list(bb), "occluded": True})
            continue
        d.rectangle(bb, fill=FIRE)
        ext_rec.append({"bbox": list(bb), "occluded": False})
    # legend + scale bar
    ly = OY + Hc * CELL + 34
    d.rectangle([OX, ly - 8, OX + 16, ly + 8], fill=FIRE)
    text(OX + 24 + 62, ly, "Fire extinguisher", 14, "legend")
    d.rectangle([OX + 190, ly - 6, OX + 214, ly + 6], fill=GREEN)
    text(OX + 222 + 18, ly, "Exit", 14, "legend")
    d.rectangle([OX + 290, ly - 8, OX + 314, ly + 8], fill=BLOCK)
    d.line([(OX + 290, ly - 8), (OX + 314, ly + 8)], fill=INK, width=2)
    d.line([(OX + 290, ly + 8), (OX + 314, ly - 8)], fill=INK, width=2)
    text(OX + 322 + 44, ly, "Blocked door", 14, "legend")
    scale_bar = None
    if "scale_bar" not in hide:
        by = ly + 40
        bx0, bx1 = OX, OX + BAR_CELLS * CELL
        d.line([(bx0, by), (bx1, by)], fill=INK, width=3)
        for xx in (bx0, bx1):
            d.line([(xx, by - 7), (xx, by + 7)], fill=INK, width=3)
        label = f"{BAR_CELLS * spec['m_per_cell']:g} m"
        text(bx1 + 30, by, label, 16, "scale_label", bold=True)
        text(bx0 + 30, by - 18, "Scale", 13, "scale_word")
        scale_bar = {"px": float(bx1 - bx0), "label": label}
    geom = {"canvas": [W, H], "texts": texts, "rooms": rooms_rec, "doors": doors_rec, "exits": exits_rec,
            "extinguishers": ext_rec, "scale_bar": scale_bar, "occluders": occluders}
    return Rendered(img, geom)
