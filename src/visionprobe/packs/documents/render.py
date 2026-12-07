"""PIL renderer for fictional invoices, account statements and shipping manifests.

Every drawn text item is recorded with a *role* (``amt:3``, ``bal:0``, ``total`` ...) so V2 can re-derive
answers from what is on the page and V5 / abstention checks can verify what is (not) visible.
Canvas size and table area are fixed, so the image size never leaks the number of rows.
"""
from __future__ import annotations

from PIL import Image, ImageDraw

from ...core.fonts import get_font
from ...core.pack import Rendered, text_record
from .logic import MAX_ROWS, fmt, hidden_roles, inv_view, man_view, role_hidden, stmt_view

W, H = 860, 760
INK = (25, 25, 25)
OCC = (74, 74, 74)
RULE = (205, 208, 214)
TEAL = (22, 92, 110)
TOP = 236          # y of first row top
RH = 30            # row height
TABLE_BOTTOM = TOP + MAX_ROWS * RH
X0, X1 = 30, 830


def render_doc(spec: dict, seed: int) -> Rendered:
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    kind = spec["kind"]
    hide = spec.get("hide", [])
    roles, tail = hidden_roles(spec, hide)
    texts: list[dict] = []
    occluders: list[dict] = []

    def put(x, cy, s, size, role, bold=False, align="l", fill=INK, **meta):
        f = get_font(size, bold=bold)
        b = d.textbbox((0, 0), s, font=f)
        w, h = b[2] - b[0], b[3] - b[1]
        x0 = x if align == "l" else (x - w if align == "r" else x - w / 2)
        y0 = cy - h / 2
        bb = (x0, y0, x0 + w, y0 + h)
        if role_hidden(role, roles, tail):
            if tail is not None and ":" in role and not (role in roles or role.split(":")[0] + ":*" in roles):
                return bb  # covered by the tail box, drawn later
            box = (bb[0] - 4, bb[1] - 4, bb[2] + 4, bb[3] + 4)
            d.rectangle(box, fill=OCC)
            occluders.append({"role": role, "bbox": [round(v, 2) for v in box]})
            return bb
        d.text((x0 - b[0], y0 - b[1]), s, font=f, fill=fill)
        texts.append(text_record(s, bb, size, role, **meta))
        return bb

    # ------------------------------------------------------------------ headers
    if kind == "invoice":
        put(X0, 40, spec["vendor"], 26, "vendor", bold=True, fill=TEAL)
        put(X1, 40, "INVOICE", 26, "title", bold=True, align="r")
        put(X0, 84, f"Invoice no. {spec['inv_no']}", 16, "meta")
        put(X0, 110, f"Date: {spec['date']}", 16, "meta")
        put(X1, 84, "Bill to: SAMPLE CUSTOMER", 16, "meta", align="r")
        put(X1, 110, "(fictional document)", 14, "meta", align="r")
        cols = [("#", X0 + 4, "l"), ("Description", X0 + 50, "l"), ("Qty", 520, "r"), ("Unit price (USD)", 670, "r"), ("Amount (USD)", X1 - 6, "r")]
    elif kind == "statement":
        put(X0, 40, spec["bank"], 26, "vendor", bold=True, fill=TEAL)
        put(X1, 40, "ACCOUNT STATEMENT", 24, "title", bold=True, align="r")
        put(X0, 84, "Account: SAMPLE ACCOUNT 0000-0000", 16, "meta")
        put(X0, 110, f"Period: {spec['period']}", 16, "meta")
        put(X1, 84, "All amounts in USD", 16, "meta", align="r")
        put(X1, 110, "(fictional document)", 14, "meta", align="r")
        cols = [("Date", X0 + 4, "l"), ("Description", X0 + 120, "l"), ("Debit", 540, "r"), ("Credit", 670, "r"), ("Balance", X1 - 6, "r")]
    else:
        put(X0, 40, spec["carrier"], 26, "vendor", bold=True, fill=TEAL)
        put(X1, 40, "SHIPPING MANIFEST", 24, "title", bold=True, align="r")
        put(X0, 84, f"Manifest ref. {spec['ref']}", 16, "meta")
        put(X0, 110, "Consignor: SAMPLE WAREHOUSE (fictional)", 16, "meta")
        put(X1, 84, f"Vehicle limit: {spec['limit']:,} kg", 18, "limit", bold=True, align="r")
        cols = [("SKU", X0 + 4, "l"), ("Description", X0 + 120, "l"), ("Qty", 520, "r"), ("Unit kg", 640, "r"), ("Row kg", X1 - 6, "r")]
    hy = TOP - 22
    for name, x, al in cols:
        put(x, hy, name, 15, "hdr", bold=True, align=al)
    d.line([(X0, TOP - 6), (X1, TOP - 6)], fill=INK, width=2)

    # ------------------------------------------------------------------ rows
    n_vis = len(spec["items"] if kind == "invoice" else spec["rows"])
    if kind == "invoice":
        v = inv_view(spec)
        data = [(it["desc"], str(it["qty"]), fmt(it["price"]), fmt(v["lines"][k]["amt"])) for k, it in enumerate(spec["items"])]
    elif kind == "statement":
        v = stmt_view(spec)
    else:
        v = man_view(spec)
    for k in range(n_vis):
        cy = TOP + k * RH + RH / 2
        if kind == "invoice":
            desc, q, p, a = data[k]
            put(cols[0][1], cy, str(k + 1), 15, f"idx:{k}")
            put(cols[1][1], cy, desc, 15, f"desc:{k}")
            put(cols[2][1], cy, q, 15, f"qty:{k}", align="r")
            put(cols[3][1], cy, p, 15, f"price:{k}", align="r")
            put(cols[4][1], cy, a, 15, f"amt:{k}", align="r")
        elif kind == "statement":
            r, vr = spec["rows"][k], v["rows"][k]
            put(cols[0][1], cy, r["date"], 15, f"date:{k}")
            put(cols[1][1], cy, r["desc"], 15, f"desc:{k}")
            col_x = cols[2][1] if r["delta"] < 0 else cols[3][1]
            put(col_x, cy, fmt(abs(r["delta"])), 15, f"delta:{k}", align="r", side="debit" if r["delta"] < 0 else "credit")
            put(cols[4][1], cy, fmt(vr["bal"]), 15, f"bal:{k}", align="r")
        else:
            r = spec["rows"][k]
            put(cols[0][1], cy, r["sku"], 15, f"sku:{k}")
            put(cols[1][1], cy, r["desc"], 15, f"desc:{k}")
            put(cols[2][1], cy, str(r["qty"]), 15, f"mqty:{k}", align="r")
            put(cols[3][1], cy, str(r["unit"]), 15, f"unit:{k}", align="r")
            put(cols[4][1], cy, f"{v['rows'][k]['w']:,}", 15, f"rowkg:{k}", align="r")
        if tail is None or k < tail:
            yb = TOP + (k + 1) * RH - 1
            d.line([(X0, yb), (X1, yb)], fill=RULE, width=1)
    if tail is not None:
        box = (X0 - 2, TOP + tail * RH, X1 + 2, TABLE_BOTTOM)
        d.rectangle(box, fill=OCC)
        occluders.append({"role": f"tail:{tail}", "bbox": list(box)})

    # ------------------------------------------------------------------ footer block (fixed position)
    fy = TABLE_BOTTOM + 34
    if kind == "invoice":
        put(620, fy, "Subtotal", 16, "label", align="r")
        put(X1 - 6, fy, f"${fmt(v['subtotal'])}", 16, "subtotal", align="r")
        put(620, fy + 30, f"Tax ({spec['tax_pct']}%)", 16, "label", align="r")
        put(X1 - 6, fy + 30, f"${fmt(v['tax'])}", 16, "tax", align="r")
        put(620, fy + 62, "Total due", 18, "label", bold=True, align="r")
        put(X1 - 6, fy + 62, f"${fmt(v['total'])}", 18, "total", bold=True, align="r")
    elif kind == "statement":
        put(X0 + 4, fy, "Opening balance", 16, "label")
        put(300, fy, f"${fmt(v['opening'])}", 16, "opening", align="r")
        put(X0 + 4, fy + 30, "Closing balance", 16, "label", bold=True)
        put(300, fy + 30, f"${fmt(v['closing'])}", 16, "closing", bold=True, align="r")
    else:
        put(X0 + 4, fy, "Weights are in kilograms. Row kg = Qty x Unit kg.", 14, "label")
    put(W / 2, H - 22, "Synthetic sample for AI evaluation. Not a real document.", 13, "footer", align="c", decorative=True)

    geom = {"canvas": [W, H], "texts": texts, "occluders": occluders, "table": {"top": TOP, "rh": RH, "bottom": TABLE_BOTTOM, "x0": X0, "x1": X1},
            "n_rows_drawn": n_vis if tail is None else tail}
    return Rendered(img, geom)
