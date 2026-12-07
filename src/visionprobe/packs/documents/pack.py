"""Structured documents pack: invoices, account statements and shipping manifests (fictional).

Measures reading, cross-field consistency checking and arithmetic over business documents. All parties,
accounts and numbers are synthetic; no real company or person is depicted.
"""
from __future__ import annotations

import random

import cv2
import numpy as np

from ...core.answers import answers_equal
from ...core.pack import DomainPack, Rendered
from .logic import hidden_roles, stmt_view
from .render import RULE, TABLE_BOTTOM, TOP, X0, X1, render_doc
from .templates import ALL_TEMPLATES

VENDORS = ["Larkspur Supply Co.", "Quillon Freight Ltd.", "Marrowfield Parts", "Tessaly Industrial", "Ombra Wholesale", "Kelvane Trading"]
BANKS = ["Harrowgate Credit Union", "Pellmere Savings", "Oriel Community Bank", "Brightfen Trust"]
CARRIERS = ["Northgale Haulage", "Sandrel Logistics", "Vexholm Transport", "Aldermoor Cargo"]
ITEMS = ["Steel bracket", "Copper fitting", "Rubber gasket", "Hex bolt pack", "Pipe clamp", "Wire spool", "Valve seal", "Mounting plate",
         "Cable tie box", "Spring washer", "Brass nozzle", "Paint tin", "Glove pair", "Filter cartridge", "Hose coupling", "Bearing set",
         "Door hinge", "Lamp holder", "Fuse pack", "Drill bit set", "Adhesive tube", "Foam strip", "Anchor bolt", "Sealant tube"]
TXNS = ["Grocery purchase", "Utility payment", "Salary credit", "Transfer received", "Fuel purchase", "Pharmacy purchase", "Rent payment",
        "Refund credited", "Cafe purchase", "Online order", "Insurance premium", "Cash deposit", "Bookshop purchase", "Transit pass"]
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
NROWS = {1: (3, 5), 2: (5, 8), 3: (8, 12)}


class DocumentsPack(DomainPack):
    name = "documents"
    title = "Structured documents (invoices, statements, manifests)"
    domains = ("finance and logistics paperwork",)
    risk_weight = 2.0
    risk_rationale = ("Automating document checks (totals, cross-field consistency, limits) drives payments and compliance "
                      "decisions; a silently wrong total or a missed inconsistent line has direct financial consequences.")

    def templates(self):
        return [t() for t in ALL_TEMPLATES]

    def generate_spec(self, rng: random.Random, difficulty: int) -> dict:
        kind = rng.choice(["invoice", "invoice", "statement", "manifest"])
        n = rng.randint(*NROWS[difficulty])
        base = {"pack": "documents", "kind": kind, "difficulty": difficulty, "hide": []}
        if kind == "invoice":
            descs = rng.sample(ITEMS, n)
            items = []
            for dsc in descs:
                items.append({"desc": dsc, "qty": rng.randint(1, 40), "price": 5 * rng.randint(30, 1900), "bad": 0})
            if rng.random() < 0.5:
                it = items[rng.randrange(n)]
                mag = rng.choice([50, 100, 250, 500, 1000, 1500])
                sgn = rng.choice([-1, 1])
                if it["qty"] * it["price"] + sgn * mag <= 0:
                    sgn = 1
                it["bad"] = sgn * mag
            return {**base, "vendor": rng.choice(VENDORS), "inv_no": f"INV-2026-{rng.randint(1000, 9999)}",
                    "date": f"2026-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}", "items": items,
                    "tax_pct": rng.choice([5, 6, 8, 10, 12]),
                    "total_adj": rng.choice([-1, 1]) * rng.choice([500, 1000, 2500]) if rng.random() < 0.35 else 0}
        if kind == "statement":
            opening = rng.randint(150000, 900000)
            rows, bal = [], opening
            days = sorted(rng.sample(range(1, 29), n))
            mon = MONTHS[rng.randrange(12)]
            for dd in days:
                debit = rng.random() < 0.6
                amt = 5 * rng.randint(300, 24000) if debit else 5 * rng.randint(2000, 40000)
                delta = -amt if debit else amt
                if bal + delta < 0:
                    delta = abs(delta)
                bal += delta
                rows.append({"date": f"{dd:02d} {mon}", "desc": rng.choice(TXNS), "delta": delta, "err": 0})
            if rng.random() < 0.5:
                rows[rng.randrange(n)]["err"] = rng.choice([-1, 1]) * rng.choice([90, 100, 900, 1000, 5000])
            s = {**base, "bank": rng.choice(BANKS), "period": f"{mon} 2026", "opening": opening, "rows": rows}
            assert min(r["true"] for r in stmt_view(s)["rows"]) >= 0
            return s
        rows = []
        skus = rng.sample(range(100, 999), n)
        for k, dsc in enumerate(rng.sample(ITEMS, n)):
            rows.append({"sku": f"KX-{skus[k]}", "desc": dsc, "qty": rng.randint(1, 60), "unit": rng.randint(1, 80)})
        total = sum(r["qty"] * r["unit"] for r in rows)
        limit = int(round(total * rng.choice([0.7, 0.85, 1.15, 1.3]) / 50.0) * 50) or 50
        return {**base, "carrier": rng.choice(CARRIERS), "ref": f"MF-{rng.randint(10000, 99999)}", "limit": limit, "rows": rows}

    def render(self, spec: dict, seed: int) -> Rendered:
        return render_doc(spec, seed)

    # ---------------------------------------------------------------- verifier hooks
    def evidence_absent(self, spec, geom, hide_key):
        if "," in hide_key:
            return all(self.evidence_absent(spec, geom, k) for k in hide_key.split(","))
        roles, tail = hidden_roles(spec, [hide_key])
        drawn = {t["role"] for t in geom["texts"]}
        occ = {o["role"] for o in geom["occluders"]}
        if tail is not None:
            return f"tail:{tail}" in occ and not any(r for r in drawn if ":" in r and r.split(":")[1].isdigit() and int(r.split(":")[1]) >= tail)
        for r in roles:
            if r.endswith(":*"):
                pre = r[:-1]
                if any(x.startswith(pre) for x in drawn) or not any(x.startswith(pre) for x in occ):
                    return False
            elif r in drawn or r not in occ:
                return False
        return True

    def cv_check(self, image, spec, template, params):
        """Count table rows from the pixel-exact row-rule colour (independent of any text)."""
        if template.id != "doc_count_rows":
            return None
        arr = np.asarray(image.convert("RGB")).astype(int)
        band = arr[TOP:TABLE_BOTTOM, X0 + 5:X1 - 5]
        m = (np.abs(band - np.array(RULE)).max(axis=2) <= 1)
        full = m.mean(axis=1) >= 0.9
        n, prev = 0, False
        for f in full:
            if f and not prev:
                n += 1
            prev = bool(f)
        return answers_equal("integer", n, template.solve_primary(spec, params))
