"""Money handling and the derived *views* of document specs.

Specs store only primitive facts (integer cents, integer kg, injected error terms). Everything a document
*prints* is derived here, once, so the renderer and the primary solvers agree on what is printed; the
independent second solvers re-derive the answers from the *formatted strings* with ``Decimal``.
"""
from __future__ import annotations

import re
from decimal import Decimal

MAX_ROWS = 12


def fmt(c: int) -> str:
    """Integer cents -> '1,234.56' (no currency sign)."""
    sign = "-" if c < 0 else ""
    c = abs(int(c))
    return f"{sign}{c // 100:,}.{c % 100:02d}"


def parse_money(s: str) -> int:
    """'$1,234.56' / '1,234.56' -> cents (exact, via Decimal)."""
    t = re.sub(r"[^\d.\-]", "", s)
    return int((Decimal(t) * 100).to_integral_value())


def inv_view(spec: dict) -> dict:
    lines = []
    for it in spec["items"]:
        true = it["qty"] * it["price"]
        lines.append({"qty": it["qty"], "price": it["price"], "true": true, "amt": true + it.get("bad", 0)})
    subtotal = sum(l["true"] for l in lines)
    tax = (subtotal * spec["tax_pct"] + 50) // 100
    return {"lines": lines, "subtotal": subtotal, "tax": tax, "total": subtotal + tax + spec.get("total_adj", 0)}


def stmt_view(spec: dict) -> dict:
    bal = spec["opening"]
    rows = []
    for r in spec["rows"]:
        bal += r["delta"]
        rows.append({"delta": r["delta"], "true": bal, "bal": bal + r.get("err", 0)})
    return {"rows": rows, "opening": spec["opening"], "closing": bal}


def man_view(spec: dict) -> dict:
    return {"rows": [{"qty": r["qty"], "unit": r["unit"], "w": r["qty"] * r["unit"]} for r in spec["rows"]]}


def hidden_roles(spec: dict, hide: list[str] | set[str]) -> tuple[set[str], int | None]:
    """(set of hidden text roles / role prefixes ending with ':*', first hidden row index of a ``tail`` hide)."""
    roles: set[str] = set()
    tail = None
    kind = spec["kind"]
    for key in hide:
        if key.startswith("row:"):
            k = key.split(":")[1]
            names = ("qty", "price", "amt") if kind == "invoice" else ("mqty", "unit", "rowkg")
            roles |= {f"{n}:{k}" for n in names}
        elif key == "totals":
            roles |= {"subtotal", "tax", "total"}
        elif key == "col:bal":
            roles.add("bal:*")
        elif key.startswith("tail:"):
            tail = int(key.split(":")[1])
        else:
            roles.add(key)  # amt:k, bal:k, delta:k, subtotal, total, limit, closing, opening ...
    return roles, tail


def role_hidden(role: str, roles: set[str], tail: int | None) -> bool:
    if role in roles:
        return True
    if ":" in role and role.split(":")[0] + ":*" in roles:
        return True
    if tail is not None and ":" in role:
        try:
            return int(role.split(":")[1]) >= tail
        except ValueError:
            return False
    return False
