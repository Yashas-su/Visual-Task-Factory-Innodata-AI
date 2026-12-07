"""Question templates for the structured-documents pack (all documents are fictional)."""
from __future__ import annotations

import copy
import random
import re
from decimal import ROUND_HALF_UP, Decimal

from ...core.pack import SubQ, TemplateDef
from .logic import fmt, inv_view, man_view, parse_money, stmt_view

D = Decimal


# ---------------------------------------------------------------- helpers over drawn geometry
def _txt(geom: dict, role: str) -> str:
    for t in geom["texts"]:
        if t["role"] == role:
            return t["text"]
    raise ValueError(f"role {role!r} not drawn")


def _rows(geom: dict, prefix: str) -> dict[int, str]:
    out = {}
    for t in geom["texts"]:
        m = re.fullmatch(re.escape(prefix) + r":(\d+)", t["role"])
        if m:
            out[int(m.group(1))] = t["text"]
    return out


def _plain(c: int) -> str:
    return fmt(c).replace(",", "")


def _digits(s: str) -> int:
    return int(re.sub(r"[^\d]", "", s))


def _money_dec(cents: int) -> Decimal:
    return D(cents) / 100


class DocTemplate(TemplateDef):
    kinds: tuple[str, ...] = ("invoice",)

    def applicable(self, spec):
        return spec["kind"] in self.kinds

    def features(self, spec, p):
        n = len(spec["items"] if spec["kind"] == "invoice" else spec["rows"])
        return {"kind": spec["kind"], "n_rows": n}

    def n_rows(self, spec):
        return len(spec["items"] if spec["kind"] == "invoice" else spec["rows"])

    def subquestions(self, spec, p):
        k = int(p.get("k", 0)) % self.n_rows(spec)
        kind = spec["kind"]
        if kind == "invoice":
            return [SubQ(f"What is the printed Amount (USD) on line {k + 1}? Give the number only.", "numeric",
                         inv_view(spec)["lines"][k]["amt"] / 100, {"abs": 0.005})]
        if kind == "statement":
            return [SubQ(f"What is the printed Balance (USD) on row {k + 1}? Give the number only.", "numeric",
                         stmt_view(spec)["rows"][k]["bal"] / 100, {"abs": 0.005})]
        return [SubQ(f"What is the Row kg value on row {k + 1}? Give the number only.", "numeric",
                     float(man_view(spec)["rows"][k]["w"]), {"abs": 0.0})]

    def _pick_k(self, spec, rng):
        return rng.randrange(self.n_rows(spec))


# ================================================================ invoice
class InvTotal(DocTemplate):
    id = "inv_total"
    primary = "perception"
    answer_type = "numeric"
    abstain_hide = ("totals",)
    numeric_range = (0.0, 60000.0)

    def instantiate(self, spec, rng):
        return {"k": 0}

    def question(self, spec, p):
        return "What is the Total due printed on this invoice, in USD? Give the number only."

    def tolerance(self, spec, p):
        return {"abs": 0.005}

    def solve_primary(self, spec, p):
        return inv_view(spec)["total"] / 100

    def solve_secondary(self, spec, p):
        sub = sum(D(it["qty"]) * D(it["price"]) for it in spec["items"]) / 100
        tax = (sub * spec["tax_pct"] / 100).quantize(D("0.01"), rounding=ROUND_HALF_UP)
        return float(sub + tax + D(spec.get("total_adj", 0)) / 100)

    def solve_geometry(self, spec, geom, p):
        return parse_money(_txt(geom, "total")) / 100

    def hide_key(self, spec, p):
        return "totals"

    def edits(self, spec, p, rng):
        out = []
        for adj in (500, -500, 1000, 2500):
            s2 = copy.deepcopy(spec)
            s2["total_adj"] = spec.get("total_adj", 0) + adj
            out.append((f"total_adj+{adj}", s2))
        rng.shuffle(out)
        return out[:3]


class InvSumLines(DocTemplate):
    id = "inv_sum_lines"
    primary = "quantitative"
    secondary = ("perception",)
    answer_type = "numeric"
    multistep = True
    abstain_hide = ("row", "totals")
    numeric_range = (0.0, 60000.0)

    def instantiate(self, spec, rng):
        return {"k": self._pick_k(spec, rng)}

    def question(self, spec, p):
        return ("Add up the line amounts printed in the Amount column (before tax), exactly as shown. "
                "What is the sum, in USD? Give the number only.")

    def tolerance(self, spec, p):
        return {"abs": 0.005}

    def solve_primary(self, spec, p):
        return sum(l["amt"] for l in inv_view(spec)["lines"]) / 100

    def solve_secondary(self, spec, p):
        return float(sum(D(it["qty"]) * D(it["price"]) + D(it.get("bad", 0)) for it in spec["items"]) / 100)

    def solve_geometry(self, spec, geom, p):
        return sum(parse_money(s) for s in _rows(geom, "amt").values()) / 100

    def hide_key(self, spec, p):
        return f"row:{p['k']},totals"

    def edits(self, spec, p, rng):
        out = []
        for k in rng.sample(range(len(spec["items"])), min(3, len(spec["items"]))):
            s2 = copy.deepcopy(spec)
            s2["items"][k]["qty"] += 1
            out.append((f"qty+1@{k}", s2))
        return out


def _bad_index(spec) -> int:
    for k, it in enumerate(spec["items"]):
        if it.get("bad", 0) != 0:
            return k
    return -1


class InvBadLine(DocTemplate):
    id = "inv_bad_line"
    primary = "integrity"
    secondary = ("quantitative", "perception")
    answer_type = "integer"
    multistep = True
    abstain_hide = ("amt",)
    int_range = (0, 12)

    def instantiate(self, spec, rng):
        b = _bad_index(spec)
        return {"k": b if b >= 0 else self._pick_k(spec, rng)}

    def question(self, spec, p):
        return ("For every line, Qty x Unit price should equal the printed Amount. Which line number (1, 2, 3, ...) has a "
                "printed Amount that does not match? Answer 0 if every line matches. Give the number only.")

    def solve_primary(self, spec, p):
        for k, l in enumerate(inv_view(spec)["lines"]):
            if l["qty"] * l["price"] != l["amt"]:
                return k + 1
        return 0

    def solve_secondary(self, spec, p):
        hits = [k + 1 for k, it in enumerate(spec["items"])
                if D(_plain(it["qty"] * it["price"] + it.get("bad", 0))) != D(it["qty"]) * D(_plain(it["price"]))]
        return hits[0] if hits else 0

    def solve_geometry(self, spec, geom, p):
        q, pr, am = _rows(geom, "qty"), _rows(geom, "price"), _rows(geom, "amt")
        for k in sorted(am):
            if _digits(q[k]) * parse_money(pr[k]) != parse_money(am[k]):
                return k + 1
        return 0

    def hide_key(self, spec, p):
        return f"amt:{p['k']}"

    def edits(self, spec, p, rng):
        out = []
        b = _bad_index(spec)
        if b >= 0:
            s2 = copy.deepcopy(spec)
            s2["items"][b]["bad"] = 0
            out.append(("fix_bad_line", s2))
            others = [k for k in range(len(spec["items"])) if k != b]
            if others:
                s3 = copy.deepcopy(spec)
                k2 = rng.choice(others)
                s3["items"][k2]["bad"], s3["items"][b]["bad"] = s3["items"][b]["bad"], 0
                out.append((f"move_bad_line->{k2}", s3))
        else:
            for k in rng.sample(range(len(spec["items"])), min(3, len(spec["items"]))):
                s2 = copy.deepcopy(spec)
                s2["items"][k]["bad"] = rng.choice([-1, 1]) * rng.choice([100, 500, 1000])
                out.append((f"inject_bad@{k}", s2))
        return out


class InvSubtotalOk(DocTemplate):
    id = "inv_subtotal_ok"
    primary = "integrity"
    secondary = ("quantitative",)
    answer_type = "boolean"
    multistep = True
    abstain_hide = ("subtotal",)

    def instantiate(self, spec, rng):
        return {"k": self._pick_k(spec, rng)}

    def question(self, spec, p):
        return "Is the printed Subtotal equal to the sum of the printed line amounts? Answer yes or no."

    def solve_primary(self, spec, p):
        v = inv_view(spec)
        return sum(l["amt"] for l in v["lines"]) == v["subtotal"]

    def solve_secondary(self, spec, p):
        s_lines = sum(D(it["qty"]) * D(it["price"]) + D(it.get("bad", 0)) for it in spec["items"])
        s_true = sum(D(it["qty"]) * D(it["price"]) for it in spec["items"])
        return s_lines == s_true

    def solve_geometry(self, spec, geom, p):
        return sum(parse_money(s) for s in _rows(geom, "amt").values()) == parse_money(_txt(geom, "subtotal"))

    def hide_key(self, spec, p):
        return "subtotal"

    def edits(self, spec, p, rng):
        out = []
        b = _bad_index(spec)
        if b >= 0:
            s2 = copy.deepcopy(spec)
            s2["items"][b]["bad"] = 0
            out.append(("fix_bad_line", s2))
        else:
            for k in rng.sample(range(len(spec["items"])), min(3, len(spec["items"]))):
                s2 = copy.deepcopy(spec)
                s2["items"][k]["bad"] = rng.choice([-1, 1]) * rng.choice([100, 500, 1000])
                out.append((f"inject_bad@{k}", s2))
        return out


class InvTotalOk(DocTemplate):
    id = "inv_total_ok"
    primary = "integrity"
    secondary = ("quantitative",)
    answer_type = "boolean"
    multistep = True
    abstain_hide = ("total",)

    def instantiate(self, spec, rng):
        return {"k": 0}

    def question(self, spec, p):
        return "Is the printed Total due equal to the printed Subtotal plus the printed Tax? Answer yes or no."

    def solve_primary(self, spec, p):
        v = inv_view(spec)
        return v["subtotal"] + v["tax"] == v["total"]

    def solve_secondary(self, spec, p):
        return spec.get("total_adj", 0) == 0

    def solve_geometry(self, spec, geom, p):
        return parse_money(_txt(geom, "subtotal")) + parse_money(_txt(geom, "tax")) == parse_money(_txt(geom, "total"))

    def hide_key(self, spec, p):
        return "total"

    def edits(self, spec, p, rng):
        out = []
        s2 = copy.deepcopy(spec)
        s2["total_adj"] = 0 if spec.get("total_adj", 0) else rng.choice([-1, 1]) * rng.choice([500, 1000, 2500])
        out.append(("toggle_total_adj", s2))
        return out


# ---------------------------------------------------------------- threshold counting (rows over a limit)
class _Over(DocTemplate):
    answer_type = "integer"
    int_range = (0, 12)
    unit_scale = 100          # cents per displayed unit (1 for kg)
    nice = 100

    def values(self, spec) -> list[tuple[int, int]]:
        raise NotImplementedError

    def set_value(self, spec, k, new):
        raise NotImplementedError

    def hide_for(self, spec, k) -> str:
        raise NotImplementedError

    def _show(self, t: int) -> str:
        return f"${t / 100:,.2f}"

    def instantiate(self, spec, rng):
        vals = self.values(spec)
        uniq = sorted({v for _, v in vals})
        if len(uniq) < 2:
            return None
        mm = 2 * self.unit_scale if self.unit_scale == 100 else 2
        opts = [i for i in range(len(uniq) - 1) if uniq[i + 1] - uniq[i] >= 2 * mm + 1]
        if not opts:
            return None
        i = rng.choice(opts)
        lo, hi = uniq[i], uniq[i + 1]
        mid = (lo + hi) // 2
        T = (mid // self.nice) * self.nice
        if not (lo + mm <= T <= hi - mm):
            T = mid
        if not (lo + mm <= T <= hi - mm):
            return None
        k = rng.choice([kk for kk, _ in vals])
        return {"T": T, "k": k}

    def margin_ok(self, spec, p):
        mm = 2 * self.unit_scale if self.unit_scale == 100 else 2
        return (all(abs(v - p["T"]) >= mm for _, v in self.values(spec)), "threshold too close to a value")

    def solve_primary(self, spec, p):
        return sum(1 for _, v in self.values(spec) if v > p["T"])

    def hide_key(self, spec, p):
        return self.hide_for(spec, p["k"])

    def edits(self, spec, p, rng):
        out = []
        mm = 2 * self.unit_scale if self.unit_scale == 100 else 2
        vals = self.values(spec)
        for k, v in rng.sample(vals, min(len(vals), 4)):
            new = p["T"] - 3 * mm if v > p["T"] else p["T"] + 3 * mm
            if new <= 0:
                continue
            s2 = self.set_value(spec, k, new)
            if s2 is not None:
                out.append((f"cross_threshold@{k}", s2))
        return out


class InvRowsOver(_Over):
    id = "inv_rows_over"
    primary = "quantitative"
    secondary = ("perception",)
    abstain_hide = ("row", "totals")
    kinds = ("invoice",)

    def values(self, spec):
        return [(k, l["amt"]) for k, l in enumerate(inv_view(spec)["lines"])]

    def set_value(self, spec, k, new):
        s2 = copy.deepcopy(spec)
        it = s2["items"][k]
        it["bad"] = new - it["qty"] * it["price"]
        return s2

    def hide_for(self, spec, k):
        return f"row:{k},totals"

    def question(self, spec, p):
        return f"How many line items have a printed Amount greater than ${p['T'] / 100:,.2f}? Give the number only."

    def solve_secondary(self, spec, p):
        T = D(p["T"]) / 100
        return len([1 for it in spec["items"] if D(it["qty"]) * D(it["price"]) / 100 + D(it.get("bad", 0)) / 100 > T])

    def solve_geometry(self, spec, geom, p):
        return sum(1 for s in _rows(geom, "amt").values() if parse_money(s) > p["T"])


class StmtRowsOver(_Over):
    id = "stmt_rows_over"
    primary = "quantitative"
    secondary = ("perception",)
    abstain_hide = ("col", "closing", "delta")
    kinds = ("statement",)

    def values(self, spec):
        return [(k, -r["delta"]) for k, r in enumerate(spec["rows"]) if r["delta"] < 0]

    def set_value(self, spec, k, new):
        s2 = copy.deepcopy(spec)
        s2["rows"][k]["delta"] = -new
        if min(r["true"] for r in stmt_view(s2)["rows"]) < 0:
            return None
        return s2

    def hide_for(self, spec, k):
        return f"col:bal,closing,delta:{k}"

    def question(self, spec, p):
        return f"How many debit transactions are larger than ${p['T'] / 100:,.2f}? Give the number only."

    def solve_secondary(self, spec, p):
        T = D(p["T"]) / 100
        return len([r for r in spec["rows"] if r["delta"] < 0 and D(-r["delta"]) / 100 > T])

    def solve_geometry(self, spec, geom, p):
        n = 0
        for t in geom["texts"]:
            if t["role"].startswith("delta:") and t["meta"].get("side") == "debit" and parse_money(t["text"]) > p["T"]:
                n += 1
        return n


class ManRowsOver(_Over):
    id = "man_rows_over"
    primary = "quantitative"
    secondary = ("perception",)
    abstain_hide = ("row",)
    kinds = ("manifest",)
    unit_scale = 1
    nice = 5

    def values(self, spec):
        return [(k, w["w"]) for k, w in enumerate(man_view(spec)["rows"])]

    def set_value(self, spec, k, new):
        s2 = copy.deepcopy(spec)
        u = s2["rows"][k]["unit"]
        s2["rows"][k]["qty"] = max(1, round(new / u))
        return s2

    def hide_for(self, spec, k):
        return f"row:{k}"

    def _show(self, t):
        return f"{t:,} kg"

    def question(self, spec, p):
        return f"How many rows have a Row kg value greater than {p['T']:,} kg? Give the number only."

    def solve_secondary(self, spec, p):
        return len([1 for r in spec["rows"] if D(r["qty"]) * D(r["unit"]) > D(p["T"])])

    def solve_geometry(self, spec, geom, p):
        return sum(1 for s in _rows(geom, "rowkg").values() if _digits(s) > p["T"])


# ================================================================ statement
class StmtBadBalance(DocTemplate):
    id = "stmt_bad_balance"
    primary = "integrity"
    secondary = ("quantitative", "perception")
    answer_type = "integer"
    multistep = True
    kinds = ("statement",)
    abstain_hide = ("bal",)
    int_range = (0, 12)

    def _bad(self, spec):
        for k, r in enumerate(spec["rows"]):
            if r.get("err", 0):
                return k
        return -1

    def instantiate(self, spec, rng):
        b = self._bad(spec)
        return {"k": b if b >= 0 else self._pick_k(spec, rng)}

    def question(self, spec, p):
        return ("Start from the Opening balance and apply each Debit (subtract) and Credit (add) in order. Which row number "
                "(1, 2, 3, ...) has a printed Balance that is wrong? Answer 0 if every Balance is correct. Give the number only.")

    def solve_primary(self, spec, p):
        for k, r in enumerate(stmt_view(spec)["rows"]):
            if r["bal"] != r["true"]:
                return k + 1
        return 0

    def solve_secondary(self, spec, p):
        run = D(_plain(spec["opening"]))
        for k, r in enumerate(spec["rows"]):
            run += D(_plain(r["delta"]))
            printed = D(_plain(stmt_view(spec)["rows"][k]["bal"]))
            if printed != run:
                return k + 1
        return 0

    def solve_geometry(self, spec, geom, p):
        run = parse_money(_txt(geom, "opening"))
        bal = _rows(geom, "bal")
        delta = {int(t["role"].split(":")[1]): t for t in geom["texts"] if t["role"].startswith("delta:")}
        for k in sorted(bal):
            amt = parse_money(delta[k]["text"])
            run += -amt if delta[k]["meta"]["side"] == "debit" else amt
            if parse_money(bal[k]) != run:
                return k + 1
        return 0

    def hide_key(self, spec, p):
        return f"bal:{p['k']}"

    def edits(self, spec, p, rng):
        out = []
        b = self._bad(spec)
        if b >= 0:
            s2 = copy.deepcopy(spec)
            s2["rows"][b]["err"] = 0
            out.append(("fix_bad_balance", s2))
        else:
            for k in rng.sample(range(len(spec["rows"])), min(3, len(spec["rows"]))):
                s2 = copy.deepcopy(spec)
                s2["rows"][k]["err"] = rng.choice([-1, 1]) * rng.choice([100, 900, 1000, 5000])
                out.append((f"inject_err@{k}", s2))
        return out


class StmtTotalDebits(DocTemplate):
    id = "stmt_total_debits"
    primary = "quantitative"
    secondary = ("perception",)
    answer_type = "numeric"
    multistep = True
    kinds = ("statement",)
    abstain_hide = ("col", "closing", "delta")
    numeric_range = (0.0, 20000.0)

    def instantiate(self, spec, rng):
        if not any(r["delta"] < 0 for r in spec["rows"]):
            return None
        return {"k": self._pick_k(spec, rng)}

    def question(self, spec, p):
        return "What is the total of all amounts in the Debit column, in USD? Give the number only."

    def tolerance(self, spec, p):
        return {"abs": 0.005}

    def solve_primary(self, spec, p):
        return sum(-r["delta"] for r in spec["rows"] if r["delta"] < 0) / 100

    def solve_secondary(self, spec, p):
        return float(sum(D(_plain(-r["delta"])) for r in spec["rows"] if r["delta"] < 0))

    def solve_geometry(self, spec, geom, p):
        return sum(parse_money(t["text"]) for t in geom["texts"]
                   if t["role"].startswith("delta:") and t["meta"].get("side") == "debit") / 100

    def hide_key(self, spec, p):
        return f"col:bal,closing,delta:{p['k']}"

    def edits(self, spec, p, rng):
        out = []
        deb = [k for k, r in enumerate(spec["rows"]) if r["delta"] < 0]
        for k in rng.sample(deb, min(3, len(deb))):
            s2 = copy.deepcopy(spec)
            s2["rows"][k]["delta"] -= 500
            out.append((f"debit+5@{k}", s2))
        return out


# ================================================================ manifest
class ManTotalWeight(DocTemplate):
    id = "man_total_weight"
    primary = "quantitative"
    secondary = ("perception",)
    answer_type = "numeric"
    multistep = True
    kinds = ("manifest",)
    abstain_hide = ("row",)
    numeric_range = (0.0, 20000.0)

    def instantiate(self, spec, rng):
        return {"k": self._pick_k(spec, rng)}

    def question(self, spec, p):
        return "What is the total weight of the whole manifest (sum of the Row kg column), in kg? Give the number only."

    def tolerance(self, spec, p):
        return {"abs": 0.0}

    def solve_primary(self, spec, p):
        return float(sum(r["w"] for r in man_view(spec)["rows"]))

    def solve_secondary(self, spec, p):
        return float(sum(D(r["qty"]) * D(r["unit"]) for r in spec["rows"]))

    def solve_geometry(self, spec, geom, p):
        return float(sum(_digits(s) for s in _rows(geom, "rowkg").values()))

    def hide_key(self, spec, p):
        return f"row:{p['k']}"

    def edits(self, spec, p, rng):
        out = []
        for k in rng.sample(range(len(spec["rows"])), min(3, len(spec["rows"]))):
            s2 = copy.deepcopy(spec)
            s2["rows"][k]["qty"] += 1
            out.append((f"qty+1@{k}", s2))
        return out


class ManOverLimit(DocTemplate):
    id = "man_over_limit"
    primary = "integrity"
    secondary = ("quantitative", "perception")
    answer_type = "boolean"
    multistep = True
    kinds = ("manifest",)
    abstain_hide = ("limit",)

    def instantiate(self, spec, rng):
        return {"k": self._pick_k(spec, rng)}

    def question(self, spec, p):
        return "Is the total weight of all rows greater than the Vehicle limit printed on the manifest? Answer yes or no."

    def margin_ok(self, spec, p):
        tot = sum(r["w"] for r in man_view(spec)["rows"])
        return abs(tot - spec["limit"]) >= 0.05 * spec["limit"], "total too close to limit"

    def solve_primary(self, spec, p):
        return sum(r["w"] for r in man_view(spec)["rows"]) > spec["limit"]

    def solve_secondary(self, spec, p):
        return sum(D(r["qty"]) * D(r["unit"]) for r in spec["rows"]) > D(spec["limit"])

    def solve_geometry(self, spec, geom, p):
        return sum(_digits(s) for s in _rows(geom, "rowkg").values()) > _digits(_txt(geom, "limit"))

    def hide_key(self, spec, p):
        return "limit"

    def edits(self, spec, p, rng):
        tot = sum(r["w"] for r in man_view(spec)["rows"])
        s2 = copy.deepcopy(spec)
        over = tot > spec["limit"]
        s2["limit"] = int(round(tot * (1.25 if over else 0.8) / 50.0) * 50)
        return [("flip_limit", s2)]


class ManHeaviest(DocTemplate):
    id = "man_heaviest"
    primary = "perception"
    secondary = ("quantitative",)
    answer_type = "categorical"
    kinds = ("manifest",)
    abstain_hide = ("row",)

    def _order(self, spec):
        return sorted(range(len(spec["rows"])), key=lambda k: -spec["rows"][k]["qty"] * spec["rows"][k]["unit"])

    def instantiate(self, spec, rng):
        return {"k": self._order(spec)[0]}

    def question(self, spec, p):
        return "Which SKU has the greatest Row kg value? Give the SKU code only."

    def choices(self, spec, p):
        return [r["sku"] for r in spec["rows"]]

    def margin_ok(self, spec, p):
        o = self._order(spec)
        w = [spec["rows"][k]["qty"] * spec["rows"][k]["unit"] for k in o]
        return w[0] >= 1.1 * w[1], "top two rows too close"

    def solve_primary(self, spec, p):
        best = max(man_view(spec)["rows"], key=lambda r: r["w"])
        return spec["rows"][man_view(spec)["rows"].index(best)]["sku"]

    def solve_secondary(self, spec, p):
        return max(spec["rows"], key=lambda r: D(r["qty"]) * D(r["unit"]))["sku"]

    def solve_geometry(self, spec, geom, p):
        w = _rows(geom, "rowkg")
        k = max(w, key=lambda i: _digits(w[i]))
        return _txt(geom, f"sku:{k}")

    def hide_key(self, spec, p):
        return f"row:{p['k']}"

    def edits(self, spec, p, rng):
        o = self._order(spec)
        out = []
        top_w = spec["rows"][o[0]]["qty"] * spec["rows"][o[0]]["unit"]
        for k in o[1:4]:
            s2 = copy.deepcopy(spec)
            r = s2["rows"][k]
            r["qty"] = max(1, int(top_w * 1.3 / r["unit"]) + 1)
            out.append((f"boost@{k}", s2))
        return out


# ================================================================ generic
class DocCountRows(DocTemplate):
    id = "doc_count_rows"
    primary = "perception"
    answer_type = "integer"
    kinds = ("invoice", "statement", "manifest")
    abstain_hide = ("tail",)
    int_range = (1, 12)

    def instantiate(self, spec, rng):
        n = self.n_rows(spec)
        return {"j": max(1, n // 2), "k": 0}

    def question(self, spec, p):
        what = {"invoice": "line items", "statement": "transactions", "manifest": "cargo rows"}[spec["kind"]]
        return f"How many {what} are listed in the table of this document? Give the number only."

    def solve_primary(self, spec, p):
        return self.n_rows(spec)

    def solve_secondary(self, spec, p):
        return len(spec["items"]) if "items" in spec else len(spec["rows"])

    def solve_geometry(self, spec, geom, p):
        return len({int(t["role"].split(":")[1]) for t in geom["texts"] if t["role"].startswith("desc:")})

    def hide_key(self, spec, p):
        return f"tail:{p['j']}"

    def edits(self, spec, p, rng):
        out = []
        key = "items" if spec["kind"] == "invoice" else "rows"
        if len(spec[key]) > 3:
            s2 = copy.deepcopy(spec)
            s2[key].pop()
            out.append(("drop_last_row", s2))
        return out


ALL_TEMPLATES = [InvTotal, InvSumLines, InvBadLine, InvSubtotalOk, InvTotalOk, InvRowsOver, StmtBadBalance,
                 StmtTotalDebits, StmtRowsOver, ManTotalWeight, ManOverLimit, ManRowsOver, ManHeaviest, DocCountRows]
