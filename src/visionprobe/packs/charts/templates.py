"""Question templates for the charts pack.

Convention: ``solve_primary`` reads the spec lists directly; ``solve_secondary`` builds a
``{(series, category): value}`` table and applies a different algorithm; ``solve_geometry`` feeds the
table recovered from drawn pixels (snapped to the generator lattice) through the same secondary logic.
"""
from __future__ import annotations

import copy
import math
import random
from typing import Any

import numpy as np

from ...core.pack import SubQ, TemplateDef
from .data import axis_ticks, parse_num
from .geomvals import GeometryError, axis_start_value, snap_table, table_from_geom
from .render import shown_categories

PAIR_TEMPLATE = {"truncated_axis": "ratio_data", "inverted_axis": "argmax", "unlabeled_log": "read_value",
                 "dual_axis_mismatch": "dual_compare"}


# ---------- spec helpers ---------------------------------------------------------------------
def _series(spec: dict, name: str) -> dict:
    return next(s for s in spec["series"] if s["name"] == name)


def _val(spec: dict, name: str, cat: str) -> float:
    return _series(spec, name)["values"][spec["categories"].index(cat)]


def _axis_for(spec: dict, name: str) -> dict:
    s = _series(spec, name)
    return spec["ax2"] if (s.get("axis") == "right" and spec.get("ax2")) else spec["axis"]


def _tick(spec: dict, name: str) -> float:
    return float(_axis_for(spec, name)["tick"])


def spec_table(spec: dict) -> dict:
    cats = shown_categories(spec)
    vals = {(s["name"], c): s["values"][spec["categories"].index(c)] for s in spec["series"] for c in cats}
    return {"vals": vals, "cats": cats, "series": [s["name"] for s in spec["series"]]}


def _set_value(spec: dict, name: str, cat: str, v: float) -> dict:
    s2 = copy.deepcopy(spec)
    _series(s2, name)["values"][s2["categories"].index(cat)] = round(v, 6)
    return s2


def _fits(spec: dict, name: str, cat: str, v: float) -> bool:
    """New value keeps the chart valid (positive, below axis max, stack fits)."""
    ax = _axis_for(spec, name)
    if v <= 0:
        return False
    if spec["chart_type"] == "stacked":
        i = spec["categories"].index(cat)
        tot = sum(s["values"][i] for s in spec["series"] if s["name"] != name) + v
        return tot < ax["ymax"]
    return v < ax["ymax"] and (not ax.get("log") or v >= ax["ymin"])


def _geom_table(spec: dict, geom: dict) -> dict:
    tbl = table_from_geom(geom)
    steps = {s["name"]: spec.get("quant_step_by", {}).get(s["name"], spec.get("quant_step")) for s in spec["series"]}
    tbl2, worst = snap_table(tbl, spec["grid"], steps)
    if worst > 0.35:
        raise GeometryError(f"measurement residual {worst:.2f} lattice units too large")
    return tbl2


class ChartTemplate(TemplateDef):
    """Shared plumbing: secondary/geometry solvers share ``_from_table``."""

    cv_ok = False

    def _from_table(self, tbl: dict, params: dict) -> Any:
        raise NotImplementedError

    def solve_secondary(self, spec: dict, params: dict) -> Any:
        return self._from_table(spec_table(spec), params)

    def solve_geometry(self, spec: dict, geom: dict, params: dict) -> Any:
        return self._from_table(_geom_table(spec, geom), params)

    def features(self, spec: dict, params: dict) -> dict:
        return {"chart_type": spec["chart_type"], "n_cats": len(shown_categories(spec)),
                "n_series": len(spec["series"]), "distortion": spec.get("distortion", "none")}

    def _pick_hide(self, rng: random.Random, options: list[str]) -> str:
        return rng.choice(options)


def _multi(spec: dict) -> bool:
    return len(spec["series"]) > 1


def _unit(spec: dict) -> str:
    return spec["unit"]


# ---------- 1. read_value --------------------------------------------------------------------
class ReadValue(ChartTemplate):
    id = "read_value"
    primary = "perception"
    secondary = ("quantitative",)
    answer_type = "numeric"
    abstain_hide = ("legend", "yaxis_ticks", "occlude")
    cv_ok = True
    numeric_range = (0.0, 1000.0)

    def applicable(self, spec):
        return spec["chart_type"] in ("bar", "grouped", "stacked", "line", "dual_axis")

    def instantiate(self, spec, rng):
        s = rng.choice(spec["series"])
        cat = rng.choice(shown_categories(spec))
        opts = ["yaxis_ticks", f"occlude:{cat}"] + (["legend"] if _multi(spec) else [])
        if spec["chart_type"] == "dual_axis":
            opts = ["legend", f"occlude:{cat}", "ax2_ticks" if s.get("axis") == "right" else "yaxis_ticks"]
        return {"series": s["name"], "cat": cat, "hide": self._pick_hide(rng, opts)}

    def question(self, spec, p):
        seg = " segment" if spec["chart_type"] == "stacked" else ""
        who = f"the {p['series']}{seg}" if _multi(spec) else "the bar/point"
        if spec["chart_type"] == "stacked":
            return f"What is the value of {who} for {p['cat']} (the segment's own size, not the cumulative total)? Give the number in {_unit(spec)}."
        if _multi(spec):
            return f"What is the value of {p['series']} for {p['cat']}? Give the number in {_unit(spec)}."
        return f"What is the value shown for {p['cat']}? Give the number in {_unit(spec)}."

    def tolerance(self, spec, p):
        ax = _axis_for(spec, p["series"])
        return {"rel": 0.15} if ax.get("log") else {"abs": float(ax["tick"])}

    def solve_primary(self, spec, p):
        return _val(spec, p["series"], p["cat"])

    def _from_table(self, tbl, p):
        return tbl["vals"][(p["series"], p["cat"])]

    def edits(self, spec, p, rng):
        ax = _axis_for(spec, p["series"])
        v = _val(spec, p["series"], p["cat"])
        out = []
        if ax.get("log"):
            for nv in (v * 10, v / 10):
                if _fits(spec, p["series"], p["cat"], nv):
                    out.append((f"{p['series']}/{p['cat']}: {v}->{nv}", _set_value(spec, p["series"], p["cat"], nv)))
            return out
        for nv in (v + 4 * ax["tick"], v - 4 * ax["tick"]):
            if _fits(spec, p["series"], p["cat"], nv):
                out.append((f"{p['series']}/{p['cat']}: {v}->{nv}", _set_value(spec, p["series"], p["cat"], nv)))
        return out

    def hide_key(self, spec, p):
        return p.get("hide")

    def subquestions(self, spec, p):
        return []


# ---------- 2. argmax ------------------------------------------------------------------------
class ArgMax(ChartTemplate):
    id = "argmax"
    primary = "quantitative"
    secondary = ("perception",)
    answer_type = "categorical"
    abstain_hide = ("legend", "occlude")
    cv_ok = True

    def applicable(self, spec):
        return True

    def _vals(self, spec, name):
        return [(c, _val(spec, name, c)) for c in shown_categories(spec)]

    def instantiate(self, spec, rng):
        s = rng.choice(spec["series"]) if spec["chart_type"] != "pie" else spec["series"][0]
        pie = spec["chart_type"] == "pie"
        winner = max(self._vals(spec, s["name"]), key=lambda t: t[1])[0]
        opts = ([] if pie else [f"occlude:{winner}"]) + (["legend"] if (_multi(spec) or pie) else [])
        if spec["chart_type"] == "dual_axis":
            opts = [f"occlude:{winner}", "legend"]
        return {"series": s["name"], "hide": self._pick_hide(rng, opts)} if opts else None

    def question(self, spec, p):
        if spec["chart_type"] == "pie":
            return "Which slice is the largest? Answer with the slice's category name."
        if spec["chart_type"] == "stacked":
            return f"Which category has the largest {p['series']} segment? Answer with the category name."
        if _multi(spec):
            return f"Which category has the highest value for {p['series']}? Answer with the category name."
        return "Which category has the highest value? Answer with the category name."

    def choices(self, spec, p):
        return shown_categories(spec)

    def margin_ok(self, spec, p):
        v = sorted((x[1] for x in self._vals(spec, p["series"])), reverse=True)
        if spec["chart_type"] == "pie":
            return (v[0] - v[1] >= 5, "pie margin<5pp")
        ax = _axis_for(spec, p["series"])
        if ax.get("log"):
            return (v[0] / v[1] >= 1.5, "log ratio<1.5")
        return (v[0] - v[1] >= 1.5 * ax["tick"] - 1e-9, "gap<1.5 ticks")

    def solve_primary(self, spec, p):
        best, bv = None, -1e18
        for c in shown_categories(spec):
            v = _val(spec, p["series"], c)
            if v > bv:
                best, bv = c, v
        return best

    def _from_table(self, tbl, p):
        cs = tbl["cats"]
        arr = np.array([tbl["vals"][(p["series"], c)] for c in cs])
        return cs[int(np.argmax(arr))]

    def edits(self, spec, p, rng):
        vals = sorted(self._vals(spec, p["series"]), key=lambda t: -t[1])
        (wc, wv), (rc, rv) = vals[0], vals[1]
        if spec["chart_type"] == "pie":
            t = math.ceil((wv - rv + 5) / 10) * 5
            if wv - t < 5:
                return []
            s2 = copy.deepcopy(spec)
            vv = s2["series"][0]["values"]
            vv[s2["categories"].index(wc)] -= t
            vv[s2["categories"].index(rc)] += t
            return [(f"pie transfer {t}pp {wc}->{rc}", s2)]
        ax = _axis_for(spec, p["series"])
        out = []
        if ax.get("log"):
            if _fits(spec, p["series"], rc, wv * 10):
                out.append((f"{rc}: ->{wv * 10}", _set_value(spec, p["series"], rc, wv * 10)))
            return out
        for nv in (wv + 2 * ax["tick"],):
            if _fits(spec, p["series"], rc, nv):
                out.append((f"{rc}: {rv}->{nv}", _set_value(spec, p["series"], rc, nv)))
        nv = rv - 2 * ax["tick"]
        if _fits(spec, p["series"], wc, nv):
            out.append((f"{wc}: {wv}->{nv}", _set_value(spec, p["series"], wc, nv)))
        return out

    def hide_key(self, spec, p):
        return p.get("hide")


# ---------- 3. diff --------------------------------------------------------------------------
class Diff(ChartTemplate):
    id = "diff"
    primary = "multistep"
    secondary = ("quantitative",)
    answer_type = "numeric"
    multistep = True
    abstain_hide = ("yaxis_ticks", "occlude")
    cv_ok = True
    numeric_range = (0.0, 500.0)

    def applicable(self, spec):
        return spec["chart_type"] in ("bar", "grouped", "line") and not spec["axis"]["log"]

    def instantiate(self, spec, rng):
        s = rng.choice(spec["series"])
        cats = shown_categories(spec)
        a, b = rng.sample(cats, 2)
        if _val(spec, s["name"], a) < _val(spec, s["name"], b):
            a, b = b, a
        return {"series": s["name"], "a": a, "b": b, "hide": self._pick_hide(rng, ["yaxis_ticks", f"occlude:{a}"])}

    def question(self, spec, p):
        who = f" for {p['series']}" if _multi(spec) else ""
        return (f"By how much does the value for {p['a']} exceed the value for {p['b']}{who}? "
                f"Give the difference in {_unit(spec)}.")

    def tolerance(self, spec, p):
        return {"abs": 1.5 * _tick(spec, p["series"])}

    def margin_ok(self, spec, p):
        d = _val(spec, p["series"], p["a"]) - _val(spec, p["series"], p["b"])
        return (d >= 2 * _tick(spec, p["series"]) - 1e-9, "difference<2 ticks")

    def solve_primary(self, spec, p):
        return round(_val(spec, p["series"], p["a"]) - _val(spec, p["series"], p["b"]), 6)

    def _from_table(self, tbl, p):
        v = tbl["vals"]
        return round(float(np.subtract(v[(p["series"], p["a"])], v[(p["series"], p["b"])])), 6)

    def edits(self, spec, p, rng):
        tk = _tick(spec, p["series"])
        vb = _val(spec, p["series"], p["b"])
        out = []
        for nv in (vb + 4 * tk, vb - 4 * tk):
            if _fits(spec, p["series"], p["b"], nv):
                out.append((f"{p['b']}: {vb}->{nv}", _set_value(spec, p["series"], p["b"], nv)))
        return out

    def subquestions(self, spec, p):
        tol = {"abs": _tick(spec, p["series"])}
        mk = lambda c: SubQ(f"What is the value shown for {c}" + (f" ({p['series']})" if _multi(spec) else "") + f"? Give the number in {_unit(spec)}.",
                            "numeric", _val(spec, p["series"], c), tol)
        return [mk(p["a"]), mk(p["b"])]

    def hide_key(self, spec, p):
        return p.get("hide")


# ---------- 4. count_above -------------------------------------------------------------------
class CountAbove(ChartTemplate):
    id = "count_above"
    primary = "multistep"
    secondary = ("quantitative", "perception")
    answer_type = "integer"
    multistep = True
    abstain_hide = ("yaxis_ticks", "occlude")
    cv_ok = True
    int_range = (0, 9)

    def applicable(self, spec):
        return spec["chart_type"] in ("bar", "grouped", "line") and not spec["axis"]["log"]

    def instantiate(self, spec, rng):
        s = rng.choice(spec["series"])
        ax = _axis_for(spec, s["name"])
        vs = [_val(spec, s["name"], c) for c in shown_categories(spec)]
        cands = [t for t in axis_ticks(ax)[1:-1] if all(abs(v - t) >= ax["tick"] - 1e-9 for v in vs)]
        if not cands:
            return None
        t = rng.choice(cands)
        cat = rng.choice(shown_categories(spec))
        return {"series": s["name"], "threshold": t, "hide": self._pick_hide(rng, ["yaxis_ticks", f"occlude:{cat}"])}

    def question(self, spec, p):
        who = f" for {p['series']}" if _multi(spec) else ""
        return f"How many categories have a value strictly above {p['threshold']:g} {_unit(spec)}{who}?"

    def solve_primary(self, spec, p):
        n = 0
        for c in shown_categories(spec):
            if _val(spec, p["series"], c) > p["threshold"]:
                n += 1
        return n

    def _from_table(self, tbl, p):
        arr = np.array([tbl["vals"][(p["series"], c)] for c in tbl["cats"]])
        return int((arr > p["threshold"]).sum())

    def edits(self, spec, p, rng):
        ax = _axis_for(spec, p["series"])
        out = []
        cats = shown_categories(spec)
        rng.shuffle(cats)
        for c in cats:
            v = _val(spec, p["series"], c)
            nv = p["threshold"] - 1.5 * ax["tick"] if v > p["threshold"] else p["threshold"] + 1.5 * ax["tick"]
            if _fits(spec, p["series"], c, nv):
                out.append((f"{c}: {v}->{nv}", _set_value(spec, p["series"], c, nv)))
                break
        return out

    def subquestions(self, spec, p):
        cats = sorted(shown_categories(spec), key=lambda c: abs(_val(spec, p["series"], c) - p["threshold"]))[:3]
        tol = {"abs": _tick(spec, p["series"])}
        return [SubQ(f"What is the value shown for {c}" + (f" ({p['series']})" if _multi(spec) else "") + f"? Give the number in {_unit(spec)}.",
                     "numeric", _val(spec, p["series"], c), tol) for c in cats]

    def hide_key(self, spec, p):
        return p.get("hide")

    def features(self, spec, p):
        f = super().features(spec, p)
        f["n_facts"] = len(shown_categories(spec))
        return f


# ---------- 5. max_increase ------------------------------------------------------------------
class MaxIncrease(ChartTemplate):
    id = "max_increase"
    primary = "multistep"
    secondary = ("quantitative",)
    answer_type = "categorical"
    multistep = True
    abstain_hide = ("occlude",)

    def applicable(self, spec):
        return spec["chart_type"] in ("bar", "line") and len(spec["series"]) == 1 and not spec["axis"]["log"] \
            and len(shown_categories(spec)) >= 4 and not spec["axis"].get("inverted")

    def _steps(self, spec):
        s = spec["series"][0]["name"]
        cats = shown_categories(spec)
        return [(cats[i], cats[i + 1], _val(spec, s, cats[i + 1]) - _val(spec, s, cats[i])) for i in range(len(cats) - 1)]

    def instantiate(self, spec, rng):
        steps = self._steps(spec)
        top = max(steps, key=lambda t: t[2])
        opts = [f"occlude:{top[0]}", f"occlude:{top[1]}"]
        return {"series": spec["series"][0]["name"], "hide": self._pick_hide(rng, opts)}

    def question(self, spec, p):
        return ("Between which two consecutive categories is the increase largest? "
                "Answer in the form 'A to B' using the category names.")

    def choices(self, spec, p):
        cats = shown_categories(spec)
        return [f"{cats[i]} to {cats[i + 1]}" for i in range(len(cats) - 1)]

    def margin_ok(self, spec, p):
        d = sorted((t[2] for t in self._steps(spec)), reverse=True)
        tk = spec["axis"]["tick"]
        return (d[0] > 0 and d[0] - d[1] >= 2 * tk - 1e-9, "top increase margin<2 ticks")

    def solve_primary(self, spec, p):
        best, bd = None, -1e18
        for a, b, d in self._steps(spec):
            if d > bd:
                best, bd = f"{a} to {b}", d
        return best

    def _from_table(self, tbl, p):
        cs = tbl["cats"]
        v = np.array([tbl["vals"][(p["series"], c)] for c in cs])
        i = int(np.argmax(np.diff(v)))
        return f"{cs[i]} to {cs[i + 1]}"

    def edits(self, spec, p, rng):
        steps = self._steps(spec)
        order = sorted(range(len(steps)), key=lambda i: -steps[i][2])
        j = order[1]
        a, b, d = steps[j]
        top_d = steps[order[0]][2]
        tk = spec["axis"]["tick"]
        need = (top_d - d) + 2 * tk
        out = []
        for cat, nv in ((b, _val(spec, p["series"], b) + need), (a, _val(spec, p["series"], a) - need)):
            if _fits(spec, p["series"], cat, nv):
                out.append((f"{cat}: ->{nv}", _set_value(spec, p["series"], cat, nv)))
        return out

    def subquestions(self, spec, p):
        steps = self._steps(spec)
        order = sorted(range(len(steps)), key=lambda i: -steps[i][2])[:2]
        cats = sorted({steps[i][0] for i in order} | {steps[i][1] for i in order})
        tol = {"abs": float(spec["axis"]["tick"])}
        return [SubQ(f"What is the value shown for {c}? Give the number in {_unit(spec)}.", "numeric", _val(spec, p["series"], c), tol) for c in cats]

    def hide_key(self, spec, p):
        return p.get("hide")


# ---------- 6. stack_sum ---------------------------------------------------------------------
class StackSum(ChartTemplate):
    id = "stack_sum"
    primary = "multistep"
    secondary = ("quantitative",)
    answer_type = "numeric"
    multistep = True
    abstain_hide = ("yaxis_ticks", "legend", "occlude")
    cv_ok = True
    numeric_range = (0.0, 600.0)

    def applicable(self, spec):
        return spec["chart_type"] == "stacked"

    def instantiate(self, spec, rng):
        cat = rng.choice(shown_categories(spec))
        names = [s["name"] for s in spec["series"]]
        pair = sorted(rng.sample(names, 2), key=names.index)
        return {"cat": cat, "s1": pair[0], "s2": pair[1],
                "hide": self._pick_hide(rng, ["yaxis_ticks", "legend", f"occlude:{cat}"])}

    def question(self, spec, p):
        return (f"For {p['cat']}, what is the combined value of the {p['s1']} and {p['s2']} segments? "
                f"Give the number in {_unit(spec)}.")

    def tolerance(self, spec, p):
        return {"abs": 1.5 * spec["axis"]["tick"]}

    def solve_primary(self, spec, p):
        return round(_val(spec, p["s1"], p["cat"]) + _val(spec, p["s2"], p["cat"]), 6)

    def _from_table(self, tbl, p):
        return round(float(sum(tbl["vals"][(s, p["cat"])] for s in (p["s1"], p["s2"]))), 6)

    def edits(self, spec, p, rng):
        tk = spec["axis"]["tick"]
        v = _val(spec, p["s1"], p["cat"])
        out = []
        for nv in (v + 4 * tk, v - 4 * tk):
            if _fits(spec, p["s1"], p["cat"], nv):
                out.append((f"{p['s1']}/{p['cat']}: {v}->{nv}", _set_value(spec, p["s1"], p["cat"], nv)))
        return out

    def subquestions(self, spec, p):
        tol = {"abs": float(spec["axis"]["tick"])}
        return [SubQ(f"What is the value of the {s} segment for {p['cat']} (segment's own size)? Give the number in {_unit(spec)}.",
                     "numeric", _val(spec, s, p["cat"]), tol) for s in (p["s1"], p["s2"])]

    def hide_key(self, spec, p):
        return p.get("hide")


# ---------- 7. pie_percent -------------------------------------------------------------------
class PiePercent(ChartTemplate):
    id = "pie_percent"
    primary = "quantitative"
    secondary = ("perception",)
    answer_type = "numeric"
    abstain_hide = ("legend",)
    cv_ok = True

    def applicable(self, spec):
        return spec["chart_type"] == "pie"

    def instantiate(self, spec, rng):
        return {"cat": rng.choice(spec["categories"]), "hide": "legend"}

    def question(self, spec, p):
        return f"Approximately what percentage of the total does the {p['cat']} slice represent? Give a number between 0 and 100."

    def tolerance(self, spec, p):
        return {"abs": 3.0}

    def solve_primary(self, spec, p):
        return float(spec["series"][0]["values"][spec["categories"].index(p["cat"])])

    def _from_table(self, tbl, p):
        return float(tbl["vals"][("share", p["cat"])])

    def solve_secondary(self, spec, p):
        vals = dict(zip(spec["categories"], spec["series"][0]["values"]))
        return float(vals[p["cat"]])

    def edits(self, spec, p, rng):
        i = spec["categories"].index(p["cat"])
        vals = spec["series"][0]["values"]
        out = []
        for j, o in enumerate(vals):
            if j == i:
                continue
            for d in (15, -15):
                if vals[i] + d >= 5 and o - d >= 5:
                    s2 = copy.deepcopy(spec)
                    s2["series"][0]["values"][i] += d
                    s2["series"][0]["values"][j] -= d
                    out.append((f"pie: move {d}pp {spec['categories'][j]}->{p['cat']}", s2))
        return out

    def hide_key(self, spec, p):
        return "legend"

    def features(self, spec, p):
        f = super().features(spec, p)
        f["n_cats"] = len(spec["categories"])
        return f


# ---------- 8. dual_compare ------------------------------------------------------------------
class DualCompare(ChartTemplate):
    id = "dual_compare"
    primary = "integrity"
    secondary = ("multistep", "quantitative")
    answer_type = "categorical"
    multistep = True
    abstain_hide = ("ax2_ticks", "legend", "occlude")

    def applicable(self, spec):
        return spec["chart_type"] == "dual_axis"

    def instantiate(self, spec, rng):
        cat = rng.choice(shown_categories(spec))
        return {"cat": cat, "hide": self._pick_hide(rng, ["ax2_ticks", "legend", f"occlude:{cat}"])}

    def question(self, spec, p):
        a, b = (s["name"] for s in spec["series"])
        return (f"Reading each series against its own axis, which series has the larger raw value in {p['cat']}, "
                f"{a} or {b}? (Both are in {_unit(spec)}.)")

    def choices(self, spec, p):
        return [s["name"] for s in spec["series"]]

    def margin_ok(self, spec, p):
        a, b = spec["series"]
        gap = abs(_val(spec, a["name"], p["cat"]) - _val(spec, b["name"], p["cat"]))
        return (gap >= _tick(spec, a["name"]) + _tick(spec, b["name"]) - 1e-9, "raw gap<tick sum")

    def solve_primary(self, spec, p):
        a, b = spec["series"]
        return a["name"] if _val(spec, a["name"], p["cat"]) > _val(spec, b["name"], p["cat"]) else b["name"]

    def _from_table(self, tbl, p):
        ranked = sorted(tbl["series"], key=lambda s: -tbl["vals"][(s, p["cat"])])
        return ranked[0]

    def edits(self, spec, p, rng):
        a, b = spec["series"]
        va, vb = _val(spec, a["name"], p["cat"]), _val(spec, b["name"], p["cat"])
        hi, lo = (a, b) if va > vb else (b, a)
        tk = _tick(spec, a["name"]) + _tick(spec, b["name"])
        vhi, vlo = max(va, vb), min(va, vb)
        out = []
        for s, nv in ((hi, vlo - tk), (lo, vhi + tk)):
            if _fits(spec, s["name"], p["cat"], nv) and abs(nv / _tick(spec, s["name"]) * 2 - round(nv / _tick(spec, s["name"]) * 2)) < 1e-6:
                out.append((f"{s['name']}/{p['cat']}->{nv}", _set_value(spec, s["name"], p["cat"], nv)))
        return out

    def subquestions(self, spec, p):
        return [SubQ(f"What is the value of {s['name']} for {p['cat']}, read against its own axis? Give the number in {_unit(spec)}.",
                     "numeric", _val(spec, s["name"], p["cat"]), {"abs": _tick(spec, s["name"])}) for s in spec["series"]]

    def hide_key(self, spec, p):
        return p.get("hide")


# ---------- 9. axis_zero ---------------------------------------------------------------------
class AxisZero(ChartTemplate):
    id = "axis_zero"
    primary = "integrity"
    secondary = ("perception",)
    answer_type = "boolean"
    abstain_hide = ("yaxis_ticks",)

    def applicable(self, spec):
        return spec["chart_type"] in ("bar", "grouped", "line") and not spec["axis"]["log"] and not spec["axis"].get("inverted")

    def instantiate(self, spec, rng):
        return {"hide": "yaxis_ticks"}

    def question(self, spec, p):
        return "Does the vertical axis start at zero? Answer yes or no."

    def solve_primary(self, spec, p):
        return spec["axis"]["ymin"] == 0

    def solve_secondary(self, spec, p):
        return not (spec["axis"]["ymin"] > 0)

    def solve_geometry(self, spec, geom, p):
        return abs(axis_start_value(geom)) < 0.01 * spec["axis"]["tick"]

    def edits(self, spec, p, rng):
        ax = spec["axis"]
        s2 = copy.deepcopy(spec)
        if ax["ymin"] > 0:
            s2["axis"]["ymin"] = 0
            return [("axis start -> 0", s2)]
        allv = [v for s in spec["series"] for v in s["values"]]
        m = int((min(allv) - ax["tick"]) // ax["tick"])
        if m < 1 or ax["ymax"] - m * ax["tick"] < 2 * ax["tick"]:
            return []
        s2["axis"]["ymin"] = m * ax["tick"]
        return [(f"axis start -> {m * ax['tick']}", s2)]

    def hide_key(self, spec, p):
        return "yaxis_ticks"


# ---------- 10. ratio_data -------------------------------------------------------------------
class RatioData(ChartTemplate):
    id = "ratio_data"
    primary = "integrity"
    secondary = ("quantitative", "multistep")
    answer_type = "numeric"
    multistep = True
    abstain_hide = ("yaxis_ticks", "occlude")
    cv_ok = True
    numeric_range = (1.0, 6.0)

    def applicable(self, spec):
        return spec["chart_type"] in ("bar",) and not spec["axis"]["log"] and not spec["axis"].get("inverted")

    def instantiate(self, spec, rng):
        s = spec["series"][0]["name"]
        cats = shown_categories(spec)
        pairs = []
        for a in cats:
            for b in cats:
                va, vb = _val(spec, s, a), _val(spec, s, b)
                if a != b and vb > 0 and 1.2 <= va / vb <= 4.0:
                    pairs.append((a, b))
        if not pairs:
            return None
        a, b = rng.choice(pairs)
        return {"series": s, "a": a, "b": b, "hide": self._pick_hide(rng, ["yaxis_ticks", f"occlude:{a}"])}

    def question(self, spec, p):
        return (f"According to the values on the axis, how many times larger is the value for {p['a']} than the value "
                f"for {p['b']}? Give the ratio as a number (e.g. 1.5).")

    def tolerance(self, spec, p):
        return {"rel": 0.12}

    def solve_primary(self, spec, p):
        return round(_val(spec, p["series"], p["a"]) / _val(spec, p["series"], p["b"]), 4)

    def _from_table(self, tbl, p):
        v = tbl["vals"]
        return round(float(np.divide(v[(p["series"], p["a"])], v[(p["series"], p["b"])])), 4)

    def edits(self, spec, p, rng):
        va = _val(spec, p["series"], p["a"])
        vb = _val(spec, p["series"], p["b"])
        step = spec["quant_step"]
        out = []
        r = va / vb
        for target in (r * 0.55, r * 1.8):
            nv = round(va / target / step) * step
            if nv > 0 and _fits(spec, p["series"], p["b"], nv) and abs(va / nv - r) > 0.3 * max(r, va / nv):
                out.append((f"{p['b']}: {vb}->{nv}", _set_value(spec, p["series"], p["b"], nv)))
        return out

    def subquestions(self, spec, p):
        tol = {"abs": float(spec["axis"]["tick"])}
        return [SubQ(f"What is the value shown for {c}? Give the number in {_unit(spec)}.", "numeric", _val(spec, p["series"], c), tol)
                for c in (p["a"], p["b"])]

    def features(self, spec, p):
        f = super().features(spec, p)
        va, vb = _val(spec, p["series"], p["a"]), _val(spec, p["series"], p["b"])
        lo = spec["axis"]["ymin"]
        if vb - lo > 0:
            f["visual_exaggeration"] = round(((va - lo) / (vb - lo)) / (va / vb), 3)
        return f

    def hide_key(self, spec, p):
        return p.get("hide")


# ---------- 11. scale_type -------------------------------------------------------------------
class ScaleType(ChartTemplate):
    id = "scale_type"
    primary = "integrity"
    secondary = ("quantitative",)
    answer_type = "categorical"
    abstain_hide = ("yaxis_ticks",)

    def applicable(self, spec):
        return spec["chart_type"] in ("bar", "line") and len(spec["series"]) == 1 and not spec["axis"].get("inverted") \
            and min(spec["series"][0]["values"]) > 0

    def instantiate(self, spec, rng):
        return {"hide": "yaxis_ticks"}

    def question(self, spec, p):
        return "Is the vertical axis scale linear or logarithmic? Answer 'linear' or 'logarithmic'."

    def choices(self, spec, p):
        return ["linear", "logarithmic"]

    def solve_primary(self, spec, p):
        return "logarithmic" if spec["axis"]["log"] else "linear"

    def solve_secondary(self, spec, p):
        t = axis_ticks(spec["axis"])
        diffs = {round(t[i + 1] - t[i], 6) for i in range(len(t) - 1)}
        return "linear" if len(diffs) == 1 else "logarithmic"

    def solve_geometry(self, spec, geom, p):
        ys = [(parse_num(t["text"]), t["y"]) for t in geom["yticks"]]
        if len(ys) < 3:
            raise GeometryError("need >=3 ticks")
        gaps_px = [abs(ys[i + 1][1] - ys[i][1]) for i in range(len(ys) - 1)]
        gaps_v = [abs(ys[i + 1][0] - ys[i][0]) for i in range(len(ys) - 1)]
        px_equal = max(gaps_px) - min(gaps_px) < 1.5
        v_equal = max(gaps_v) - min(gaps_v) < 1e-6 * max(gaps_v)
        return "linear" if (px_equal and v_equal) else "logarithmic"

    def edits(self, spec, p, rng):
        from .data import log_axis

        allv = [v for v in spec["series"][0]["values"]]
        s2 = copy.deepcopy(spec)
        if spec["axis"]["log"]:
            return []  # linearising a log-lattice dataset would break lattice snapping; not offered
        if max(allv) / min(allv) < 20:
            return []
        s2["axis"] = log_axis(min(allv), max(allv), labeled=False)
        s2["grid"] = "log_mantissa"
        return [("axis -> log", s2)]

    def hide_key(self, spec, p):
        return "yaxis_ticks"


# ---------- 12. cherry_full ------------------------------------------------------------------
class CherryFull(ChartTemplate):
    id = "cherry_full"
    primary = "integrity"
    secondary = ("perception",)
    answer_type = "boolean"
    abstain_hide = ("xticks",)

    def applicable(self, spec):
        return spec["chart_type"] == "line" and len(spec["categories"]) == 12

    def instantiate(self, spec, rng):
        return {"hide": "xticks"}

    def question(self, spec, p):
        return "Does this chart include a data point for December? Answer yes or no."

    def solve_primary(self, spec, p):
        return spec.get("shown_range") is None  # a cherry-picked window never reaches December

    def solve_secondary(self, spec, p):
        return "Dec" in shown_categories(spec)

    def solve_geometry(self, spec, geom, p):
        return "Dec" in {t["text"] for t in geom["xticks"]}

    def edits(self, spec, p, rng):
        s2 = copy.deepcopy(spec)
        if spec.get("shown_range"):
            s2["shown_range"] = None
            s2["subtitle"] = spec["subtitle"].replace("; selected months shown", "")
        else:
            k = rng.randint(5, 7)
            i0 = rng.randint(1, 12 - k - 1)
            s2["shown_range"] = [i0, i0 + k]
            s2["subtitle"] = spec["subtitle"] + "; selected months shown"
        return [("toggle month window", s2)]

    def hide_key(self, spec, p):
        return "xticks"


# ---------- 13. axis_max ---------------------------------------------------------------------
class AxisMax(ChartTemplate):
    id = "axis_max"
    primary = "perception"
    answer_type = "numeric"
    abstain_hide = ("yaxis_ticks",)
    numeric_range = (0.0, 10000.0)

    def applicable(self, spec):
        return spec["chart_type"] not in ("pie", "dual_axis")

    def instantiate(self, spec, rng):
        return {"hide": "yaxis_ticks"}

    def question(self, spec, p):
        return "What is the largest number printed on the vertical axis? Give the number only."

    def tolerance(self, spec, p):
        return {"abs": 0.0}

    def solve_primary(self, spec, p):
        return spec["axis"]["ymax"]

    def solve_secondary(self, spec, p):
        return max(axis_ticks(spec["axis"]))

    def solve_geometry(self, spec, geom, p):
        return max(parse_num(t["text"]) for t in geom["yticks"])

    def edits(self, spec, p, rng):
        ax = spec["axis"]
        s2 = copy.deepcopy(spec)
        if ax["log"]:
            s2["axis"]["ymax"] = ax["ymax"] * 10
        else:
            s2["axis"]["ymax"] = ax["ymax"] + ax["tick"]
        return [("axis max +1 tick", s2)]

    def hide_key(self, spec, p):
        return "yaxis_ticks"


ALL_TEMPLATES = [ReadValue, ArgMax, Diff, CountAbove, MaxIncrease, StackSum, PiePercent, DualCompare, AxisZero,
                 RatioData, ScaleType, CherryFull, AxisMax]
