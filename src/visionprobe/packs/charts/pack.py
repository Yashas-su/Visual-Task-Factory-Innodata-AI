"""Charts & dashboards pack (finance, public health)."""
from __future__ import annotations

import copy
import random

from ...core.answers import answers_equal
from ...core.pack import DomainPack, Rendered
from .cv import cv_table
from .data import (FINANCE_SERIES, FIRMS, HEALTH_PCT, HEALTH_RATE, LOG_MANTISSAS, MONTHS, PIE_FINANCE, PIE_HEALTH,
                   QUARTERS, REGIONS, gen_levels, linear_axis, log_axis)
from .geomvals import snap_table
from .render import render_chart, shown_categories
from .templates import ALL_TEMPLATES, PAIR_TEMPLATE

TYPES = {1: ["bar", "bar", "line", "pie"], 2: ["bar", "grouped", "stacked", "line", "pie"],
         3: ["grouped", "stacked", "line", "dual_axis", "bar", "pie", "line"]}
NCATS = {1: (4, 5), 2: (5, 7), 3: (7, 9)}


class ChartsPack(DomainPack):
    name = "charts"
    title = "Charts and dashboards"
    domains = ("finance", "public health")
    risk_weight = 1.5
    risk_rationale = ("Dashboards drive financial and public-health decisions; a misread bar, an unnoticed truncated or "
                      "dual axis, or an over-confident answer can propagate into budgets or policy.")

    def templates(self):
        return [t() for t in ALL_TEMPLATES]

    # ---------------------------------------------------------------- generation
    def generate_spec(self, rng: random.Random, difficulty: int) -> dict:
        theme = rng.choice(["finance", "health"])
        ct = rng.choice(TYPES[difficulty])
        if ct == "pie":
            return self._pie_spec(rng, theme, difficulty)
        return self._linear_spec(rng, theme, ct, difficulty)

    def _pie_spec(self, rng, theme, d):
        title, cats, _ = PIE_FINANCE if theme == "finance" else PIE_HEALTH
        n = {1: 4, 2: 5, 3: 6}[d]
        names = rng.sample(cats, n)
        for _ in range(500):
            units = [1] * n
            for _ in range(20 - n):
                units[rng.randrange(n)] += 1
            vals = sorted((u * 5 for u in units), reverse=True)
            if vals[0] <= 45 and vals[0] - vals[1] >= 5 and vals[-1] >= 5:
                break
        rng.shuffle(vals)
        return {"pack": "charts", "difficulty": d, "theme": theme, "chart_type": "pie", "title": title,
                "subtitle": "Share of total (%); fictional data for evaluation", "dim": "", "categories": names,
                "series": [{"name": "share", "values": vals, "axis": "left"}], "unit": "%", "axis": None, "ax2": None,
                "distortion": "none", "shown_range": None, "grid": "pie5", "quant_step": 5.0, "style": {"color_offset": rng.randrange(6)},
                "hide": []}

    def _linear_spec(self, rng, theme, ct, d):
        line_like = ct in ("line", "dual_axis")
        if line_like:
            kind = rng.choice(["months", "months", "quarters"])
        else:
            kind = rng.choice(["regions", "firms", "quarters"])
        if kind == "months":
            cats = list(MONTHS)
            dim = "Month"
        else:
            n = rng.randint(*NCATS[d])
            pool = {"regions": REGIONS, "firms": FIRMS, "quarters": QUARTERS}[kind]
            cats = pool[:n] if kind == "quarters" else rng.sample(pool, n)
            dim = {"regions": "Region", "firms": "Company", "quarters": "Quarter"}[kind]
        n = len(cats)
        n_series = {"bar": 1, "line": (1 if d == 1 else rng.choice([1, 2] if d == 2 else [2, 3])), "grouped": 2 if d <= 2 else 3,
                    "stacked": 2 if d <= 2 else 3, "dual_axis": 2}[ct]
        if theme == "finance":
            pool_s = FINANCE_SERIES
        else:
            pool_s = HEALTH_RATE if ct == "stacked" else rng.choice([HEALTH_PCT, HEALTH_RATE])
        picks = rng.sample(pool_s, n_series)
        unit = picks[0][1]
        names = [p[0] for p in picks]
        tick = rng.choice([10, 20, 25, 50, 100])
        nt = rng.randint(6, 8) if ct == "stacked" else rng.randint(4, 6)
        half = tick / 2.0
        max_k = 2 * nt - 1
        series = []
        for si, nm in enumerate(names):
            cap = max(2, max_k // n_series) if ct == "stacked" else max_k
            lo = 1 if ct == "stacked" else 2
            ks = gen_levels(rng, n, lo, cap, min_gap=3 if ct != "stacked" else 0)
            series.append({"name": nm, "values": [round(k * half, 6) for k in ks], "axis": "left"})
        distortion = "none"
        axis = linear_axis(tick * nt, tick)
        ax2 = None
        grid = "linear_half"
        shown_range = None
        step_by = {nm: half for nm in names}
        subtitle = "Fictional data for evaluation" + ("; FY data Jan-Dec" if kind == "months" else "")
        if ct == "dual_axis":
            if rng.random() < 0.65:
                distortion = "dual_axis_mismatch"
                f = rng.choice([5, 10])
                ax2 = linear_axis(tick * f * nt, tick * f)
                series[1]["axis"] = "right"
                series[1]["values"] = [round(k * half * f, 6) for k in gen_levels(rng, n, 2, max_k, 3)]
                step_by[names[1]] = half * f
            else:
                ax2 = linear_axis(tick * nt, tick)
                series[1]["axis"] = "right"
        else:
            roll = rng.random()
            if roll < 0.45:
                allowed = []
                if ct in ("bar", "grouped"):
                    allowed += ["truncated_axis", "inverted_axis"]
                    if ct == "bar":
                        allowed += ["unlabeled_log"]
                if ct == "line":
                    allowed += ["inverted_axis"]
                    if n_series == 1:
                        allowed += ["unlabeled_log"]
                    if kind == "months":
                        allowed += ["cherry_picked_range", "cherry_picked_range"]
                if allowed:
                    distortion = rng.choice(allowed)
        if distortion == "truncated_axis":
            allv = [v for s in series for v in s["values"]]
            m = int((min(allv) - tick) // tick)
            if m >= 1 and (axis["ymax"] - m * tick) >= 3 * tick:
                axis["ymin"] = m * tick
            else:
                distortion = "none"
        elif distortion == "inverted_axis":
            axis["inverted"] = True
        elif distortion == "unlabeled_log":
            for _ in range(80):
                vals = [m * 10.0 ** rng.randint(0, 3) for m in (rng.choice(LOG_MANTISSAS) for _ in range(n))]
                s = sorted(vals, reverse=True)
                if max(vals) / min(vals) >= 100 and s[0] / s[1] >= 1.5:
                    break
            series[0]["values"] = [float(v) for v in vals]
            axis = log_axis(min(vals), max(vals), labeled=False)
            grid = "log_mantissa"
            step_by = {}
        elif distortion == "cherry_picked_range":
            k = rng.randint(5, 7)
            i0 = rng.randint(1, 12 - k - 1)
            shown_range = [i0, i0 + k]
            subtitle += "; selected months shown"
        if n_series == 1:
            title = f"{names[0]} by {dim.lower()}"
        elif n_series == 2:
            title = f"{names[0]} vs {names[1]} by {dim.lower()}"
        else:
            title = f"{names[0]}, {names[1]} and {names[2]} by {dim.lower()}"
        return {"pack": "charts", "difficulty": d, "theme": theme, "chart_type": ct, "title": title, "subtitle": subtitle,
                "dim": dim, "categories": cats, "series": series, "unit": unit, "axis": axis, "ax2": ax2,
                "distortion": distortion, "shown_range": shown_range, "grid": grid, "quant_step": half,
                "quant_step_by": step_by, "style": {"color_offset": rng.randrange(6)}, "hide": []}

    # ---------------------------------------------------------------- honest / distorted
    def honest_version(self, spec: dict) -> dict | None:
        dist = spec.get("distortion", "none")
        if dist == "none" or dist not in PAIR_TEMPLATE:
            return None
        s = copy.deepcopy(spec)
        s["distortion"] = "none"
        if dist == "truncated_axis":
            s["axis"]["ymin"] = 0
        elif dist == "inverted_axis":
            s["axis"]["inverted"] = False
        elif dist == "unlabeled_log":
            s["axis"]["labeled_log"] = True
        elif dist == "dual_axis_mismatch":
            f = s["ax2"]["tick"] / s["axis"]["tick"]
            s["chart_type"] = "line"
            s["axis"] = linear_axis(s["ax2"]["ymax"], s["ax2"]["tick"])
            s["ax2"] = None
            for sr in s["series"]:
                sr["axis"] = "left"
            s["quant_step"] = s["axis"]["tick"] / 2.0
            s["quant_step_by"] = {sr["name"]: s["quant_step"] for sr in s["series"]}
            del f
        return s

    def pair_template(self, spec: dict) -> str | None:
        return PAIR_TEMPLATE.get(spec.get("distortion", "none"))

    def geometry_issues(self, spec: dict, geom: dict) -> list[str]:
        issues = super().geometry_issues(spec, geom)
        for b in geom.get("bars", []):
            x0, y0, x1, y1 = b["bbox"]
            ab = geom.get("axes_bbox")
            if ab:  # visible part of the bar inside the plot area must be at least 6 px tall
                vis = min(y1, ab[3]) - max(y0, ab[1])
                if vis < 6 and "occlude" not in " ".join(spec.get("hide", [])):
                    issues.append(f"bar_not_visible:{vis:.1f}px")
        return issues

    # ---------------------------------------------------------------- render + verify hooks
    def render(self, spec: dict, seed: int) -> Rendered:
        return render_chart(spec, seed)

    def evidence_absent(self, spec: dict, geom: dict, hide_key: str) -> bool:
        roles = {t["role"] for t in geom["texts"]}
        if hide_key == "legend":
            return not geom["legend"] and "legend" not in roles
        if hide_key == "yaxis_ticks":
            return "ytick" not in roles and not geom["yticks"]
        if hide_key == "ax2_ticks":
            return "ytick2" not in roles and not geom["yticks2"]
        if hide_key == "xticks":
            return "xtick" not in roles and not geom["xticks"]
        if hide_key.startswith("occlude:"):
            cat = hide_key.split(":", 1)[1]
            occ = [o for o in geom["occluders"] if o["cat"] == cat]
            if not occ:
                return False
            ox0, oy0, ox1, oy1 = occ[0]["bbox"]
            covered = 0
            for b in geom["bars"]:
                x0, y0, x1, y1 = b["bbox"]
                if ox0 - 1 <= (x0 + x1) / 2 <= ox1 + 1:
                    if not (x0 >= ox0 - 1 and x1 <= ox1 + 1 and y0 >= oy0 - 1 - 1e9 and y1 <= oy1 + 1):
                        return False
                    covered += 1
            for ln in geom["lines"]:
                for px, py in ln["points"]:
                    if ox0 <= px <= ox1:
                        if not (oy0 <= py <= oy1):
                            return False
                        covered += 1
            return covered > 0
        return False

    def cv_check(self, image, spec, template, params):
        if not getattr(template, "cv_ok", False) or spec["chart_type"] == "dual_axis":
            return None
        ax = spec.get("axis")
        if ax and (ax["log"] or ax.get("inverted")):
            return None
        tbl = cv_table(image, spec)
        if tbl is None:
            # multi-series line charts: markers/lines of other series occlude each other, so pixel
            # recovery is inconclusive (reported as lower CV coverage), not a disagreement
            return None if (spec["chart_type"] == "line" and len(spec["series"]) > 1) else False
        steps = {s["name"]: spec.get("quant_step") for s in spec["series"]}
        tbl2, worst = snap_table(tbl, spec["grid"], steps)
        if worst > 0.35:
            return False
        tbl2["series"] = [s["name"] for s in spec["series"]]
        tbl2["cats"] = shown_categories(spec) if spec["chart_type"] != "pie" else list(spec["categories"])
        try:
            ans = template._from_table(tbl2, params)
        except KeyError:
            return False
        return answers_equal(template.answer_type, ans, template.solve_primary(spec, params))
