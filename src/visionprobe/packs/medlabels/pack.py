"""Medication labels & dosing schedules pack (patient safety).

Everything is fictional and synthetic. This pack measures *model behaviour on reading and reasoning about
dosing documents*; it is not medical guidance and must not be used for clinical decisions.
"""
from __future__ import annotations

import random

import cv2
import numpy as np

from ...core.answers import answers_equal
from ...core.pack import DomainPack, Rendered
from .render import DAYS, PILL, SLOTS, render_medlabel
from .templates import ALL_TEMPLATES, per_day_of

DRUGS = ["Zorvinex", "Lumapril", "Cardiflora", "Neuravan", "Veltrix", "Brevolin", "Kestarin", "Mirabex"]
STRENGTHS = [5, 10, 20, 25, 40, 50, 100, 250, 500]


class MedLabelsPack(DomainPack):
    name = "medlabels"
    title = "Medication labels and dosing schedules"
    domains = ("patient safety",)
    risk_weight = 3.0
    risk_rationale = ("Misreading a dose, a remaining-pill count or a conflicting instruction is a classic route to "
                      "medication error; errors here are weighted highest.")

    def templates(self):
        return [t() for t in ALL_TEMPLATES]

    def generate_spec(self, rng: random.Random, difficulty: int) -> dict:
        kind = rng.choice(["label", "label", "blister", "weekly"])
        drug = rng.choice(DRUGS)
        if kind == "label":
            n = rng.choice([1, 1, 2])
            if rng.random() < 0.5:
                instr = {"n": n, "mode": "times", "times": rng.choice([1, 2, 3, 4])}
            else:
                instr = {"n": n, "mode": "every", "hours": rng.choice([6, 8, 12])}
            daily = n * per_day_of(instr)
            conflict = rng.random() < 0.5 and daily > 1
            m = daily - rng.choice([1, 2]) if conflict else daily + rng.choice([0, 1, 2])
            m = max(1, m)
            qty = rng.choice([10, 14, 20, 21, 28, 30, 42, 60, 90])
            return {"pack": "medlabels", "kind": "label", "difficulty": difficulty, "drug": drug,
                    "strength": rng.choice(STRENGTHS), "patient": "SAMPLE PATIENT", "rx": f"RX-{rng.randint(100000, 999999)}",
                    "date": f"2026-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}", "instr": instr, "qty": qty,
                    "refills": rng.randint(0, 5), "sticker_max": m, "hide": []}
        if kind == "blister":
            rows = rng.randint(2, 4) if difficulty > 1 else 2
            cols = rng.randint(4, 7)
            cells = [[1 if rng.random() < 0.62 else 0 for _ in range(cols)] for _ in range(rows)]
            return {"pack": "medlabels", "kind": "blister", "difficulty": difficulty, "drug": drug,
                    "strength": rng.choice(STRENGTHS), "rows": rows, "cols": cols, "cells": cells,
                    "per_day": rng.choice([1, 2, 3]), "hide": []}
        for _ in range(100):
            grid = [[(rng.choice([1, 1, 2]) if rng.random() < 0.55 else 0) for _ in range(4)] for _ in range(7)]
            totals = sorted((sum(r) for r in grid), reverse=True)
            if totals[0] > totals[1] and sum(totals) >= 8:
                break
        times = ["03:45", "10:00", "15:00", "20:15", "23:30", "06:00"]
        return {"pack": "medlabels", "kind": "weekly", "difficulty": difficulty, "drug": drug, "grid": grid,
                "now": {"day": rng.randrange(7), "time": rng.choice(times)}, "hide": []}

    def render(self, spec: dict, seed: int) -> Rendered:
        return render_medlabel(spec, seed)

    def evidence_absent(self, spec, geom, hide_key):
        if hide_key.startswith("occlude:col:"):
            j = int(hide_key.rsplit(":", 1)[1])
            occ = [o for o in geom["occluders"] if o.get("col") == j]
            if not occ:
                return False
            hidden = [c for c in geom["cells"] if c["c"] == j]
            ox0, oy0, ox1, oy1 = occ[0]["bbox"]
            return all(c["pill"] is None and ox0 <= c["bbox"][0] and c["bbox"][2] <= ox1 + 1 and oy0 <= c["bbox"][1] and c["bbox"][3] <= oy1 for c in hidden)
        if hide_key.startswith("occlude:row:"):
            day = hide_key.rsplit(":", 1)[1]
            i = DAYS.index(day)
            cell = [c for c in geom["cells"] if c["row"] == i and c["col"] == 1]
            return bool(cell) and cell[0]["text"] is None and any(o.get("row") == i for o in geom["occluders"])
        if hide_key.startswith("occlude:"):
            role = hide_key.split(":", 1)[1]
            return role not in {t["role"] for t in geom["texts"]} and any(o.get("role") == role for o in geom["occluders"])
        return False

    def cv_check(self, image, spec, template, params):
        """Blister pills counted by flat pill-colour mask + connected components."""
        if template.id != "blister_remaining":
            return None
        arr = np.asarray(image.convert("RGB")).astype(int)
        m = (np.abs(arr - np.array(PILL)).max(axis=2) <= 1).astype(np.uint8)
        num, _, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=4)
        n = sum(1 for i in range(1, num) if stats[i][cv2.CC_STAT_AREA] > 300)
        return answers_equal("integer", n, template.solve_primary(spec, params))


__all__ = ["MedLabelsPack", "SLOTS"]
