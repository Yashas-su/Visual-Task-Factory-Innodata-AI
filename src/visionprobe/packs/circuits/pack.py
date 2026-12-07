"""Engineering schematics pack (electrical safety): procedurally generated series-parallel circuits."""
from __future__ import annotations

import random

import cv2
import numpy as np

from ...core.answers import answers_equal
from ...core.pack import DomainPack, Rendered
from . import logic as L
from .render import FILL, render_circuit
from .templates import ALL_TEMPLATES

SIZE = {1: (3, 4), 2: (5, 6), 3: (7, 8)}


def _short_risk(node: dict) -> bool:
    """True if a parallel branch consists only of switches/fuses (a potential short circuit).

    Such a branch would bypass its siblings, making "does current flow through X?" physically
    ambiguous (ideal zero vs. tiny leakage), so the generator never emits it (V6 ambiguity filter).
    """
    if node["t"] == "C":
        return False
    if node["t"] == "P":
        for c in node["c"]:
            if all(l["type"] in ("switch", "fuse") for l in L.leaves(c)):
                return True
    return any(_short_risk(c) for c in node["c"])


class CircuitsPack(DomainPack):
    name = "circuits"
    title = "Engineering schematics"
    domains = ("electrical safety",)
    risk_weight = 2.0
    risk_rationale = ("Misreading which loads stay energised when a switch opens, or what is in series, drives lock-out/"
                      "tag-out and fault-isolation decisions where errors can injure people.")

    def templates(self):
        return [t() for t in ALL_TEMPLATES]

    def generate_spec(self, rng: random.Random, difficulty: int) -> dict:
        n = rng.randint(*SIZE[difficulty])
        counter = [0]

        def split(m: int, kind: str) -> dict:
            if m == 1:
                counter[0] += 1
                r = rng.random()
                typ = ("resistor" if r < 0.42 else "lamp" if r < 0.62 else "switch" if r < 0.84 else "fuse" if r < 0.92 else "motor")
                leaf = {"t": "C", "type": typ, "id": f"{L.TYPE_LETTER[typ]}{counter[0]}"}
                if typ == "resistor":
                    leaf["ohms"] = rng.choice(L.RES_VALUES)
                if typ == "switch":
                    leaf["state"] = "open" if rng.random() < 0.2 else "closed"
                return leaf
            k = min(m, rng.choice([2, 2, 3]))
            cuts = sorted(rng.sample(range(1, m), k - 1))
            sizes = [b - a for a, b in zip([0] + cuts, cuts + [m])]
            other = "P" if kind == "S" else "S"
            return {"t": kind, "c": [split(sz, other) for sz in sizes]}

        for _ in range(60):
            counter[0] = 0
            tree = split(n, "S")
            if tree["t"] == "C":
                tree = {"t": "S", "c": [tree]}
            if not _short_risk(tree):
                break
        return {"pack": "circuits", "difficulty": difficulty, "tree": tree,
                "source": {"id": "B1", "volts": rng.choice([6, 9, 12, 24])}, "hide": []}

    def render(self, spec: dict, seed: int) -> Rendered:
        return render_circuit(spec, seed)

    def evidence_absent(self, spec, geom, hide_key):
        if "," in hide_key:
            return all(self.evidence_absent(spec, geom, k) for k in hide_key.split(","))
        ids = {t["text"] for t in geom["texts"]}
        if hide_key.startswith("label:"):
            cid = hide_key[6:]
            return cid not in ids and any(o["target"] == hide_key for o in geom["occluders"])
        if hide_key.startswith("occlude:"):
            cid = hide_key[8:]
            occ = [o for o in geom["occluders"] if o["target"] == cid]
            if not occ or cid in ids:
                return False
            if cid == geom["battery"]["label"]:
                return False
            ob = occ[0]["bbox"]
            c = next((c for c in geom["comps"] if c["occluded"] and c["bbox"] == ob), None)
            return c is not None or geom["battery"].get("occluded", False)
        return False

    def cv_check(self, image, spec, template, params):
        """Count tinted-fill symbols by flat-colour masks + connected components."""
        if template.id != "count_type" or params["type"] not in FILL:
            return None
        arr = np.asarray(image.convert("RGB")).astype(int)
        m = (np.abs(arr - np.array(FILL[params["type"]])).max(axis=2) <= 1).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))  # merge pieces split by symbol strokes
        num, _, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=4)
        n = sum(1 for i in range(1, num) if stats[i][cv2.CC_STAT_AREA] > 60)
        return answers_equal("integer", n, template.solve_primary(spec, params))
