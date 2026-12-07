"""Floor plans and evacuation safety pack."""
from __future__ import annotations

import math
import random
import string

import cv2
import numpy as np

from ...core.answers import answers_equal
from ...core.pack import DomainPack, Rendered
from .logic import CELL, OY
from .render import BLOCK, FIRE, GREEN, render_plan
from .templates import ALL_TEMPLATES, M_OPTIONS

DIMS = {1: (16, 12), 2: (22, 14), 3: (26, 16)}
NROOMS = {1: (4, 5), 2: (6, 8), 3: (9, 11)}
MIN_DIM = 4


def _bsp(rng: random.Random, W: int, H: int, n: int) -> list[list[int]]:
    rooms = [[0, 0, W, H]]
    while len(rooms) < n:
        rooms.sort(key=lambda r: -(r[2] * r[3]))
        done = False
        for r in rooms:
            x, y, w, h = r
            horiz = w >= h if abs(w - h) > 2 else rng.random() < 0.5
            if horiz and w >= 2 * MIN_DIM:
                cut = rng.randint(MIN_DIM, w - MIN_DIM)
                rooms.remove(r)
                rooms += [[x, y, cut, h], [x + cut, y, w - cut, h]]
                done = True
                break
            if (not horiz or w < 2 * MIN_DIM) and h >= 2 * MIN_DIM:
                cut = rng.randint(MIN_DIM, h - MIN_DIM)
                rooms.remove(r)
                rooms += [[x, y, w, cut], [x, y + cut, w, h - cut]]
                done = True
                break
        if not done:
            break
    return rooms


class FloorPlansPack(DomainPack):
    name = "floorplans"
    title = "Floor plans and evacuation safety"
    domains = ("building safety", "evacuation")
    risk_weight = 2.5
    risk_rationale = ("Evacuation routing, exit counts and distances read from plans inform fire-safety and emergency "
                      "decisions; wrong routes or distances cost time that people may not have.")
    check_text_collisions = True

    def templates(self):
        return [t() for t in ALL_TEMPLATES]

    def generate_spec(self, rng: random.Random, difficulty: int) -> dict:
        W, H = DIMS[difficulty]
        for _attempt in range(50):
            rects = _bsp(rng, W, H, rng.randint(*NROOMS[difficulty]))
            rects.sort(key=lambda r: (r[1], r[0]))
            ids = string.ascii_uppercase
            rooms = [{"id": ids[i], "x": r[0], "y": r[1], "w": r[2], "h": r[3]} for i, r in enumerate(rects)]
            # candidate doors on shared walls
            cands = []
            for i, a in enumerate(rooms):
                for b in rooms[i + 1:]:
                    if a["x"] + a["w"] == b["x"] or b["x"] + b["w"] == a["x"]:
                        lo, hi = max(a["y"], b["y"]), min(a["y"] + a["h"], b["y"] + b["h"])
                        if hi - lo >= 3:
                            wall = b["x"] if a["x"] + a["w"] == b["x"] else a["x"]
                            cands.append({"a": a["id"], "b": b["id"], "cx": float(wall), "cy": (lo + hi) / 2.0, "orient": "v"})
                    if a["y"] + a["h"] == b["y"] or b["y"] + b["h"] == a["y"]:
                        lo, hi = max(a["x"], b["x"]), min(a["x"] + a["w"], b["x"] + b["w"])
                        if hi - lo >= 3:
                            wall = b["y"] if a["y"] + a["h"] == b["y"] else a["y"]
                            cands.append({"a": a["id"], "b": b["id"], "cx": (lo + hi) / 2.0, "cy": float(wall), "orient": "h"})
            parent = {r["id"]: r["id"] for r in rooms}

            def find(x):
                while parent[x] != x:
                    parent[x] = parent[parent[x]]
                    x = parent[x]
                return x

            rng.shuffle(cands)
            doors, extra = [], []
            for c in cands:
                ra, rb = find(c["a"]), find(c["b"])
                if ra != rb:
                    parent[ra] = rb
                    doors.append(c)
                else:
                    extra.append(c)
            if len({find(r["id"]) for r in rooms}) != 1:
                continue
            seen_pairs = {(d["a"], d["b"]) for d in doors}
            for c in extra:
                if rng.random() < 0.4 and (c["a"], c["b"]) not in seen_pairs:
                    doors.append(c)
                    seen_pairs.add((c["a"], c["b"]))
            doors.sort(key=lambda d: (d["cy"], d["cx"]))
            for k, d in enumerate(doors):
                d["id"] = f"D{k + 1}"
                d["blocked"] = False
                d["lab"] = rng.choice([1, -1])
            # exits on the outer boundary
            exitable = []
            for r in rooms:
                sides = []
                if r["x"] == 0:
                    sides.append("L")
                if r["x"] + r["w"] == W:
                    sides.append("R")
                if r["y"] == 0:
                    sides.append("T")
                if r["y"] + r["h"] == H:
                    sides.append("B")
                if sides:
                    exitable.append((r, sides))
            n_exits = min(len(exitable), rng.choice([1, 2] if difficulty == 1 else [2, 3]))
            if n_exits < 1:
                continue
            exits = []
            for r, sides in rng.sample(exitable, n_exits):
                s = rng.choice(sides)
                if s in "LR":
                    cy = float(rng.randint(2 * r["y"] + 3, 2 * (r["y"] + r["h"]) - 3)) / 2.0
                    exits.append({"room": r["id"], "cx": 0.0 if s == "L" else float(W), "cy": cy, "orient": "v",
                                  "out": [-1, 0] if s == "L" else [1, 0]})
                else:
                    cx = float(rng.randint(2 * r["x"] + 3, 2 * (r["x"] + r["w"]) - 3)) / 2.0
                    exits.append({"room": r["id"], "cx": cx, "cy": 0.0 if s == "T" else float(H), "orient": "h",
                                  "out": [0, -1] if s == "T" else [0, 1]})
            # extinguishers
            exts = []
            for _ in range(rng.randint(2, 5)):
                for _try in range(40):
                    r = rng.choice(rooms)
                    x = r["x"] + 1 + rng.random() * (r["w"] - 2)
                    y = r["y"] + 1 + rng.random() * (r["h"] - 2)
                    x, y = round(x * 2) / 2, round(y * 2) / 2
                    if math.hypot(x - (r["x"] + r["w"] / 2), y - (r["y"] + r["h"] / 2)) < 1.6:
                        continue
                    if any(math.hypot(x - d["cx"], y - d["cy"]) < 1.8 for d in doors):
                        continue
                    if any(math.hypot(x - f["x"], y - f["y"]) < 1.5 for f in exts):
                        continue
                    exts.append({"room": r["id"], "x": x, "y": y})
                    break
            if difficulty >= 2:
                for d in rng.sample(doors, min(len(doors), rng.choice([0, 1, 1, 2]))):
                    d["blocked"] = True
            return {"pack": "floorplans", "difficulty": difficulty, "W": W, "H": H, "m_per_cell": rng.choice(M_OPTIONS),
                    "rooms": rooms, "doors": doors, "exits": exits, "extinguishers": exts, "hide": []}
        raise RuntimeError("could not generate a connected floor plan")

    def render(self, spec: dict, seed: int) -> Rendered:
        return render_plan(spec, seed)

    # ---------------------------------------------------------------- verifier hooks
    def evidence_absent(self, spec, geom, hide_key):
        if "," in hide_key:
            return all(self.evidence_absent(spec, geom, k) for k in hide_key.split(","))
        roles = {t["role"] for t in geom["texts"]}
        if hide_key == "scale_bar":
            return geom["scale_bar"] is None and not ({"scale_label", "scale_word"} & roles)
        tgt = hide_key.split(":", 1)[1] if ":" in hide_key else hide_key
        occ = [o for o in geom["occluders"] if o["target"] == tgt or o["target"] == hide_key]
        if hide_key.startswith("label:door:"):
            did = hide_key.rsplit(":", 1)[1]
            return bool(occ) and did not in {t["text"] for t in geom["texts"]}
        if hide_key.startswith("occlude:exit:"):
            k = int(hide_key.rsplit(":", 1)[1])
            return bool(occ) and geom["exits"][k]["occluded"]
        if hide_key.startswith("occlude:ext:"):
            k = int(hide_key.rsplit(":", 1)[1])
            return bool(occ) and geom["extinguishers"][k]["occluded"]
        if hide_key.startswith("occlude:blocked:"):
            return bool(occ)
        return False

    def cv_check(self, image, spec, template, params):
        """Count flat-colour markers (exits / extinguishers / blocked doors) inside the plan area."""
        colour = {"count_exits": GREEN, "count_extinguishers": FIRE, "count_blocked": BLOCK}.get(template.id)
        if colour is None:
            return None
        arr = np.asarray(image.convert("RGB")).astype(int)
        m = (np.abs(arr - np.array(colour)).max(axis=2) <= 1).astype(np.uint8)
        if template.id == "count_blocked":
            m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        plan_bottom = OY + spec["H"] * CELL + 12
        num, _, stats, cent = cv2.connectedComponentsWithStats(m, connectivity=4)
        n = 0
        for i in range(1, num):
            st = stats[i]
            fill = st[cv2.CC_STAT_AREA] / float(st[cv2.CC_STAT_WIDTH] * st[cv2.CC_STAT_HEIGHT])
            if st[cv2.CC_STAT_AREA] >= 100 and fill > 0.8 and min(st[cv2.CC_STAT_WIDTH], st[cv2.CC_STAT_HEIGHT]) >= 6 and cent[i][1] < plan_bottom:
                n += 1
        return answers_equal("integer", n, template.solve_primary(spec, params))
