"""Question templates for the floor-plans pack."""
from __future__ import annotations

import copy
import math
from typing import Any

from ...core.pack import SubQ, TemplateDef
from . import logic as L

M_OPTIONS = [0.5, 1.0, 1.5, 2.0]


def _bar_m(spec: dict) -> float:
    return L.BAR_CELLS * spec["m_per_cell"]


def _doors(spec: dict) -> list[dict]:
    return spec["doors"]


def _block(spec: dict, did: str, val: bool = True) -> dict:
    s = copy.deepcopy(spec)
    for d in s["doors"]:
        if d["id"] == did:
            d["blocked"] = val
    return s


def _rescale(spec: dict, m: float) -> dict:
    s = copy.deepcopy(spec)
    s["m_per_cell"] = m
    return s


class PlanTemplate(TemplateDef):
    def applicable(self, spec):
        return True

    def features(self, spec, p):
        return {"n_rooms": len(spec["rooms"]), "n_doors": len(spec["doors"]), "n_exits": len(spec["exits"]),
                "n_blocked": sum(1 for d in spec["doors"] if d["blocked"])}

    def hide_key(self, spec, p):
        return p.get("hide")

    def _scale_edits(self, spec):
        return [(f"scale {spec['m_per_cell']}->{m}", _rescale(spec, m)) for m in M_OPTIONS if m != spec["m_per_cell"]]


# ---- 1-3: perception counts ----------------------------------------------------------------
class CountExits(PlanTemplate):
    id = "count_exits"
    primary = "perception"
    answer_type = "integer"
    abstain_hide = ("occlude",)
    int_range = (0, 6)

    def instantiate(self, spec, rng):
        return {"hide": f"occlude:exit:{rng.randrange(len(spec['exits']))}"}

    def question(self, spec, p):
        return "How many exits (green EXIT doors in the outer wall) does this floor plan have? Give the number only."

    def solve_primary(self, spec, p):
        return len(spec["exits"])

    def solve_secondary(self, spec, p):
        return len({(e["cx"], e["cy"]) for e in spec["exits"]})

    def solve_geometry(self, spec, geom, p):
        if any(e["occluded"] for e in geom["exits"]):
            raise ValueError("exit hidden")
        return sum(1 for t in geom["texts"] if t["role"] == "exit_label")

    def edits(self, spec, p, rng):
        out = []
        if len(spec["exits"]) > 1:
            for k in range(len(spec["exits"])):
                s2 = copy.deepcopy(spec)
                del s2["exits"][k]
                out.append((f"remove exit {k}", s2))
        return out


class CountExt(PlanTemplate):
    id = "count_extinguishers"
    primary = "perception"
    answer_type = "integer"
    abstain_hide = ("occlude",)
    int_range = (0, 8)

    def instantiate(self, spec, rng):
        if not spec["extinguishers"]:
            return None
        return {"hide": f"occlude:ext:{rng.randrange(len(spec['extinguishers']))}"}

    def question(self, spec, p):
        return "How many fire extinguishers (red squares) are shown on the plan? Give the number only."

    def solve_primary(self, spec, p):
        return len(spec["extinguishers"])

    def solve_secondary(self, spec, p):
        return len({(f["x"], f["y"]) for f in spec["extinguishers"]})

    def solve_geometry(self, spec, geom, p):
        if any(e["occluded"] for e in geom["extinguishers"]):
            raise ValueError("extinguisher hidden")
        return len(geom["extinguishers"])

    def edits(self, spec, p, rng):
        out = []
        for k in range(len(spec["extinguishers"])):
            s2 = copy.deepcopy(spec)
            del s2["extinguishers"][k]
            out.append((f"remove extinguisher {k}", s2))
        return out


class CountBlocked(PlanTemplate):
    id = "count_blocked"
    primary = "perception"
    answer_type = "integer"
    abstain_hide = ("occlude",)
    int_range = (0, 6)

    def instantiate(self, spec, rng):
        return {"hide": f"occlude:blocked:{rng.choice(spec['doors'])['id']}"}

    def question(self, spec, p):
        return "How many interior doors are marked as blocked (orange with an X)? Give the number only."

    def solve_primary(self, spec, p):
        return sum(1 for d in spec["doors"] if d["blocked"])

    def solve_secondary(self, spec, p):
        return len([d for d in spec["doors"] if d["blocked"] is True])

    def solve_geometry(self, spec, geom, p):
        if any(d["blocked"] is None for d in geom["doors"]):
            raise ValueError("door marker hidden")
        return sum(1 for d in geom["doors"] if d["blocked"])

    def edits(self, spec, p, rng):
        out = [(f"toggle {d['id']}", _block(spec, d["id"], not d["blocked"])) for d in spec["doors"]]
        rng.shuffle(out)
        return out[:5]


# ---- 4: straight-line distance via scale bar --------------------------------------------------
class DoorDistance(PlanTemplate):
    id = "door_distance"
    primary = "quantitative"
    secondary = ("perception",)
    answer_type = "numeric"
    abstain_hide = ("scale_bar",)
    numeric_range = (0.0, 40.0)

    def instantiate(self, spec, rng):
        ds = spec["doors"]
        pairs = [(a, b) for i, a in enumerate(ds) for b in ds[i + 1:] if math.hypot(a["cx"] - b["cx"], a["cy"] - b["cy"]) >= 5]
        if not pairs:
            return None
        a, b = rng.choice(pairs)
        return {"a": a["id"], "b": b["id"], "hide": "scale_bar"}

    def question(self, spec, p):
        return (f"Using the scale bar, what is the real-world straight-line distance in metres between the centres of "
                f"doors {p['a']} and {p['b']}? Give the number only.")

    def tolerance(self, spec, p):
        return {"abs": round(0.3 * _bar_m(spec), 4), "rel": 0.08}

    def _d(self, spec, p):
        da = next(d for d in spec["doors"] if d["id"] == p["a"])
        db = next(d for d in spec["doors"] if d["id"] == p["b"])
        return da, db

    def solve_primary(self, spec, p):
        da, db = self._d(spec, p)
        return round(math.hypot(da["cx"] - db["cx"], da["cy"] - db["cy"]) * spec["m_per_cell"], 4)

    def solve_secondary(self, spec, p):
        plan = L.plan_from_spec(spec)
        pa = next(d["pos"] for d in plan["doors"] if d["id"] == p["a"])
        pb = next(d["pos"] for d in plan["doors"] if d["id"] == p["b"])
        return round(math.dist(pa, pb) * plan["unit"], 4)

    def solve_geometry(self, spec, geom, p):
        plan = L.plan_from_geom(geom)
        pa = next(d["pos"] for d in plan["doors"] if d["id"] == p["a"])
        pb = next(d["pos"] for d in plan["doors"] if d["id"] == p["b"])
        return round(math.dist(pa, pb) * plan["unit"], 4)

    def edits(self, spec, p, rng):
        return self._scale_edits(spec)

    def subquestions(self, spec, p):
        return [SubQ("What real-world length, in metres, does the scale bar represent? Give the number only.", "numeric", _bar_m(spec), {"abs": 0.0})]


# ---- 5: shortest exit path --------------------------------------------------------------------
class ExitPath(PlanTemplate):
    id = "exit_path_length"
    primary = "multistep"
    secondary = ("structural", "quantitative")
    answer_type = "numeric"
    multistep = True
    abstain_hide = ("scale_bar",)
    numeric_range = (0.0, 80.0)

    def instantiate(self, spec, rng):
        plan = L.plan_from_spec(spec)
        rooms = [r["id"] for r in spec["rooms"] if L.shortest_exit_metres(plan, r["id"])]
        rooms = [r for r in rooms if L.shortest_exit_metres(plan, r) / spec["m_per_cell"] >= 6]
        if not rooms:
            return None
        return {"room": rng.choice(rooms), "hide": "scale_bar"}

    def question(self, spec, p):
        return (f"What is the length in metres of the shortest walking route from the centre of Room {p['room']} to the nearest "
                "exit? Walk in straight segments from room centre to door centre to the next room centre and so on, ending at the "
                "exit door; blocked doors cannot be used. Give the number only.")

    def tolerance(self, spec, p):
        return {"abs": round(0.5 * _bar_m(spec), 4), "rel": 0.12}

    def margin_ok(self, spec, p):
        plan = L.plan_from_spec(spec)
        ed = sorted(L.exit_distances(plan, p["room"]).values())
        if not ed:
            return False, "no exit reachable"
        return True, ""

    def solve_primary(self, spec, p):
        return L.shortest_exit_metres(L.plan_from_spec(spec), p["room"])

    def solve_secondary(self, spec, p):
        return L.nx_shortest_exit_metres(L.plan_from_spec(spec), p["room"])

    def solve_geometry(self, spec, geom, p):
        return L.nx_shortest_exit_metres(L.plan_from_geom(geom), p["room"])

    def edits(self, spec, p, rng):
        out = list(self._scale_edits(spec))
        plan = L.plan_from_spec(spec)
        for d in spec["doors"]:
            if not d["blocked"]:
                out.append((f"block {d['id']}", _block(spec, d["id"])))
        return out

    def subquestions(self, spec, p):
        return [SubQ("What real-world length, in metres, does the scale bar represent? Give the number only.", "numeric", _bar_m(spec), {"abs": 0.0})]


# ---- 6: reachability with a blocked door --------------------------------------------------------
class Reachable(PlanTemplate):
    id = "reachable_blocked"
    primary = "structural"
    secondary = ()
    answer_type = "boolean"
    abstain_hide = ("label",)

    def instantiate(self, spec, rng):
        ids = [r["id"] for r in spec["rooms"]]
        plan0 = L.plan_from_spec(spec)
        combos = []
        for x in ids:
            for y in ids:
                if x != y and L.reachable_bfs(plan0, x, y):
                    combos.append((x, y))
        if not combos:
            return None
        x, y = rng.choice(combos)
        open_doors = [d["id"] for d in spec["doors"] if not d["blocked"]]
        if not open_doors:
            return None
        want = rng.random() < 0.5
        cands = []
        for z in open_doors:
            r = L.reachable_bfs(L.plan_from_spec(spec, (z,)), x, y)
            cands.append((z, r))
        pick = [z for z, r in cands if r == want] or [z for z, _ in cands]
        z = rng.choice(pick)
        res = dict(cands)[z]
        decoys = [zz for zz, rr in cands if rr != res and zz != z]
        hide = f"label:door:{z},label:door:{rng.choice(decoys)}" if decoys else None
        return {"x": x, "y": y, "z": z, "hide": hide}

    def question(self, spec, p):
        return (f"Blocked doors are drawn in orange with an X and cannot be used. If door {p['z']} were also blocked, could a person "
                f"in Room {p['x']} still walk to Room {p['y']} through the remaining doors? Answer yes or no.")

    def solve_primary(self, spec, p):
        return L.reachable_bfs(L.plan_from_spec(spec, (p["z"],)), p["x"], p["y"])

    def solve_secondary(self, spec, p):
        return L.nx_reachable(L.plan_from_spec(spec, (p["z"],)), p["x"], p["y"])

    def solve_geometry(self, spec, geom, p):
        return L.nx_reachable(L.plan_from_geom(geom, (p["z"],)), p["x"], p["y"])

    def edits(self, spec, p, rng):
        out = []
        for d in spec["doors"]:
            out.append((f"toggle {d['id']}", _block(spec, d["id"], not d["blocked"])))
        rng.shuffle(out)
        return out


# ---- 7: nearest exit's room ----------------------------------------------------------------------
class ClosestExit(PlanTemplate):
    id = "closest_exit_room"
    primary = "structural"
    secondary = ("multistep",)
    answer_type = "categorical"
    multistep = True
    abstain_hide = ("occlude",)

    def instantiate(self, spec, rng):
        plan = L.plan_from_spec(spec)
        cands = []
        for r in spec["rooms"]:
            ed = L.exit_distances(plan, r["id"])
            if len(ed) >= 2:
                s = sorted(ed.items(), key=lambda kv: kv[1])
                if s[1][1] >= 1.15 * s[0][1] and plan["exits"][s[0][0]]["room"] != plan["exits"][s[1][0]]["room"]:
                    cands.append((r["id"], s[0][0]))
        if not cands:
            return None
        room, k = rng.choice(cands)
        return {"room": room, "hide": f"occlude:exit:{k}"}

    def question(self, spec, p):
        return (f"Which room contains the exit that is nearest by walking route to Room {p['room']}? "
                "Blocked doors cannot be used. Answer with the room letter.")

    def choices(self, spec, p):
        return sorted({e["room"] for e in spec["exits"]})

    def solve_primary(self, spec, p):
        return L.nearest_exit_room(L.plan_from_spec(spec), p["room"])

    def solve_secondary(self, spec, p):
        return L.nx_nearest_exit_room(L.plan_from_spec(spec), p["room"])

    def solve_geometry(self, spec, geom, p):
        return L.nx_nearest_exit_room(L.plan_from_geom(geom), p["room"])

    def margin_ok(self, spec, p):
        plan = L.plan_from_spec(spec)
        s = sorted(L.exit_distances(plan, p["room"]).values())
        return (len(s) >= 2 and s[1] >= 1.15 * s[0], "nearest exit not clearly nearest")

    def edits(self, spec, p, rng):
        out = [(f"block {d['id']}", _block(spec, d["id"])) for d in spec["doors"] if not d["blocked"]]
        rng.shuffle(out)
        return out


ALL_TEMPLATES = [CountExits, CountExt, CountBlocked, DoorDistance, ExitPath, Reachable, ClosestExit]
