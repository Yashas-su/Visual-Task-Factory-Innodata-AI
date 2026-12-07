"""Question templates for the circuits pack."""
from __future__ import annotations

import copy
import random
from collections import Counter
from typing import Any

from ...core.pack import SubQ, TemplateDef
from . import logic as L


class CircuitTemplate(TemplateDef):
    """Secondary + geometry solvers share ``_solve_net`` (netlist + MNA simulation)."""

    def _solve_net(self, net: dict, params: dict) -> Any:
        raise NotImplementedError

    def solve_secondary(self, spec, params):
        return self._solve_net(L.netlist_from_spec(spec), params)

    def solve_geometry(self, spec, geom, params):
        return self._solve_net(L.netlist_from_geom(geom), params)

    def features(self, spec, params):
        ls = list(L.leaves(spec["tree"]))
        return {"n_components": len(ls), "n_switches": sum(l["type"] == "switch" for l in ls), "depth": _depth(spec["tree"])}

    def hide_key(self, spec, params):
        return params.get("hide")

    def _switch_subqs(self, spec) -> list[SubQ]:
        return [SubQ(f"Is switch {l['id']} drawn open or closed? Answer 'open' or 'closed'.", "categorical",
                     l.get("state", "closed"), None, ["open", "closed"]) for l in L.leaves(spec["tree"]) if l["type"] == "switch"][:3]


def _depth(node: dict) -> int:
    return 1 if node["t"] == "C" else 1 + max(_depth(c) for c in node["c"])


def _switches(spec: dict) -> list[str]:
    return [l["id"] for l in L.leaves(spec["tree"]) if l["type"] == "switch"]


# ---- 1. count_type ----------------------------------------------------------------------------
class CountType(CircuitTemplate):
    id = "count_type"
    primary = "perception"
    secondary = ()
    answer_type = "integer"
    abstain_hide = ("occlude",)
    int_range = (0, 9)

    def applicable(self, spec):
        return True

    def instantiate(self, spec, rng):
        present = sorted({l["type"] for l in L.leaves(spec["tree"])})
        t = rng.choice(present)
        pool = [l["id"] for l in L.leaves(spec["tree"]) if l["type"] == t]
        return {"type": t, "hide": f"occlude:{rng.choice(pool)}"}

    def question(self, spec, p):
        return f"How many {L.PLURAL[p['type']]} are in the circuit?"

    def solve_primary(self, spec, p):
        return sum(1 for l in L.leaves(spec["tree"]) if l["type"] == p["type"])

    def _solve_net(self, net, p):
        g = L.to_graph(net)
        return sum(1 for _, _, d in g.edges(data=True) if d["type"] == p["type"])

    def edits(self, spec, p, rng):
        out = []
        types = [t for t in L.TYPE_LETTER if t != p["type"]]
        for l in L.leaves(spec["tree"]):
            if l["type"] == p["type"]:
                out.append((f"{l['id']}->{types[0]}", L.retype(spec, l["id"], rng.choice(types))))
            else:
                out.append((f"{l['id']}->{p['type']}", L.retype(spec, l["id"], p["type"])))
        rng.shuffle(out)
        return out[:6]

    def features(self, spec, p):
        f = super().features(spec, p)
        f["target_type"] = p["type"]
        return f


# ---- 2. series_parallel -----------------------------------------------------------------------
class SeriesParallel(CircuitTemplate):
    id = "series_parallel"
    primary = "structural"
    secondary = ("perception",)
    answer_type = "categorical"
    abstain_hide = ("label",)

    def applicable(self, spec):
        return len(list(L.leaves(spec["tree"]))) >= 3

    def instantiate(self, spec, rng):
        ids = L.leaf_ids(spec)
        by_rel: dict[str, list] = {"series": [], "parallel": [], "neither": []}
        for i, a in enumerate(ids):
            for b in ids[i + 1:]:
                by_rel[L.relation_tree(spec, a, b)].append((a, b))
        want = rng.choice([r for r in by_rel if by_rel[r]])
        a, b = rng.choice(by_rel[want])
        # Abstention evidence: hide the labels of X *and* a decoy Z whose relation to Y differs, so the
        # two unlabeled boxes cannot be told apart (hiding only X would be solvable by elimination).
        decoys = [z for z in ids if z not in (a, b) and L.relation_tree(spec, z, b) != want]
        hide = f"label:{a},label:{rng.choice(decoys)}" if decoys else None
        return {"x": a, "y": b, "hide": hide}

    def question(self, spec, p):
        return (f"Ignoring switch positions (treat every switch as closed), are components {p['x']} and {p['y']} "
                "connected in series, in parallel, or neither? Answer 'series', 'parallel' or 'neither'.")

    def choices(self, spec, p):
        return ["series", "parallel", "neither"]

    def solve_primary(self, spec, p):
        return L.relation_tree(spec, p["x"], p["y"])

    def _solve_net(self, net, p):
        return L.relation_from_net(net, p["x"], p["y"])

    def edits(self, spec, p, rng):
        out = []
        # flip the type of the lowest common ancestor-ish node: try every inner node, keep what flips
        def nodes(n, acc):
            if n["t"] != "C":
                acc.append(n)
                for c in n["c"]:
                    nodes(c, acc)
            return acc

        ids = {id(n): i for i, n in enumerate(nodes(spec["tree"], []))}
        for i in range(len(ids)):
            s2 = copy.deepcopy(spec)
            n2 = nodes(s2["tree"], [])[i]
            n2["t"] = "P" if n2["t"] == "S" else "S"
            out.append((f"node{i}: flip S/P", s2))
        return out

    def subquestions(self, spec, p):
        return []


# ---- 3. conducts ------------------------------------------------------------------------------
class Conducts(CircuitTemplate):
    id = "conducts"
    primary = "structural"
    secondary = ("multistep",)
    answer_type = "boolean"
    abstain_hide = ("occlude",)

    def applicable(self, spec):
        return bool(_switches(spec))

    def instantiate(self, spec, rng):
        sw = _switches(spec)
        cands = [l["id"] for l in L.leaves(spec["tree"]) if l["type"] != "switch"]
        rng.shuffle(cands)
        for x in cands:
            base = x in L.live_ids(spec)
            flips = [s for s in sw if (x in L.live_ids(spec, L.open_set(spec, toggle=(s,)))) != base]
            if flips:
                return {"x": x, "hide": f"occlude:{rng.choice(flips)}"}
        return None

    def question(self, spec, p):
        return f"With every switch in the position shown, does current flow through {p['x']}? Answer yes or no."

    def solve_primary(self, spec, p):
        return p["x"] in L.live_ids(spec)

    def _solve_net(self, net, p):
        return p["x"] in L.live_from_net(net)

    def edits(self, spec, p, rng):
        return [(f"toggle {s}", L.toggle_switch(spec, s)) for s in _switches(spec)]

    def subquestions(self, spec, p):
        return self._switch_subqs(spec)


# ---- 4. lose_power ----------------------------------------------------------------------------
class LosePower(CircuitTemplate):
    id = "lose_power"
    primary = "multistep"
    secondary = ("structural",)
    answer_type = "set"
    multistep = True
    abstain_hide = ("occlude",)

    def applicable(self, spec):
        return bool(_switches(spec))

    def _answer(self, spec, s):
        before = L.live_ids(spec)
        after = L.live_ids(spec, L.open_set(spec, force_open=(s,)))
        return sorted((before - after) - {s})

    def instantiate(self, spec, rng):
        sw = [l["id"] for l in L.leaves(spec["tree"]) if l["type"] == "switch" and l.get("state") != "open"]
        rng.shuffle(sw)
        for s in sw:
            ans = self._answer(spec, s)
            if ans:
                # abstention evidence: another switch whose (hidden) position would change the answer
                others = [o for o in _switches(spec) if o != s and self._answer(L.toggle_switch(spec, o), s) != ans]
                return {"switch": s, "hide": f"occlude:{rng.choice(others)}" if others else None}
        return None

    def question(self, spec, p):
        return (f"If switch {p['switch']} is opened (every other switch stays as shown), which components lose power, i.e. "
                f"stop carrying current? List their labels separated by commas (do not list {p['switch']} itself), "
                "or answer 'none'.")

    def universe(self, spec, p):
        return [i for i in L.leaf_ids(spec) if i != p["switch"]]

    def solve_primary(self, spec, p):
        return self._answer(spec, p["switch"])

    def _solve_net(self, net, p):
        before = L.live_from_net(net)
        opens = L.drawn_open(net) | {p["switch"]}
        after = L.live_from_net(net, opens)
        return sorted((before - after) - {p["switch"]})

    def edits(self, spec, p, rng):
        out = []
        for l in L.leaves(spec["tree"]):
            if l["type"] == "switch" and l["id"] != p["switch"]:
                out.append((f"toggle {l['id']}", L.toggle_switch(spec, l["id"])))
        return out

    def subquestions(self, spec, p):
        return self._switch_subqs(spec)


# ---- 5. count_live ----------------------------------------------------------------------------
class CountLive(CircuitTemplate):
    id = "count_live"
    primary = "multistep"
    secondary = ("structural",)
    answer_type = "integer"
    multistep = True
    abstain_hide = ("occlude",)
    int_range = (0, 9)

    def applicable(self, spec):
        return bool(_switches(spec))

    def instantiate(self, spec, rng):
        base = len(L.live_ids(spec))
        flips = [s for s in _switches(spec) if len(L.live_ids(spec, L.open_set(spec, toggle=(s,)))) != base]
        if not flips:
            return None
        return {"hide": f"occlude:{rng.choice(flips)}"}

    def question(self, spec, p):
        return "With every switch in the position shown, how many components carry current? (Count each switch, resistor, lamp, fuse and motor; do not count the battery.)"

    def solve_primary(self, spec, p):
        return len(L.live_ids(spec))

    def _solve_net(self, net, p):
        return len(L.live_from_net(net))

    def edits(self, spec, p, rng):
        return [(f"toggle {s}", L.toggle_switch(spec, s)) for s in _switches(spec)]

    def subquestions(self, spec, p):
        return self._switch_subqs(spec)


# ---- 6. battery_volts -------------------------------------------------------------------------
class BatteryVolts(CircuitTemplate):
    id = "battery_volts"
    primary = "perception"
    secondary = ()
    answer_type = "numeric"
    abstain_hide = ("occlude",)
    numeric_range = (0.0, 30.0)

    def applicable(self, spec):
        return True

    def instantiate(self, spec, rng):
        return {"hide": f"occlude:{spec['source']['id']}"}

    def question(self, spec, p):
        return "What is the battery voltage in volts? Give the number only."

    def tolerance(self, spec, p):
        return {"abs": 0.0}

    def solve_primary(self, spec, p):
        return float(spec["source"]["volts"])

    def _solve_net(self, net, p):
        return float(net["battery"]["volts"])

    def edits(self, spec, p, rng):
        out = []
        for v in (6, 9, 12, 24):
            if v != spec["source"]["volts"]:
                s2 = copy.deepcopy(spec)
                s2["source"]["volts"] = v
                out.append((f"volts->{v}", s2))
        return out


# ---- 7. read_resistance -----------------------------------------------------------------------
class ReadResistance(CircuitTemplate):
    id = "read_resistance"
    primary = "perception"
    secondary = ("quantitative",)
    answer_type = "numeric"
    abstain_hide = ("occlude",)
    numeric_range = (0.0, 5000.0)

    def applicable(self, spec):
        return any(l["type"] == "resistor" for l in L.leaves(spec["tree"]))

    def instantiate(self, spec, rng):
        x = rng.choice([l["id"] for l in L.leaves(spec["tree"]) if l["type"] == "resistor"])
        return {"x": x, "hide": f"occlude:{x}"}

    def question(self, spec, p):
        return f"What is the resistance of {p['x']} in ohms? Convert kilo-ohms to ohms and give the number only."

    def tolerance(self, spec, p):
        return {"abs": 0.0}

    def solve_primary(self, spec, p):
        return float(L.leaf_by_id(spec, p["x"])["ohms"])

    def _solve_net(self, net, p):
        return float(next(e["ohms"] for e in net["edges"] if e["id"] == p["x"]))

    def edits(self, spec, p, rng):
        out = []
        cur = L.leaf_by_id(spec, p["x"])["ohms"]
        for v in L.RES_VALUES:
            if v != cur:
                s2 = copy.deepcopy(spec)
                L.leaf_by_id(s2, p["x"])["ohms"] = v
                out.append((f"{p['x']}->{v}", s2))
        rng.shuffle(out)
        return out[:3]


ALL_TEMPLATES = [CountType, SeriesParallel, Conducts, LosePower, CountLive, BatteryVolts, ReadResistance]
