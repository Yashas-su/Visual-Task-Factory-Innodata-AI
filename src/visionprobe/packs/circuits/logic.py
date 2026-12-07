"""Circuit logic: tree utilities (primary), netlists (spec- or geometry-derived) and an MNA simulator.

* Primary answers use the series-parallel *tree* directly.
* Secondary answers (and V2 geometry answers) use a **netlist** (list of two-terminal edges) solved with
  modified nodal analysis, i.e. a real circuit simulation.
"""
from __future__ import annotations

import copy
import re
from typing import Iterator

import networkx as nx
import numpy as np

from ...core.rng import make_np_rng

TYPE_LETTER = {"resistor": "R", "lamp": "L", "switch": "S", "fuse": "F", "motor": "M"}
LETTER_TYPE = {v: k for k, v in TYPE_LETTER.items()}
PLURAL = {"resistor": "resistors", "lamp": "lamps", "switch": "switches", "fuse": "fuses", "motor": "motors"}
FIXED_OHMS = {"lamp": 60.0, "motor": 25.0, "fuse": 0.01}
SW_CLOSED = 0.001
RES_VALUES = [100, 220, 330, 470, 680, 1000, 2200, 4700]
GMIN = 1e-12
I_EPS = 1e-6


def fmt_ohms(v: float) -> str:
    return f"{v / 1000:g} kΩ" if v >= 1000 else f"{v:g} Ω"


def parse_ohms(text: str) -> float:
    m = re.match(r"\s*([\d.]+)\s*(k?)", text.replace("Ω", ""))
    if not m:
        raise ValueError(f"bad resistance label {text!r}")
    return float(m.group(1)) * (1000.0 if m.group(2) == "k" else 1.0)


# ------------------------------------------------------------------ tree utilities (primary)
def leaves(node: dict) -> Iterator[dict]:
    if node["t"] == "C":
        yield node
    else:
        for c in node["c"]:
            yield from leaves(c)


def leaf_by_id(spec: dict, cid: str) -> dict:
    return next(l for l in leaves(spec["tree"]) if l["id"] == cid)


def leaf_ids(spec: dict) -> list[str]:
    return [l["id"] for l in leaves(spec["tree"])]


def _conducts(node: dict, open_ids: frozenset) -> bool:
    t = node["t"]
    if t == "C":
        return not (node["type"] == "switch" and node["id"] in open_ids)
    if t == "S":
        return all(_conducts(c, open_ids) for c in node["c"])
    return any(_conducts(c, open_ids) for c in node["c"])


def open_set(spec: dict, toggle: tuple[str, ...] = (), force_open: tuple[str, ...] = ()) -> frozenset:
    """Switches that are open as drawn, with ``toggle`` flipped and ``force_open`` opened."""
    s = {l["id"] for l in leaves(spec["tree"]) if l["type"] == "switch" and l.get("state") == "open"}
    for t in toggle:
        s ^= {t}
    s |= set(force_open)
    return frozenset(s)


def live_ids(spec: dict, opens: frozenset | None = None) -> set[str]:
    """Components carrying current: root conducts and every node on the path to the leaf conducts."""
    opens = open_set(spec) if opens is None else opens
    out: set[str] = set()

    def walk(node: dict, ok: bool) -> None:
        if node["t"] == "C":
            if ok and _conducts(node, opens):
                out.add(node["id"])
            return
        ok2 = ok and _conducts(node, opens)
        for c in node["c"]:
            walk(c, ok2)

    walk(spec["tree"], True)
    return out


def _paths(node: dict, prefix: list, out: dict) -> None:
    if node["t"] == "C":
        out[node["id"]] = prefix
        return
    for i, c in enumerate(node["c"]):
        _paths(c, prefix + [(node, i)], out)


def relation_tree(spec: dict, x: str, y: str) -> str:
    """series / parallel / neither, from the tree (switches treated as closed)."""
    paths: dict = {}
    _paths(spec["tree"], [], paths)
    px, py = paths[x], paths[y]
    k = 0
    while k < min(len(px), len(py)) and px[k][0] is py[k][0] and px[k][1] == py[k][1]:
        k += 1
    # k = number of shared (node, child) steps; the LCA is the node at index k (diverging child indices)
    if k >= len(px) or k >= len(py):
        return "neither"
    lca = px[k][0]
    if lca is not py[k][0]:
        return "neither"
    if lca["t"] == "S":
        no_p_x = all(n["t"] != "P" for n, _ in px[k + 1:])
        no_p_y = all(n["t"] != "P" for n, _ in py[k + 1:])
        return "series" if (no_p_x and no_p_y) else "neither"
    direct_x, direct_y = len(px) == k + 1, len(py) == k + 1
    return "parallel" if (direct_x and direct_y) else "neither"


# ------------------------------------------------------------------ netlists
def netlist_from_spec(spec: dict) -> dict:
    counter = [0]
    edges: list[dict] = []

    def newnode() -> int:
        counter[0] += 1
        return counter[0]

    def build(node: dict, a: int, b: int) -> None:
        if node["t"] == "C":
            edges.append({"id": node["id"], "type": node["type"], "n1": a, "n2": b, "open": node.get("state") == "open",
                          "ohms": float(node["ohms"]) if node["type"] == "resistor" else FIXED_OHMS.get(node["type"])})
        elif node["t"] == "S":
            cur = a
            for i, c in enumerate(node["c"]):
                nxt = b if i == len(node["c"]) - 1 else newnode()
                build(c, cur, nxt)
                cur = nxt
        else:
            for c in node["c"]:
                build(c, a, b)

    a, b = newnode(), newnode()
    build(spec["tree"], a, b)
    return {"edges": edges, "battery": {"id": spec["source"]["id"], "n_pos": a, "n_neg": b, "volts": float(spec["source"]["volts"])}}


def netlist_from_geom(geom: dict) -> dict:
    """Rebuild a netlist from drawn wire segments and component terminals (union-find on endpoints)."""
    parent: dict = {}

    def key(p) -> tuple:
        return (round(p[0] * 2) / 2, round(p[1] * 2) / 2)

    def find(a):
        parent.setdefault(a, a)
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    for w in geom["wires"]:
        union(key(w[:2]), key(w[2:]))
    ids: dict = {}

    def node(p) -> int:
        r = find(key(p))
        return ids.setdefault(r, len(ids) + 1)

    edges = []
    for c in geom["comps"]:
        if c["symbol"] is None or c["label"] is None:
            raise ValueError("component evidence not drawn")
        typ = c["symbol"]
        ohms = parse_ohms(c["value_text"]) if typ == "resistor" else FIXED_OHMS.get(typ)
        edges.append({"id": c["label"], "type": typ, "n1": node(c["tin"]), "n2": node(c["tout"]), "open": bool(c["open"]), "ohms": ohms})
    b = geom["battery"]
    return {"edges": edges, "battery": {"id": b["label"], "n_pos": node(b["tpos"]), "n_neg": node(b["tneg"]),
                                        "volts": float(b["volts_text"].replace("V", "").strip())}}


def to_graph(net: dict) -> nx.MultiGraph:
    g = nx.MultiGraph()
    for e in net["edges"]:
        g.add_edge(e["n1"], e["n2"], key=e["id"], **{k: e[k] for k in ("type", "open", "ohms")})
    return g


# ------------------------------------------------------------------ MNA simulation
def simulate(net: dict, open_ids: set[str] | None = None, ohms_override: dict | None = None,
             switches_closed: bool = False) -> dict:
    """Solve DC node voltages; returns ``{id: (current, voltage_drop)}`` for every edge.

    ``open_ids`` overrides which switches are open (default: as drawn). Open switches are removed from
    the circuit. A tiny leak to ground keeps isolated sub-networks solvable.
    """
    edges = net["edges"]
    bat = net["battery"]
    nodes = sorted({e["n1"] for e in edges} | {e["n2"] for e in edges} | {bat["n_pos"], bat["n_neg"]})
    idx = {n: i for i, n in enumerate(nodes)}
    n = len(nodes)
    G = np.zeros((n, n))
    res: dict = {}
    for e in edges:
        is_open = (e["id"] in open_ids) if open_ids is not None else e["open"]
        if e["type"] == "switch" and switches_closed:
            is_open = False
        if e["type"] == "switch" and is_open:
            res[e["id"]] = None
            continue
        r = (ohms_override or {}).get(e["id"])
        if r is None:
            r = SW_CLOSED if e["type"] == "switch" else e["ohms"]
        res[e["id"]] = r
        g = 1.0 / r
        i, j = idx[e["n1"]], idx[e["n2"]]
        G[i, i] += g
        G[j, j] += g
        G[i, j] -= g
        G[j, i] -= g
    G += np.eye(n) * GMIN
    V = np.zeros(n)
    known = {idx[bat["n_neg"]]: 0.0, idx[bat["n_pos"]]: bat["volts"]}
    unk = [i for i in range(n) if i not in known]
    if unk:
        rhs = -sum(G[np.ix_(unk, [k])][:, 0] * v for k, v in known.items())
        V[unk] = np.linalg.solve(G[np.ix_(unk, unk)], rhs)
    for k, v in known.items():
        V[k] = v
    out = {}
    for e in edges:
        r = res[e["id"]]
        if r is None:
            out[e["id"]] = (0.0, 0.0)
        else:
            dv = V[idx[e["n1"]]] - V[idx[e["n2"]]]
            out[e["id"]] = (dv / r, dv)
    return out


def live_from_net(net: dict, open_ids: set[str] | None = None) -> set[str]:
    return {k for k, (i, _) in simulate(net, open_ids).items() if abs(i) > I_EPS}


def drawn_open(net: dict) -> set[str]:
    return {e["id"] for e in net["edges"] if e["type"] == "switch" and e["open"]}


def relation_from_net(net: dict, x: str, y: str, draws: int = 4) -> str:
    """Classify by simulation with random resistances: series = same current, parallel = same voltage."""
    rng = make_np_rng("relation", x, y, len(net["edges"]))
    same_i, same_v, diff_i, diff_v = True, True, False, False
    for _ in range(draws):
        ov = {e["id"]: float(rng.integers(20, 900)) for e in net["edges"]}
        out = simulate(net, switches_closed=True, ohms_override=ov)
        ix, vx = abs(out[x][0]), abs(out[x][1])
        iy, vy = abs(out[y][0]), abs(out[y][1])
        if abs(ix - iy) > 1e-7 * max(ix, iy, 1e-12):
            same_i = False
        if abs(vx - vy) > 1e-7 * max(vx, vy, 1e-12):
            same_v = False
    if same_i and not same_v:
        return "series"
    if same_v and not same_i:
        return "parallel"
    return "neither"


# ------------------------------------------------------------------ spec editing helpers
def retype(spec: dict, cid: str, new_type: str) -> dict:
    """Return a copy where leaf ``cid`` becomes ``new_type`` (only the label letter changes)."""
    s = copy.deepcopy(spec)
    for l in leaves(s["tree"]):
        if l["id"] == cid:
            num = cid[1:]
            l["type"] = new_type
            l["id"] = TYPE_LETTER[new_type] + num
            if new_type == "resistor":
                l["ohms"] = 470
            else:
                l.pop("ohms", None)
            if new_type == "switch":
                l["state"] = "closed"
            else:
                l.pop("state", None)
    return s


def toggle_switch(spec: dict, cid: str) -> dict:
    s = copy.deepcopy(spec)
    for l in leaves(s["tree"]):
        if l["id"] == cid:
            l["state"] = "closed" if l.get("state") == "open" else "open"
    return s
