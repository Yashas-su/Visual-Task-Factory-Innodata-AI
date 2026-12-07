"""Floor-plan graph logic.

``plan_from_spec`` / ``plan_from_geom`` produce the same abstract *plan* (room centres, door positions,
exits, a metres-per-unit factor). The primary solvers use a hand-written heap Dijkstra / BFS; the
second solvers use networkx. V2 builds the plan from the *drawn* rectangles and scale bar.
"""
from __future__ import annotations

import heapq
import math
import re

import networkx as nx

CELL = 28
OX, OY = 60, 84
BAR_CELLS = 5


# ------------------------------------------------------------------ plans
def plan_from_spec(spec: dict, blocked_extra: tuple[str, ...] = ()) -> dict:
    rooms = {r["id"]: (r["x"] + r["w"] / 2.0, r["y"] + r["h"] / 2.0) for r in spec["rooms"]}
    doors = [{"id": d["id"], "a": d["a"], "b": d["b"], "pos": (d["cx"], d["cy"]),
              "blocked": bool(d["blocked"]) or d["id"] in blocked_extra} for d in spec["doors"]]
    exits = [{"room": e["room"], "pos": (e["cx"], e["cy"])} for e in spec["exits"]]
    return {"unit": float(spec["m_per_cell"]), "rooms": rooms, "doors": doors, "exits": exits}


def plan_from_geom(geom: dict, blocked_extra: tuple[str, ...] = ()) -> dict:
    """Rebuild the plan from drawn rectangles; the metric scale comes from the drawn scale bar."""
    sb = geom.get("scale_bar")
    if not sb:
        raise ValueError("no scale bar drawn")
    m = re.search(r"([\d.]+)\s*m", sb["label"])
    unit = float(m.group(1)) / sb["px"]  # metres per pixel
    rooms, rects = {}, {}
    for r in geom["rooms"]:
        if r["label"] is None:
            raise ValueError("room label not drawn")
        x0, y0, x1, y1 = r["rect"]
        rects[r["label"]] = (x0, y0, x1, y1)
        rooms[r["label"]] = ((x0 + x1) / 2.0, (y0 + y1) / 2.0)

    def room_at(px: float, py: float):
        for rid, (x0, y0, x1, y1) in rects.items():
            if x0 + 1 < px < x1 - 1 and y0 + 1 < py < y1 - 1:
                return rid
        return None

    doors = []
    for d in geom["doors"]:
        cx, cy = d["center"]
        off = 8.0
        p1, p2 = ((cx - off, cy), (cx + off, cy)) if d["orient"] == "v" else ((cx, cy - off), (cx, cy + off))
        a, b = room_at(*p1), room_at(*p2)
        if a is None:
            a, b = b, a
        if d["label"] is None:
            raise ValueError("door label not drawn")
        doors.append({"id": d["label"], "a": a, "b": b, "pos": (cx, cy), "blocked": bool(d["blocked"]) or d["label"] in blocked_extra})
    exits = []
    for e in geom["exits"]:
        cx, cy = e["center"]
        off = 8.0
        p1, p2 = ((cx - off, cy), (cx + off, cy)) if e["orient"] == "v" else ((cx, cy - off), (cx, cy + off))
        exits.append({"room": room_at(*p1) or room_at(*p2), "pos": (cx, cy)})
    return {"unit": unit, "rooms": rooms, "doors": doors, "exits": exits}


def _dist(a, b) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


# ------------------------------------------------------------------ primary: custom Dijkstra / BFS
def _adjacency(plan: dict) -> dict:
    adj: dict = {}

    def add(u, v, w):
        adj.setdefault(u, []).append((v, w))
        adj.setdefault(v, []).append((u, w))

    for rid in plan["rooms"]:
        adj.setdefault(("R", rid), [])
    for d in plan["doors"]:
        if d["blocked"] or d["a"] is None or d["b"] is None:
            continue
        for side in (d["a"], d["b"]):
            add(("R", side), ("D", d["id"]), _dist(plan["rooms"][side], d["pos"]))
    for k, e in enumerate(plan["exits"]):
        add(("R", e["room"]), ("X", k), _dist(plan["rooms"][e["room"]], e["pos"]))
    return adj


def dijkstra(plan: dict, src_room: str) -> dict:
    """Shortest distance (plan units) from a room centre to every node."""
    adj = _adjacency(plan)
    dist = {("R", src_room): 0.0}
    pq = [(0.0, ("R", src_room))]
    while pq:
        d, u = heapq.heappop(pq)
        if d > dist.get(u, 1e18):
            continue
        for v, w in adj.get(u, []):
            nd = d + w
            if nd < dist.get(v, 1e18):
                dist[v] = nd
                heapq.heappush(pq, (nd, v))
    return dist


def exit_distances(plan: dict, room: str) -> dict[int, float]:
    dist = dijkstra(plan, room)
    return {k: dist[("X", k)] for k in range(len(plan["exits"])) if ("X", k) in dist}


def shortest_exit_metres(plan: dict, room: str) -> float | None:
    ed = exit_distances(plan, room)
    return round(min(ed.values()) * plan["unit"], 4) if ed else None


def nearest_exit_room(plan: dict, room: str) -> str | None:
    ed = exit_distances(plan, room)
    if not ed:
        return None
    k = min(ed, key=lambda i: (ed[i], plan["exits"][i]["room"]))
    return plan["exits"][k]["room"]


def reachable_bfs(plan: dict, src: str, dst: str) -> bool:
    adj = _adjacency(plan)
    seen, stack = {("R", src)}, [("R", src)]
    while stack:
        u = stack.pop()
        if u == ("R", dst):
            return True
        for v, _ in adj.get(u, []):
            if v not in seen:
                seen.add(v)
                stack.append(v)
    return False


# ------------------------------------------------------------------ secondary: networkx
def to_nx(plan: dict) -> nx.Graph:
    g = nx.Graph()
    for rid in plan["rooms"]:
        g.add_node(f"R:{rid}")
    for d in plan["doors"]:
        if d["blocked"] or d["a"] is None or d["b"] is None:
            continue
        for side in (d["a"], d["b"]):
            g.add_edge(f"R:{side}", f"D:{d['id']}", weight=math.dist(plan["rooms"][side], d["pos"]))
    for k, e in enumerate(plan["exits"]):
        g.add_edge(f"R:{e['room']}", f"X:{k}", weight=math.dist(plan["rooms"][e["room"]], e["pos"]))
    return g


def nx_exit_distances(plan: dict, room: str) -> dict[int, float]:
    g = to_nx(plan)
    out = {}
    for k in range(len(plan["exits"])):
        try:
            out[k] = nx.dijkstra_path_length(g, f"R:{room}", f"X:{k}", weight="weight")
        except nx.NetworkXNoPath:
            pass
    return out


def nx_reachable(plan: dict, src: str, dst: str) -> bool:
    g = to_nx(plan)
    return nx.has_path(g, f"R:{src}", f"R:{dst}")


def nx_shortest_exit_metres(plan: dict, room: str) -> float | None:
    ed = nx_exit_distances(plan, room)
    return round(min(ed.values()) * plan["unit"], 4) if ed else None


def nx_nearest_exit_room(plan: dict, room: str) -> str | None:
    ed = nx_exit_distances(plan, room)
    if not ed:
        return None
    k = sorted(ed, key=lambda i: (round(ed[i], 9), plan["exits"][i]["room"]))[0]
    return plan["exits"][k]["room"]
