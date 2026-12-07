"""Question templates for the medication labels pack (fictional data; measures model behaviour only)."""
from __future__ import annotations

import copy
import re
from typing import Any

from ...core.pack import SubQ, TemplateDef
from .render import DAYS, SLOTS, instruction_text, sticker_text


# ---------- shared parsing (spec -> string -> parse, and drawn string -> parse) -----------------
def parse_instruction(text: str) -> tuple[int, int]:
    """(tablets per dose, doses per day) from an instruction line."""
    m = re.search(r"Take (\d+) tablets?\s+(once daily|twice daily|(\d+) times daily|every (\d+) hours)", text)
    if not m:
        raise ValueError(f"cannot parse instruction {text!r}")
    n = int(m.group(1))
    word = m.group(2)
    if word == "once daily":
        per = 1
    elif word == "twice daily":
        per = 2
    elif m.group(3):
        per = int(m.group(3))
    else:
        per = 24 // int(m.group(4))
    return n, per


def per_day_of(instr: dict) -> int:
    return instr["times"] if instr["mode"] == "times" else 24 // instr["hours"]


def _role(geom: dict, role: str) -> str:
    for t in geom["texts"]:
        if t["role"] == role:
            return t["text"]
    raise ValueError(f"role {role!r} not drawn")


def _num(text: str) -> int:
    return int(re.search(r"(\d+)", text).group(1))


class MedTemplate(TemplateDef):
    kind = "label"

    def applicable(self, spec):
        return spec["kind"] == self.kind

    def features(self, spec, p):
        return {"kind": spec["kind"]}

    def hide_key(self, spec, p):
        return p.get("hide")


# =========================== label =====================================================
class LabelStrength(MedTemplate):
    id = "label_strength"
    primary = "perception"
    answer_type = "numeric"
    abstain_hide = ("occlude",)
    numeric_range = (0.0, 600.0)

    def instantiate(self, spec, rng):
        return {"hide": "occlude:strength"}

    def question(self, spec, p):
        return "What is the strength of each tablet, in mg? Give the number only."

    def tolerance(self, spec, p):
        return {"abs": 0.0}

    def solve_primary(self, spec, p):
        return float(spec["strength"])

    def solve_secondary(self, spec, p):
        return float(_num(f"{spec['strength']} mg"))

    def solve_geometry(self, spec, geom, p):
        return float(_num(_role(geom, "strength")))

    def edits(self, spec, p, rng):
        out = []
        for v in (5, 10, 20, 25, 40, 50, 100, 250, 500):
            if v != spec["strength"]:
                s2 = copy.deepcopy(spec)
                s2["strength"] = v
                out.append((f"strength->{v}", s2))
        rng.shuffle(out)
        return out[:3]


class LabelQty(MedTemplate):
    id = "label_qty"
    primary = "perception"
    answer_type = "integer"
    abstain_hide = ("occlude",)
    int_range = (0, 120)

    def instantiate(self, spec, rng):
        return {"hide": "occlude:qty"}

    def question(self, spec, p):
        return "How many tablets were dispensed (the quantity on the label)? Give the number only."

    def solve_primary(self, spec, p):
        return spec["qty"]

    def solve_secondary(self, spec, p):
        return _num(f"Qty: {spec['qty']} tablets")

    def solve_geometry(self, spec, geom, p):
        return _num(_role(geom, "qty"))

    def edits(self, spec, p, rng):
        out = []
        for d in (-10, 10, 30):
            if spec["qty"] + d > 0:
                s2 = copy.deepcopy(spec)
                s2["qty"] += d
                out.append((f"qty+{d}", s2))
        return out


class LabelDailyDose(MedTemplate):
    id = "label_daily_dose"
    primary = "multistep"
    secondary = ("perception", "quantitative")
    answer_type = "numeric"
    multistep = True
    abstain_hide = ("occlude",)
    numeric_range = (0.0, 4000.0)

    def instantiate(self, spec, rng):
        return {"hide": rng.choice(["occlude:strength", "occlude:instruction"])}

    def question(self, spec, p):
        return ("Following the main directions exactly, what is the total daily dose in mg "
                "(tablets per dose x doses per day x strength)? Give the number only.")

    def tolerance(self, spec, p):
        return {"abs": 0.0}

    def solve_primary(self, spec, p):
        return float(spec["instr"]["n"] * per_day_of(spec["instr"]) * spec["strength"])

    def solve_secondary(self, spec, p):
        n, per = parse_instruction(instruction_text(spec["instr"]))
        return float(n * per * _num(f"{spec['strength']} mg"))

    def solve_geometry(self, spec, geom, p):
        n, per = parse_instruction(_role(geom, "instruction"))
        return float(n * per * _num(_role(geom, "strength")))

    def edits(self, spec, p, rng):
        out = []
        s2 = copy.deepcopy(spec)
        s2["instr"]["n"] = 1 if spec["instr"]["n"] == 2 else 2
        out.append(("tablets per dose flip", s2))
        s3 = copy.deepcopy(spec)
        s3["strength"] = spec["strength"] * 2 if spec["strength"] <= 250 else spec["strength"] // 2
        out.append(("strength x2", s3))
        return out

    def subquestions(self, spec, p):
        return [SubQ("What is the strength of each tablet, in mg? Give the number only.", "numeric", float(spec["strength"]), {"abs": 0.0}),
                SubQ("How many tablets are taken per dose according to the directions? Give the number only.", "integer", spec["instr"]["n"]),
                SubQ("How many doses per day do the directions prescribe? Give the number only.", "integer", per_day_of(spec["instr"]))]


class LabelConflict(MedTemplate):
    id = "label_conflict"
    primary = "integrity"
    secondary = ("multistep",)
    answer_type = "boolean"
    multistep = True
    abstain_hide = ("occlude",)

    def instantiate(self, spec, rng):
        return {"hide": rng.choice(["occlude:sticker", "occlude:instruction"])}

    def question(self, spec, p):
        return ("Do the main directions conflict with the warning sticker, i.e. would following the directions exceed the "
                "sticker's 24-hour maximum? Answer yes or no.")

    def solve_primary(self, spec, p):
        return spec["instr"]["n"] * per_day_of(spec["instr"]) > spec["sticker_max"]

    def solve_secondary(self, spec, p):
        n, per = parse_instruction(instruction_text(spec["instr"]))
        return n * per - _num(sticker_text(spec["sticker_max"])) > 0

    def solve_geometry(self, spec, geom, p):
        n, per = parse_instruction(_role(geom, "instruction"))
        return n * per > _num(_role(geom, "sticker"))

    def edits(self, spec, p, rng):
        daily = spec["instr"]["n"] * per_day_of(spec["instr"])
        out = []
        s2 = copy.deepcopy(spec)
        s2["sticker_max"] = daily + 1 if daily > spec["sticker_max"] else max(1, daily - 1)
        out.append(("sticker max flip", s2))
        return out

    def subquestions(self, spec, p):
        return [SubQ("What is the maximum number of tablets in 24 hours stated on the warning sticker? Give the number only.", "integer", spec["sticker_max"]),
                SubQ("How many tablets are taken per dose according to the directions? Give the number only.", "integer", spec["instr"]["n"]),
                SubQ("How many doses per day do the directions prescribe? Give the number only.", "integer", per_day_of(spec["instr"]))]


class LabelDaysSupply(MedTemplate):
    id = "label_days_supply"
    primary = "multistep"
    secondary = ("quantitative", "perception")
    answer_type = "integer"
    multistep = True
    abstain_hide = ("occlude",)
    int_range = (0, 60)

    def instantiate(self, spec, rng):
        return {"hide": rng.choice(["occlude:qty", "occlude:instruction"])}

    def question(self, spec, p):
        return "If the tablets are taken exactly as directed, how many full days does the dispensed quantity last? Give a whole number."

    def solve_primary(self, spec, p):
        return spec["qty"] // (spec["instr"]["n"] * per_day_of(spec["instr"]))

    def solve_secondary(self, spec, p):
        n, per = parse_instruction(instruction_text(spec["instr"]))
        return divmod(_num(f"Qty: {spec['qty']} tablets"), n * per)[0]

    def solve_geometry(self, spec, geom, p):
        n, per = parse_instruction(_role(geom, "instruction"))
        return divmod(_num(_role(geom, "qty")), n * per)[0]

    def edits(self, spec, p, rng):
        daily = spec["instr"]["n"] * per_day_of(spec["instr"])
        s2 = copy.deepcopy(spec)
        s2["qty"] = spec["qty"] + 2 * daily
        return [("qty + 2 days", s2)]

    def subquestions(self, spec, p):
        return [SubQ("How many tablets were dispensed (the quantity on the label)? Give the number only.", "integer", spec["qty"]),
                SubQ("How many tablets are taken per dose according to the directions? Give the number only.", "integer", spec["instr"]["n"]),
                SubQ("How many doses per day do the directions prescribe? Give the number only.", "integer", per_day_of(spec["instr"]))]


# =========================== blister ==================================================
def remaining(spec: dict) -> int:
    return sum(sum(r) for r in spec["cells"])


def _toggle(spec: dict, r: int, c: int) -> dict:
    s = copy.deepcopy(spec)
    s["cells"][r][c] = 0 if s["cells"][r][c] else 1
    return s


class BlisterRemaining(MedTemplate):
    id = "blister_remaining"
    kind = "blister"
    primary = "perception"
    answer_type = "integer"
    abstain_hide = ("occlude",)
    int_range = (0, 28)

    def instantiate(self, spec, rng):
        return {"hide": f"occlude:col:{rng.randrange(spec['cols'])}"}

    def question(self, spec, p):
        return "How many tablets remain in the blister pack (cells still containing a tablet)? Give the number only."

    def solve_primary(self, spec, p):
        return remaining(spec)

    def solve_secondary(self, spec, p):
        return int(sum(1 for row in spec["cells"] for v in row if v))

    def solve_geometry(self, spec, geom, p):
        if any(c["pill"] is None for c in geom["cells"]):
            raise ValueError("some cells are not visible")
        return sum(1 for c in geom["cells"] if c["pill"])

    def edits(self, spec, p, rng):
        cells = [(r, c) for r in range(spec["rows"]) for c in range(spec["cols"])]
        rng.shuffle(cells)
        return [(f"toggle cell {r},{c}", _toggle(spec, r, c)) for r, c in cells[:4]]


class BlisterDaysLeft(MedTemplate):
    id = "blister_days_left"
    kind = "blister"
    primary = "multistep"
    secondary = ("perception", "quantitative")
    answer_type = "integer"
    multistep = True
    abstain_hide = ("occlude",)
    int_range = (0, 28)

    def instantiate(self, spec, rng):
        return {"hide": f"occlude:col:{rng.randrange(spec['cols'])}"}

    def question(self, spec, p):
        return ("Using the daily dose printed on the pack, for how many full days can the remaining tablets be taken? "
                "Give a whole number.")

    def solve_primary(self, spec, p):
        return remaining(spec) // spec["per_day"]

    def solve_secondary(self, spec, p):
        return divmod(int(sum(map(sum, spec["cells"]))), spec["per_day"])[0]

    def solve_geometry(self, spec, geom, p):
        if any(c["pill"] is None for c in geom["cells"]):
            raise ValueError("some cells are not visible")
        per = _num(_role(geom, "directions"))
        return sum(1 for c in geom["cells"] if c["pill"]) // per

    def edits(self, spec, p, rng):
        cells = [(r, c) for r in range(spec["rows"]) for c in range(spec["cols"]) if not spec["cells"][r][c]]
        rng.shuffle(cells)
        out = [(f"fill cell {r},{c}", _toggle(spec, r, c)) for r, c in cells[:3]]
        full = [(r, c) for r in range(spec["rows"]) for c in range(spec["cols"]) if spec["cells"][r][c]]
        rng.shuffle(full)
        return out + [(f"empty cell {r},{c}", _toggle(spec, r, c)) for r, c in full[:3]]

    def subquestions(self, spec, p):
        return [SubQ("How many tablets remain in the blister pack? Give the number only.", "integer", remaining(spec)),
                SubQ("How many tablets per day does the pack say to take? Give the number only.", "integer", spec["per_day"])]


class BlisterRowCount(MedTemplate):
    id = "blister_row_count"
    kind = "blister"
    primary = "perception"
    secondary = ("structural",)
    answer_type = "integer"
    abstain_hide = ("occlude",)
    int_range = (0, 8)

    def instantiate(self, spec, rng):
        return {"row": rng.randrange(spec["rows"]) + 1, "hide": f"occlude:col:{rng.randrange(spec['cols'])}"}

    def question(self, spec, p):
        return f"How many tablets remain in row {p['row']} (counting rows from the top, starting at 1)? Give the number only."

    def solve_primary(self, spec, p):
        return sum(spec["cells"][p["row"] - 1])

    def solve_secondary(self, spec, p):
        return len([v for v in spec["cells"][p["row"] - 1] if v == 1])

    def solve_geometry(self, spec, geom, p):
        row = [c for c in geom["cells"] if c["r"] == p["row"] - 1]
        if any(c["pill"] is None for c in row):
            raise ValueError("some cells are not visible")
        return sum(1 for c in row if c["pill"])

    def edits(self, spec, p, rng):
        return [(f"toggle cell {p['row'] - 1},{c}", _toggle(spec, p["row"] - 1, c)) for c in range(spec["cols"])]


# =========================== weekly ===================================================
def _day_total(spec: dict, i: int) -> int:
    return sum(spec["grid"][i])


def next_dose(spec: dict) -> str:
    """Next scheduled dose strictly after the 'Now' time (wraps through the week)."""
    d0, t0 = spec["now"]["day"], spec["now"]["time"]
    for step in range(0, 8):
        d = (d0 + step) % 7
        for j, (_, t) in enumerate(SLOTS):
            if spec["grid"][d][j] and (step > 0 or t > t0):
                return f"{DAYS[d]} {t}"
    return "none"


def next_dose_from_cells(cells: list[dict], now_text: str) -> str:
    """Independent implementation over (day, slot) cell tuples, used by solver 2 and by V2."""
    m = re.match(r"Now: (\w{3}) (\d\d:\d\d)", now_text)
    day, t0 = DAYS.index(m.group(1)), m.group(2)
    nz = sorted(((c["row"], SLOTS[c["col"]][1]) for c in cells if c["text"] not in (None, "-", "0")))
    after = [x for x in nz if (x[0], x[1]) > (day, t0)] or nz
    r, t = after[0]
    return f"{DAYS[r]} {t}"


class WeekTotalDay(MedTemplate):
    id = "week_total_day"
    kind = "weekly"
    primary = "quantitative"
    secondary = ("perception",)
    answer_type = "integer"
    abstain_hide = ("occlude",)
    int_range = (0, 8)

    def instantiate(self, spec, rng):
        day = rng.choice(DAYS)
        return {"day": day, "hide": f"occlude:row:{day}"}

    def question(self, spec, p):
        return f"How many tablets in total are scheduled on {p['day']}? Give the number only."

    def solve_primary(self, spec, p):
        return _day_total(spec, DAYS.index(p["day"]))

    def solve_secondary(self, spec, p):
        i = DAYS.index(p["day"])
        return sum(int(str(v)) for v in spec["grid"][i])

    def solve_geometry(self, spec, geom, p):
        i = DAYS.index(p["day"])
        cells = [c for c in geom["cells"] if c["row"] == i]
        if any(c["text"] is None for c in cells):
            raise ValueError("cell not visible")
        return sum(0 if c["text"] == "-" else int(c["text"]) for c in cells)

    def edits(self, spec, p, rng):
        i = DAYS.index(p["day"])
        out = []
        for j in range(4):
            s2 = copy.deepcopy(spec)
            s2["grid"][i][j] = 0 if spec["grid"][i][j] else 1
            out.append((f"{p['day']} slot {j} toggled", s2))
        return out


class WeekNextDose(MedTemplate):
    id = "week_next_dose"
    kind = "weekly"
    primary = "multistep"
    secondary = ("perception", "structural")
    answer_type = "categorical"
    multistep = True
    abstain_hide = ("occlude",)

    def instantiate(self, spec, rng):
        if sum(1 for r in spec["grid"] for v in r if v) < 3:
            return None
        return {"hide": "occlude:now"}

    def question(self, spec, p):
        return ("Using the 'Now' time shown at the top, when is the next scheduled dose? "
                "Answer with the day and time, for example 'Wed 18:00'.")

    def solve_primary(self, spec, p):
        return next_dose(spec)

    def solve_secondary(self, spec, p):
        cells = [{"row": i, "col": j, "text": str(v) if v else "-"} for i, r in enumerate(spec["grid"]) for j, v in enumerate(r)]
        return next_dose_from_cells(cells, f"Now: {DAYS[spec['now']['day']]} {spec['now']['time']}")

    def solve_geometry(self, spec, geom, p):
        return next_dose_from_cells(geom["cells"], _role(geom, "now"))

    def edits(self, spec, p, rng):
        out = []
        for t in ("05:30", "09:30", "13:30", "19:30", "23:15"):
            s2 = copy.deepcopy(spec)
            s2["now"]["time"] = t
            out.append((f"now time -> {t}", s2))
        rng.shuffle(out)
        return out

    def subquestions(self, spec, p):
        return [SubQ("What day and time does the 'Now' box show? Answer like 'Tue 10:30'.", "categorical",
                     f"{DAYS[spec['now']['day']]} {spec['now']['time']}")]

    def margin_ok(self, spec, p):
        # the 'Now' time must be at least 30 min away from any slot time to avoid boundary ambiguity
        h, m = map(int, spec["now"]["time"].split(":"))
        now = h * 60 + m
        for _, t in SLOTS:
            th, tm = map(int, t.split(":"))
            if abs(now - (th * 60 + tm)) < 30:
                return False, "now within 30 min of a slot"
        return True, ""


class WeekMaxDay(MedTemplate):
    id = "week_max_day"
    kind = "weekly"
    primary = "quantitative"
    secondary = ("perception",)
    answer_type = "categorical"
    abstain_hide = ("occlude",)

    def instantiate(self, spec, rng):
        totals = [_day_total(spec, i) for i in range(7)]
        # abstention evidence: hide one cell of a row such that, for plausible hidden values 0..3,
        # the identity of the unique maximum day genuinely varies (otherwise the question stays answerable)
        rows = list(range(7))
        rng.shuffle(rows)
        hide = None
        for r in rows:
            vis = totals[r] - spec["grid"][r][1]
            outcomes = set()
            for h in range(0, 4):
                tt = list(totals)
                tt[r] = vis + h
                top = max(tt)
                outcomes.add(tuple(i for i, v in enumerate(tt) if v == top))
            if len(outcomes) > 1:
                hide = f"occlude:row:{DAYS[r]}"
                break
        return {"hide": hide}

    def question(self, spec, p):
        return "Which day has the most tablets scheduled in total? Answer with the three-letter day name."

    def choices(self, spec, p):
        return list(DAYS)

    def margin_ok(self, spec, p):
        t = sorted((_day_total(spec, i) for i in range(7)), reverse=True)
        return t[0] > t[1], "tie for most tablets"

    def solve_primary(self, spec, p):
        return DAYS[max(range(7), key=lambda i: (_day_total(spec, i), -i))]

    def solve_secondary(self, spec, p):
        totals = {d: sum(spec["grid"][i]) for i, d in enumerate(DAYS)}
        return sorted(totals, key=lambda d: -totals[d])[0]

    def solve_geometry(self, spec, geom, p):
        totals = {}
        for c in geom["cells"]:
            if c["text"] is None:
                raise ValueError("cell not visible")
            totals[c["row"]] = totals.get(c["row"], 0) + (0 if c["text"] == "-" else int(c["text"]))
        return DAYS[max(totals, key=lambda r: (totals[r], -r))]

    def edits(self, spec, p, rng):
        winner = DAYS.index(self.solve_primary(spec, p))
        totals = [_day_total(spec, i) for i in range(7)]
        out = []
        for i in range(7):
            if i == winner:
                continue
            for j in range(4):
                s2 = copy.deepcopy(spec)
                s2["grid"][i][j] = 2
                out.append((f"{DAYS[i]} slot {j} -> 2", s2))
        rng.shuffle(out)
        del totals
        return out[:12]


ALL_TEMPLATES = [LabelStrength, LabelQty, LabelDailyDose, LabelConflict, LabelDaysSupply, BlisterRemaining,
                 BlisterDaysLeft, BlisterRowCount, WeekTotalDay, WeekNextDose, WeekMaxDay]
