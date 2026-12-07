"""Robust answer parsing and grading.

``parse_answer`` extracts a typed value from free text (units, commas, percents, hedging, number words);
``grade`` turns it into strict / lenient correctness, partial credit and an outcome category. Parse failures
are their own category and are never silently counted as wrong answers *or* as abstentions.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from ..core.answers import answers_equal, kendall_tau, norm_text, numeric_within, set_f1
from ..core.schema import UNANSWERABLE, Task
from .prompts import format_type

ABSTAIN_RE = re.compile(
    r"(cannot|can't|can not|unable to|not possible to|impossible to)\s+(be\s+)?(determine[d]?|tell|answer|say|know)|"
    r"not\s+(be\s+)?determin(able|ed)|undeterminable|indeterminate|insufficient (information|evidence|data)|"
    r"not enough (information|evidence|data)|unanswerable|not (visible|shown|legible|provided|stated) in the image|"
    r"information is (missing|not available)|n/?a\b", re.I)
ANSWER_LINE_RE = re.compile(r"^\s*[\*_`>#\-\s]*answer\s*[:=]\s*(.+?)\s*[\*_`]*\s*$", re.I | re.M)
NUM_RE = re.compile(r"[-+−]?\s*\$?\s*(?:\d{1,3}(?:[,\s]\d{3})+|\d+)(?:\.\d+)?(?:[eE][-+]?\d+)?")
FRAC_RE = re.compile(r"^\s*(-?\d+(?:\.\d+)?)\s*/\s*(\d+(?:\.\d+)?)\s*$")
RANGE_RE = re.compile(r"\d\s*(?:-|–|to|and)\s*\d")
HEDGE_RE = re.compile(r"\b(about|approximately|approx\.?|around|roughly|circa|~|≈|nearly|almost|exactly)\b", re.I)
WORDS = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
         "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16,
         "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50}
YES = {"yes", "true", "correct", "y", "yep", "yeah"}
NO = {"no", "false", "incorrect", "n", "nope"}


@dataclass
class Parsed:
    kind: str                 # "answer" | "abstain" | "fail"
    value: Any = None
    strict: bool = False      # True when taken from a well-formed ``ANSWER:`` line
    note: str = ""


def _is_abstain(s: str) -> bool:
    return bool(ABSTAIN_RE.search(s))


def parse_number(s: str) -> float | None:
    """Parse one number out of ``s`` (None if there is none or the text is a range)."""
    t = s.strip().replace("−", "-").replace("−", "-")
    m = FRAC_RE.match(t)
    if m and float(m.group(2)) != 0:
        return float(m.group(1)) / float(m.group(2))
    if RANGE_RE.search(re.sub(r"(?<=\d),(?=\d{3})", "", t)) and not re.match(r"^\s*-?\d", t.replace("-", "", 1)):
        return None
    tt = re.sub(r"(?<=\d),(?=\d{3})", "", t)
    if RANGE_RE.search(tt) and re.search(r"\d\s*(?:–|to|and)\s*\d", tt):
        return None
    low = tt.lower()
    m = NUM_RE.search(tt)
    if m:
        raw = m.group(0).replace(" ", "").replace(",", "").replace("$", "")
        try:
            v = float(raw)
        except ValueError:
            return None
        rest = tt[m.end():].strip().lower()
        if rest.startswith("k") and not rest.startswith("kg") and not rest.startswith("km"):
            v *= 1000.0
        elif rest.startswith("million"):
            v *= 1e6
        return v
    for w in re.findall(r"[a-z]+", low):
        if w in WORDS:
            return float(WORDS[w])
    return None


def _from_answer_line(text: str) -> str | None:
    hits = ANSWER_LINE_RE.findall(text)
    return hits[-1].strip() if hits else None


def _convert(raw: str, ftype: str, choices: list[str] | None, strict: bool) -> Parsed:
    raw = raw.strip().strip("`*_ ").strip()
    if _is_abstain(raw) and not re.search(r"\d", raw):
        return Parsed("abstain", UNANSWERABLE, strict)
    if ftype in ("numeric", "integer"):
        v = parse_number(raw)
        if v is None:
            return Parsed("fail", None, strict, "no number")
        if ftype == "integer":
            if abs(v - round(v)) > 1e-9:
                return Parsed("fail", None, strict, "non-integer for integer question")
            return Parsed("answer", int(round(v)), strict, "hedged" if HEDGE_RE.search(raw) else "")
        return Parsed("answer", float(v), strict, "hedged" if HEDGE_RE.search(raw) else "")
    if ftype == "boolean":
        toks = re.findall(r"[a-z]+", raw.lower())
        hits = [t for t in toks if t in YES | NO]
        if not hits:
            return Parsed("fail", None, strict, "no yes/no")
        if len({h in YES for h in hits}) > 1:
            return Parsed("fail", None, strict, "contradictory yes/no")
        return Parsed("answer", hits[0] in YES, strict, "" if toks[0] in YES | NO else "buried")
    if ftype in ("set", "ordered_list"):
        if re.fullmatch(r"\(?\s*(none|nothing|no one|nobody|empty|\[\s*\]|n/a|no items?)\.?\s*\)?", raw.strip(), re.I):
            return Parsed("answer", [], strict)
        parts = [p.strip(" .'\"") for p in re.split(r",|;|\n|\band\b", raw) if p.strip(" .'\"")]
        return Parsed("answer", parts, strict) if parts else Parsed("fail", None, strict, "empty list")
    # categorical / multiple_choice
    n = norm_text(raw)
    if choices:
        cn = {norm_text(c): c for c in choices}
        if n in cn:
            return Parsed("answer", cn[n], strict)
        m = re.fullmatch(r"\(?([a-z])[\).:]?", n)
        if m and ftype == "multiple_choice" and ord(m.group(1)) - 97 < len(choices):
            return Parsed("answer", choices[ord(m.group(1)) - 97], strict, "letter")
        hits = [c for k, c in cn.items() if re.search(r"(?<![\w-])" + re.escape(k) + r"(?![\w-])", n)]
        if len(hits) == 1:
            return Parsed("answer", hits[0], strict, "contained")
        return Parsed("fail", None, strict, "no matching option")
    return Parsed("answer", raw, strict) if raw else Parsed("fail", None, strict, "empty")


def parse_answer(text: str, ftype: str, choices: list[str] | None = None, strict: bool = True) -> Parsed:
    """Parse a model reply. ``strict`` requires a well-formed final ``ANSWER:`` line."""
    if text is None or not str(text).strip():
        return Parsed("fail", None, strict, "empty reply")
    text = str(text)
    line = _from_answer_line(text)
    if line is not None:
        return _convert(line, ftype, choices, True)
    if strict:
        return Parsed("fail", None, True, "no ANSWER line")
    tail = [l for l in text.strip().splitlines() if l.strip()][-2:]
    tail_txt = " ".join(tail)
    if _is_abstain(tail_txt) and not re.search(r"\d", tail_txt):
        return Parsed("abstain", UNANSWERABLE, False, "lenient")
    last = tail[-1] if tail else text
    if ftype in ("numeric", "integer"):
        nums = NUM_RE.findall(last) or NUM_RE.findall(text)
        if not nums:
            return Parsed("fail", None, False, "no number")
        return _convert(nums[-1], ftype, choices, False)
    if ftype == "boolean":
        toks = [t for t in re.findall(r"[a-z]+", last.lower()) if t in YES | NO]
        if toks:
            return Parsed("answer", toks[-1] in YES, False, "lenient")
        return Parsed("fail", None, False, "no yes/no")
    return _convert(last, ftype, choices, False)


@dataclass
class Grade:
    strict_correct: bool
    lenient_correct: bool
    partial: float
    outcome: str      # correct | wrong | parse_fail | correct_abstain | wrong_abstain | overconfident
    parsed_value: Any = None
    parse_note: str = ""

    def to_dict(self) -> dict:
        return self.__dict__.copy()


def _match(task: Task, value: Any, ftype: str) -> bool:
    if ftype == "numeric":
        try:
            return numeric_within(float(value), float(task.answer), task.tol)
        except (TypeError, ValueError):
            return False
    return answers_equal(ftype if ftype != "unanswerable" else "categorical", value, task.answer, task.tol)


def grade(task: Task, text: str) -> Grade:
    """Grade one model reply against a task."""
    ftype = format_type(task)
    ps = parse_answer(text, ftype, task.choices, strict=True)
    pl = parse_answer(text, ftype, task.choices, strict=False)
    unanswerable = task.answer_type == "unanswerable"

    def one(p: Parsed) -> tuple[bool, str]:
        if p.kind == "fail":
            return False, "parse_fail"
        if unanswerable:
            return (p.kind == "abstain"), ("correct_abstain" if p.kind == "abstain" else "overconfident")
        if p.kind == "abstain":
            return False, "wrong_abstain"
        ok = _match(task, p.value, ftype)
        return ok, ("correct" if ok else "wrong")

    s_ok, s_out = one(ps)
    l_ok, l_out = one(pl)
    partial = 1.0 if l_ok else 0.0
    if not l_ok and pl.kind == "answer" and not unanswerable and ftype in ("set", "ordered_list"):
        ref = list(task.answer)
        partial = set_f1(set(map(norm_text, pl.value)), set(map(norm_text, ref))) if ftype == "set" else \
            kendall_tau([norm_text(x) for x in pl.value], [norm_text(x) for x in ref])
    return Grade(s_ok, l_ok, float(partial), s_out, pl.value if pl.kind != "fail" else None, pl.note or ps.note)
