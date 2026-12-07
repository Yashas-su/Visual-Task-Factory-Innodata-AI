"""Typed answer comparison shared by solver cross-checks (V3) and grading.

``answers_equal`` is deliberately strict; tolerance only applies to ``numeric`` answers.
"""
from __future__ import annotations

import math
import re
from typing import Any

from .schema import UNANSWERABLE

_PUNCT = re.compile(r"[^\w\s\.\-:/%]")


def norm_text(s: Any) -> str:
    """Lower-case, strip punctuation/extra whitespace (used for categorical comparison)."""
    s = str(s).strip().lower()
    s = _PUNCT.sub("", s)
    return re.sub(r"\s+", " ", s).strip().rstrip(".").strip()


def numeric_within(pred: float, ref: float, tol: dict | None) -> bool:
    """True if ``pred`` is within the abs/rel tolerance of ``ref`` (largest of the two applies)."""
    tol = tol or {}
    allowed = max(float(tol.get("abs", 0.0)), abs(ref) * float(tol.get("rel", 0.0)))
    return abs(pred - ref) <= allowed + 1e-9


def answers_equal(answer_type: str, a: Any, b: Any, tol: dict | None = None) -> bool:
    """Compare two answers of the same declared type."""
    if answer_type == "unanswerable":
        return norm_text(a) == norm_text(UNANSWERABLE) and norm_text(b) == norm_text(UNANSWERABLE)
    if answer_type == "numeric":
        try:
            fa, fb = float(a), float(b)
        except (TypeError, ValueError):
            return False
        if math.isnan(fa) or math.isnan(fb):
            return False
        return abs(fa - fb) <= 1e-6 + (float((tol or {}).get("solver_eps", 0.0)))
    if answer_type == "integer":
        try:
            return int(a) == int(b)
        except (TypeError, ValueError):
            return False
    if answer_type == "boolean":
        return bool(a) == bool(b)
    if answer_type == "set":
        return {norm_text(x) for x in a} == {norm_text(x) for x in b}
    if answer_type == "ordered_list":
        return [norm_text(x) for x in a] == [norm_text(x) for x in b]
    return norm_text(a) == norm_text(b)  # categorical, multiple_choice


def kendall_tau(pred: list[str], ref: list[str]) -> float:
    """Normalized Kendall tau agreement in [0, 1] over items present in both lists."""
    common = [x for x in ref if x in pred]
    n = len(common)
    if n < 2:
        return 1.0 if pred == ref else 0.0
    pos = {x: i for i, x in enumerate(pred)}
    conc = disc = 0
    for i in range(n):
        for j in range(i + 1, n):
            if pos[common[i]] < pos[common[j]]:
                conc += 1
            else:
                disc += 1
    tau = (conc - disc) / (conc + disc)
    coverage = n / max(len(ref), len(pred))
    return max(0.0, (tau + 1) / 2) * coverage


def set_f1(pred: set[str], ref: set[str]) -> float:
    """F1 between two sets (1.0 if both empty)."""
    if not pred and not ref:
        return 1.0
    tp = len(pred & ref)
    if tp == 0:
        return 0.0
    p, r = tp / len(pred), tp / len(ref)
    return 2 * p * r / (p + r)
