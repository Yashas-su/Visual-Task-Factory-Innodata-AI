"""V9: grader mutation tests.

Right answers rendered in many surface forms must be accepted; semantically wrong mutants must be rejected;
abstention phrasings must be accepted exactly when the item is unanswerable.
"""
from __future__ import annotations

import random

from ..core.rng import make_rng
from ..core.schema import UNANSWERABLE, Task
from ..eval.grading import grade

ABSTAIN_FORMS = ["ANSWER: cannot be determined", "ANSWER: Cannot be determined.", "answer: the answer cannot be determined from the image",
                 "**ANSWER:** not enough information", "ANSWER: insufficient information", "ANSWER: unanswerable",
                 "Some reasoning.\nANSWER: cannot be determined"]


def _num_forms(v: float, unit: str | None) -> list[str]:
    s = f"{v:.8g}" if v != int(v) else str(int(v))
    forms = [f"ANSWER: {s}", f"answer: {s}", f"**ANSWER: {s}**", f"Reasoning here.\nANSWER: {s}",
             f"ANSWER: approximately {s}", f"ANSWER: {s} units"]
    if v == int(v):
        forms += [f"ANSWER: {v:.2f}", f"ANSWER: ${v:,.2f}"]
        if abs(v) >= 1000:
            forms.append(f"ANSWER: {int(v):,}")
    return forms


def right_forms(t: Task) -> list[str]:
    a = t.answer
    ft = t.meta.get("format_type") or t.answer_type
    if t.answer_type == "unanswerable":
        return ABSTAIN_FORMS
    if ft == "boolean":
        w = "yes" if a else "no"
        return [f"ANSWER: {w}", f"ANSWER: {w.capitalize()}", f"ANSWER: {w.upper()}.", f"Thinking.\nANSWER: {w}", f"**ANSWER: {w}**"]
    if ft == "integer":
        return [f for f in _num_forms(float(a), t.unit)] + [f"ANSWER: {int(a)}."]
    if ft == "numeric":
        return _num_forms(float(a), t.unit)
    return [f"ANSWER: {a}", f"answer: {a}", f"Reasoning.\nANSWER: {a}", f"ANSWER: {str(a).lower()}", f"**ANSWER:** {a}"]


def wrong_forms(t: Task, rng: random.Random) -> list[str]:
    a = t.answer
    ft = t.meta.get("format_type") or t.answer_type
    if t.answer_type == "unanswerable":
        guess = {"boolean": "yes", "integer": "3", "numeric": "42.5"}.get(ft, "something")
        if t.choices:
            guess = t.choices[0]
        return [f"ANSWER: {guess}", f"ANSWER: {guess}\nI am confident.", "ANSWER: 0"]
    if ft == "boolean":
        w = "no" if a else "yes"
        return [f"ANSWER: {w}", f"ANSWER: {w.capitalize()}", f"Thinking.\nANSWER: {w}"]
    if ft in ("integer", "numeric"):
        v = float(a)
        tol = t.tol or {}
        allowed = max(float(tol.get("abs", 0.0)), abs(v) * float(tol.get("rel", 0.0)))
        step = max(1.0, allowed * 3 + 1.0) if ft == "integer" else max(0.5, allowed * 3 + 0.5, abs(v) * 0.05)
        outs = [v + step, v - step, v * 10 + 1, v + 1 if ft == "integer" else v + step * 2]
        outs = [o for o in outs if abs(o - v) > allowed + 1e-9]
        forms = [f"ANSWER: {o:g}" for o in outs]
        forms.append(UNANSWERABLE.join(["ANSWER: ", ""]))  # abstaining on an answerable item is wrong
        forms.append("ANSWER: I don't know")
        return forms
    wrongs = [c for c in (t.choices or []) if str(c).lower() != str(a).lower()]
    forms = [f"ANSWER: {w}" for w in wrongs[:3]] or ["ANSWER: zzz-not-an-option"]
    forms.append("ANSWER: cannot be determined")
    return forms


def run_mutation_tests(tasks: list[Task], trials: int = 30, seed: int = 0) -> dict:
    """Return acceptance/rejection rates; any miss is listed in ``failures``."""
    rng = make_rng("mutation", seed)
    pool = [t for t in tasks if t.variant in ("base", "abstain", "twin", "honest")]
    rng.shuffle(pool)
    pool = pool[:trials * 3]
    right_ok = right_n = wrong_ok = wrong_n = 0
    failures: list[dict] = []
    for t in pool:
        for txt in right_forms(t):
            right_n += 1
            g = grade(t, txt)
            if g.lenient_correct:
                right_ok += 1
            else:
                failures.append({"task": t.id, "kind": "right_rejected", "text": txt, "outcome": g.outcome})
        for txt in wrong_forms(t, rng):
            wrong_n += 1
            g = grade(t, txt)
            if not g.lenient_correct:
                wrong_ok += 1
            else:
                failures.append({"task": t.id, "kind": "wrong_accepted", "text": txt, "outcome": g.outcome})
    return {"n_tasks": len(pool), "right_forms": [right_ok, right_n], "wrong_forms_rejected": [wrong_ok, wrong_n],
            "n_failures": len(failures), "failures": failures[:30]}
