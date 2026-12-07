"""Per-candidate verification gate: V1 (construction), V2 (geometry), V3 (second solver), V5 (CV), V6 (ambiguity)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ..core.answers import answers_equal
from ..core.pack import DomainPack, Rendered, TemplateDef


@dataclass
class Verdict:
    ok: bool
    answer: Any = None
    stage: str = ""
    reason: str = ""
    detail: dict = field(default_factory=dict)
    v2: str = "n/a"   # agree | disagree | error
    v3: str = "n/a"
    v5: str = "n/a"   # agree | disagree | inconclusive


def _degenerate(answer: Any, t: TemplateDef) -> bool:
    return answer is None or (isinstance(answer, float) and answer != answer)


def verify_candidate(pack: DomainPack, t: TemplateDef, spec: dict, params: dict, rendered: Rendered,
                     run_cv: bool = True) -> Verdict:
    """Run the full gate. First failing stage wins; ``v2/v3/v5`` record agreement statistics."""
    ok, why = t.margin_ok(spec, params)
    if not ok:
        return Verdict(False, stage="V6:margin", reason=why or "margin")
    issues = pack.geometry_issues(spec, rendered.geom)
    if issues:
        return Verdict(False, stage="V6:geometry", reason=issues[0], detail={"issues": issues[:5]})
    try:
        a1 = t.solve_primary(spec, params)
    except Exception as e:  # noqa: BLE001
        return Verdict(False, stage="V1:primary", reason=repr(e)[:200])
    if _degenerate(a1, t):
        return Verdict(False, stage="V1:primary", reason="degenerate answer")
    tol = t.tolerance(spec, params)
    v = Verdict(True, answer=a1)
    try:
        a2 = t.solve_secondary(spec, params)
        v.v3 = "agree" if answers_equal(t.answer_type, a1, a2, tol) else "disagree"
    except Exception as e:  # noqa: BLE001
        v.v3, a2 = "error", repr(e)[:120]
    if v.v3 != "agree":
        return Verdict(False, a1, "V3:second_solver", f"primary={a1!r} secondary={a2!r}", v3=v.v3)
    try:
        a3 = t.solve_geometry(spec, rendered.geom, params)
        v.v2 = "agree" if answers_equal(t.answer_type, a1, a3, tol) else "disagree"
    except Exception as e:  # noqa: BLE001
        v.v2, a3 = "error", repr(e)[:120]
    if v.v2 != "agree":
        return Verdict(False, a1, "V2:geometry", f"primary={a1!r} geometry={a3!r}", v2=v.v2, v3=v.v3)
    if run_cv:
        c = pack.cv_check(rendered.image, spec, t, params)
        if c is None:
            v.v5 = "inconclusive"
        elif c:
            v.v5 = "agree"
        else:
            return Verdict(False, a1, "V5:cv", "classical CV disagrees", v2=v.v2, v3=v.v3, v5="disagree")
    return v


def abstention_valid(pack: DomainPack, t: TemplateDef, spec_hidden: dict, rendered: Rendered, hide_key: str,
                     true_answer: Any, params: dict) -> tuple[bool, str]:
    """The evidence must be verifiably absent AND necessary (the geometry solver must fail or change its answer)."""
    if not pack.evidence_absent(spec_hidden, rendered.geom, hide_key):
        return False, "evidence_still_visible"
    issues = pack.geometry_issues(spec_hidden, rendered.geom)
    if issues:
        return False, f"geometry:{issues[0]}"
    try:
        a = t.solve_geometry(spec_hidden, rendered.geom, params)
    except Exception:  # noqa: BLE001
        return True, ""
    if answers_equal(t.answer_type, a, true_answer, t.tolerance(spec_hidden, params)):
        return False, "answer_still_derivable"
    return True, ""
