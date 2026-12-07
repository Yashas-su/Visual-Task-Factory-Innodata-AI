"""Independent re-verification of a generated dataset on disk (re-render, re-solve, compare with stored answers)."""
from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from ..core.answers import answers_equal
from ..core.io import read_json
from ..core.registry import get_pack, load_builtin_packs
from ..core.schema import Task


def reverify_task(root: Path, task: Task) -> dict:
    """Return per-check booleans for one stored task (base / twin / abstain / honest)."""
    pack = get_pack(task.pack)
    tpl = pack.template_by_id(task.template)
    spec = read_json(root / task.spec)
    params = task.meta["params"]
    out = {"id": task.id, "variant": task.variant, "pack": task.pack}
    rendered = pack.render(spec, task.seed)
    stored = np.asarray(Image.open(root / task.image).convert("RGB"))
    out["image_reproduces"] = bool(np.array_equal(np.asarray(rendered.image.convert("RGB")), stored))
    if task.variant == "abstain":
        hk = task.meta["hide"]
        out["evidence_absent"] = bool(pack.evidence_absent(spec, rendered.geom, hk))
        truth = task.meta["true_answer"]
        try:
            g = tpl.solve_geometry(spec, rendered.geom, params)
            out["answer_underivable"] = not answers_equal(tpl.answer_type, g, truth, tpl.tolerance(spec, params))
        except Exception:  # noqa: BLE001
            out["answer_underivable"] = True
        return out
    tol = tpl.tolerance(spec, params)
    a1, a2 = tpl.solve_primary(spec, params), tpl.solve_secondary(spec, params)
    out["primary_matches_stored"] = answers_equal(tpl.answer_type, a1, task.answer, tol)
    out["second_solver_agrees"] = answers_equal(tpl.answer_type, a1, a2, tol)
    try:
        a3 = tpl.solve_geometry(spec, rendered.geom, params)
        out["geometry_agrees"] = answers_equal(tpl.answer_type, a1, a3, tol)
    except Exception:  # noqa: BLE001
        out["geometry_agrees"] = False
    c = pack.cv_check(rendered.image, spec, tpl, params)
    out["cv"] = "n/a" if c is None else ("agree" if c else "disagree")
    return out


def reverify_dataset(root: str | Path, tasks: list[Task], limit: int | None = None) -> dict:
    load_builtin_packs()
    root = Path(root)
    rows, bad = [], []
    for t in tasks:
        if t.variant in ("perturbed", "subq"):
            continue
        if limit is not None and len(rows) >= limit:
            break
        r = reverify_task(root, t)
        rows.append(r)
        if any(v is False or v == "disagree" for k, v in r.items() if k not in ("id", "variant", "pack")):
            bad.append(r)
    keys = ["image_reproduces", "primary_matches_stored", "second_solver_agrees", "geometry_agrees", "evidence_absent", "answer_underivable"]
    agree = {k: [sum(1 for r in rows if r.get(k) is True), sum(1 for r in rows if k in r)] for k in keys}
    cv = Counter(r["cv"] for r in rows if "cv" in r)
    return {"n_checked": len(rows), "agreement": agree, "cv": dict(cv), "failures": bad[:50], "n_failures": len(bad)}
