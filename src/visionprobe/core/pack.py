"""The ``DomainPack`` plugin interface.

A *pack* owns one domain: it generates ground-truth **specs** (JSON), renders them to images as a
pure function of ``(spec, seed)``, and defines question **templates**. Every template provides:

* a primary solver and an independently written second solver (V3),
* a geometry solver that recomputes the answer from what was actually drawn (V2),
* ambiguity/margin checks (V6), single-edit counterfactual edits, abstention evidence keys,
  optional atomic sub-questions (perception vs reasoning decomposition).

New domains drop in by subclassing :class:`DomainPack` and calling :func:`register_pack`; no core
code changes are needed (see ``docs/METHODOLOGY.md`` and ``tests/test_plugin.py``).
"""
from __future__ import annotations

import copy
import random
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from PIL import Image


@dataclass
class Rendered:
    """A rendered image plus a JSON-able record of what was drawn (``geom``)."""

    image: Image.Image
    geom: dict


@dataclass
class SubQ:
    """An atomic perception sub-question used for error decomposition."""

    question: str
    answer_type: str
    answer: Any
    tol: dict | None = None
    choices: list[str] | None = None
    unit: str | None = None

    def to_dict(self) -> dict:
        return {"question": self.question, "answer_type": self.answer_type, "answer": self.answer,
                "tol": self.tol, "choices": self.choices, "unit": self.unit}


def text_record(text: str, bbox: tuple[float, float, float, float], size: float, role: str = "text", **meta: Any) -> dict:
    """Uniform record of a drawn text item (pixel bbox = x0, y0, x1, y1)."""
    return {"text": text, "bbox": [round(float(v), 2) for v in bbox], "size": round(float(size), 2), "role": role, "meta": meta}


class TemplateDef(ABC):
    """One question template within a pack."""

    id: str = ""
    primary: str = "perception"
    secondary: tuple[str, ...] = ()
    answer_type: str = "categorical"
    multistep: bool = False
    abstain_hide: tuple[str, ...] = ()
    unit: str | None = None
    #: answer-space bounds used by mock models and chance baselines (never the answer itself)
    int_range: tuple[int, int] = (0, 12)
    numeric_range: tuple[float, float] = (0.0, 100.0)

    # ---- required -------------------------------------------------------------------------
    @abstractmethod
    def applicable(self, spec: dict) -> bool: ...

    @abstractmethod
    def instantiate(self, spec: dict, rng: random.Random) -> dict | None:
        """Pick question parameters from ``spec`` (return None if impossible)."""

    @abstractmethod
    def question(self, spec: dict, params: dict) -> str: ...

    @abstractmethod
    def solve_primary(self, spec: dict, params: dict) -> Any:
        """Reference answer computed from the spec only (V1)."""

    @abstractmethod
    def solve_secondary(self, spec: dict, params: dict) -> Any:
        """Independently implemented answer (V3); must equal :meth:`solve_primary`."""

    @abstractmethod
    def solve_geometry(self, spec: dict, geom: dict, params: dict) -> Any:
        """Recompute the answer from drawn geometry only (V2)."""

    # ---- optional -------------------------------------------------------------------------
    def choices(self, spec: dict, params: dict) -> list[str] | None:
        return None

    def tolerance(self, spec: dict, params: dict) -> dict | None:
        return None

    def margin_ok(self, spec: dict, params: dict) -> tuple[bool, str]:
        """V6 ambiguity filter on the *question parameters* (spec-level margins)."""
        return True, ""

    def edits(self, spec: dict, params: dict, rng: random.Random) -> list[tuple[str, dict]]:
        """Candidate single-field edits ``(description, new_spec)``; the factory keeps the first
        one that flips the verified answer."""
        return []

    def hide_key(self, spec: dict, params: dict) -> str | None:
        """Evidence key whose removal makes this question unanswerable (None = unsupported)."""
        return self.abstain_hide[0] if self.abstain_hide else None

    def subquestions(self, spec: dict, params: dict) -> list[SubQ]:
        return []

    def features(self, spec: dict, params: dict) -> dict:
        return {}

    def difficulty_hint(self, spec: dict, params: dict) -> int:
        return int(spec.get("difficulty", 1))

    def universe(self, spec: dict, params: dict) -> list[str]:
        """Item universe for ``set``/``ordered_list`` answers."""
        return []

    def answer_space(self, spec: dict, params: dict) -> dict:
        t = self.answer_type
        if t == "boolean":
            return {"kind": "bool"}
        if t in ("categorical", "multiple_choice"):
            return {"kind": "choices", "choices": self.choices(spec, params) or []}
        if t == "integer":
            return {"kind": "int", "lo": self.int_range[0], "hi": self.int_range[1]}
        if t == "numeric":
            return {"kind": "float", "lo": self.numeric_range[0], "hi": self.numeric_range[1]}
        if t in ("set", "ordered_list"):
            return {"kind": t, "universe": self.universe(spec, params)}
        return {"kind": "none"}


class DomainPack(ABC):
    """A domain plugin (spec generator + renderer + templates + verifier hooks + risk weight)."""

    name: str = ""
    title: str = ""
    domains: tuple[str, ...] = ()
    risk_weight: float = 1.0
    risk_rationale: str = ""
    #: minimum legible text height in pixels (V6)
    min_font_px: float = 9.0
    #: when True, text boxes of different items may not overlap (V6)
    check_text_collisions: bool = True

    @abstractmethod
    def templates(self) -> list[TemplateDef]: ...

    @abstractmethod
    def generate_spec(self, rng: random.Random, difficulty: int) -> dict:
        """Return a fresh ground-truth spec (JSON-able dict)."""

    @abstractmethod
    def render(self, spec: dict, seed: int) -> Rendered:
        """Pure function of ``(spec, seed)``: no global state, no clock, no unseeded randomness."""

    # ---- verifier hooks ------------------------------------------------------------------
    def evidence_absent(self, spec: dict, geom: dict, hide_key: str) -> bool:
        """Verify from drawn geometry that the hidden evidence really is not visible."""
        return False

    def cv_check(self, image: Image.Image, spec: dict, template: TemplateDef, params: dict) -> bool | None:
        """Classical-CV cross-check (V5). Return None when not applicable to this template."""
        return None

    def geometry_issues(self, spec: dict, geom: dict) -> list[str]:
        """Generic V6 checks over recorded text boxes: off-canvas, illegible, colliding."""
        issues: list[str] = []
        w, h = geom.get("canvas", [0, 0])
        texts = geom.get("texts", [])
        for i, t in enumerate(texts):
            x0, y0, x1, y1 = t["bbox"]
            if x0 < -1 or y0 < -1 or x1 > w + 1 or y1 > h + 1:
                issues.append(f"text_off_canvas:{t['text'][:20]}")
            if t["size"] < self.min_font_px and not t.get("meta", {}).get("decorative"):
                issues.append(f"font_too_small:{t['text'][:20]}:{t['size']}")
        if self.check_text_collisions:
            for i in range(len(texts)):
                a = texts[i]
                if a.get("meta", {}).get("overlay_ok"):
                    continue
                for j in range(i + 1, len(texts)):
                    b = texts[j]
                    if b.get("meta", {}).get("overlay_ok"):
                        continue
                    inter = _inter_area(a["bbox"], b["bbox"])
                    if inter <= 0:
                        continue
                    smaller = min(_area(a["bbox"]), _area(b["bbox"])) or 1.0
                    if inter / smaller > 0.04:
                        issues.append(f"text_collision:{a['text'][:15]}|{b['text'][:15]}")
        return issues

    def honest_version(self, spec: dict) -> dict | None:
        """Optional: the same data rendered honestly (None if ``spec`` is not distorted)."""
        return None

    def pair_template(self, spec: dict) -> str | None:
        """Optional: id of the template used for honest-vs-distorted pairs of this spec."""
        return None

    # ---- helpers -------------------------------------------------------------------------
    @staticmethod
    def with_hide(spec: dict, key: str) -> dict:
        s = copy.deepcopy(spec)
        s["hide"] = sorted(set(s.get("hide", [])) | set(key.split(",")))
        return s

    def template_by_id(self, tid: str) -> TemplateDef:
        for t in self.templates():
            if t.id == tid:
                return t
        raise KeyError(f"{self.name}: unknown template {tid!r}")


def _area(b: list[float]) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def _inter_area(a: list[float], b: list[float]) -> float:
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    return w * h if w > 0 and h > 0 else 0.0
