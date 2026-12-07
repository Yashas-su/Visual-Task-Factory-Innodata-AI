"""Task schema and shared constants (see docs/TASK_SCHEMA.md)."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from typing import Any

UNANSWERABLE = "cannot be determined"

ANSWER_TYPES = (
    "numeric", "integer", "categorical", "multiple_choice", "ordered_list", "set", "boolean", "unanswerable",
)

CAPABILITIES = (
    "perception", "quantitative", "structural", "multistep", "robustness", "epistemic", "integrity",
)

VARIANTS = ("base", "twin", "abstain", "perturbed", "honest")


@dataclass
class Task:
    """One evaluation item. ``answer`` is always JSON-serializable."""

    id: str
    pack: str
    template: str
    variant: str
    base_id: str
    question: str
    answer_type: str
    answer: Any
    image: str
    spec: str
    seed: int
    primary: str
    pair_id: str | None = None
    choices: list[str] | None = None
    tol: dict | None = None
    unit: str | None = None
    secondary: list[str] = field(default_factory=list)
    risk_weight: float = 1.0
    difficulty_hint: int = 1
    features: dict = field(default_factory=dict)
    meta: dict = field(default_factory=dict)
    subquestions: list[dict] = field(default_factory=list)
    answer_space: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Task":
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in names})


@dataclass
class Rejection:
    """A candidate task that failed verification (always logged, never silently dropped)."""

    candidate_id: str
    pack: str
    template: str
    stage: str  # e.g. "V6:margin", "V3:second_solver", "V2:geometry", "V5:cv"
    reason: str
    detail: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)
