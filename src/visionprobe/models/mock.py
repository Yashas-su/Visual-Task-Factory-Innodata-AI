"""Offline mock models (deterministic). They exercise the whole harness without any API key.

``mock_noisy`` is a *synthetic* behaviour model (accuracy degrades with perturbation severity and distortion,
and it sometimes over-answers unanswerable items); it exists to demonstrate the analysis pipeline and is
never a statement about any real model.
"""
from __future__ import annotations

import hashlib
from collections import Counter, defaultdict
from typing import Any

from ..core.schema import UNANSWERABLE, Task
from .base import ModelAdapter, ModelResponse, Request


def _u(*parts: Any) -> float:
    h = hashlib.sha256("|".join(map(str, parts)).encode()).digest()
    return int.from_bytes(h[:8], "big") / 2 ** 64


def _fmt(value: Any, ftype: str) -> str:
    if value == UNANSWERABLE:
        return UNANSWERABLE
    if ftype == "boolean":
        return "yes" if value else "no"
    if isinstance(value, (list, tuple)):
        return ", ".join(map(str, value)) if value else "none"
    if isinstance(value, float):
        return f"{value:.10g}"
    return str(value)


def reply(value: Any, ftype: str, condition: str) -> str:
    body = f"ANSWER: {_fmt(value, ftype)}"
    return body if condition == "direct" else f"Looking at the image and checking the evidence step by step.\n{body}"


def random_answer(task: Task, key: str) -> Any:
    sp = task.answer_space or {}
    k = sp.get("kind")
    if k == "bool":
        return _u(key, "b") < 0.5
    if k == "choices" and sp.get("choices"):
        ch = sp["choices"]
        return ch[int(_u(key, "c") * len(ch)) % len(ch)]
    if k == "int":
        lo, hi = sp["lo"], sp["hi"]
        return lo + int(_u(key, "i") * (hi - lo + 1))
    if k == "float":
        lo, hi = sp["lo"], sp["hi"]
        return round(lo + _u(key, "f") * (hi - lo), 2)
    if k in ("set", "ordered_list"):
        u = list(sp.get("universe") or [])
        return u[: max(1, len(u) // 2)]
    return "unknown"


def _ftype(task: Task) -> str:
    ft = task.meta.get("format_type") or task.answer_type
    return "categorical" if ft == "unanswerable" else ft


class MockModel(ModelAdapter):
    """kind in {random, oracle, always_abstain, always_same, noisy}."""

    cacheable = False

    def __init__(self, name: str, kind: str, tasks: list[Task] | None = None, seed: int = 0, base_acc: float = 0.85,
                 perturb_penalty: float = 0.12, distortion_penalty: float = 0.25, overconfidence: float = 0.6, **kw: Any):
        super().__init__(name, **kw)
        self.kind, self.seed = kind, seed
        self.base_acc, self.perturb_penalty = base_acc, perturb_penalty
        self.distortion_penalty, self.overconfidence = distortion_penalty, overconfidence
        self.prior: dict[str, Any] = {}
        if kind == "always_same":
            by_t: dict[str, list] = defaultdict(list)
            for t in tasks or []:
                if t.variant in ("base",) and t.answer_type != "unanswerable":
                    by_t[t.template].append(t.answer)
            for tpl, vals in by_t.items():
                if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in vals):
                    s = sorted(vals)
                    self.prior[tpl] = s[len(s) // 2]
                else:
                    self.prior[tpl] = Counter(map(str, vals)).most_common(1)[0][0] if not all(isinstance(v, bool) for v in vals) \
                        else Counter(vals).most_common(1)[0][0]

    @property
    def cache_id(self) -> str:
        return f"Mock|{self.name}|{self.kind}|{self.seed}|{self.base_acc}|{self.perturb_penalty}|{self.distortion_penalty}|{self.overconfidence}"

    async def generate(self, req: Request) -> ModelResponse:
        t, ft, cond = req.task, _ftype(req.task), req.condition
        key = f"{self.seed}|{self.name}|{t.id}|{cond}|{req.repeat}|{req.image_mode}"
        in_tok, out_tok = len(req.prompt) // 4, (12 if cond == "direct" else 60)
        sees = req.image_mode == "image"
        k = self.kind
        if k == "oracle":
            val = t.answer if sees else UNANSWERABLE
        elif k == "always_abstain":
            val = UNANSWERABLE
        elif k == "random":
            val = random_answer(t, key)
        elif k == "always_same":
            val = self.prior.get(t.template, random_answer(t, "same"))
        elif k == "noisy":
            val = self._noisy(t, key, sees)
        else:
            raise ValueError(f"unknown mock kind {k!r}")
        return ModelResponse(reply(val, ft, cond), in_tok, out_tok, 0.0, None, {"mock": k})

    def _noisy(self, t: Task, key: str, sees: bool) -> Any:
        if not sees:
            return random_answer(t, key)
        acc = self.base_acc
        if t.variant == "perturbed":
            acc -= self.perturb_penalty * int(t.meta.get("severity", 1))
        if t.meta.get("distortion", "none") != "none":
            acc -= self.distortion_penalty
        acc -= 0.04 * (t.difficulty_hint - 1)
        acc = min(0.99, max(0.05, acc))
        if t.answer_type == "unanswerable":
            if _u(key, "ab") < (1 - self.overconfidence):
                return UNANSWERABLE
            return t.meta.get("true_answer") if _u(key, "g") < 0.7 else random_answer(t, key)
        if _u(key, "ok") < acc:
            return t.answer
        if _u(key, "abst") < 0.05:
            return UNANSWERABLE
        wrong = random_answer(t, key)
        return wrong
