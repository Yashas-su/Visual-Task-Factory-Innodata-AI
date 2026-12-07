"""Model adapter interface."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from ..core.schema import Task


@dataclass
class Request:
    task: Task
    prompt: str
    image_path: str | None          # None => no-image control
    image_mode: str = "image"       # image | none | blank
    condition: str = "direct"
    repeat: int = 0


@dataclass
class ModelResponse:
    text: str
    input_tokens: int = 0
    output_tokens: int = 0
    latency_s: float = 0.0
    error: str | None = None
    meta: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return self.__dict__.copy()


class ModelAdapter(ABC):
    """One model endpoint. ``generate`` must never raise for transient API errors; retries live in the harness."""

    cacheable = True  # mocks depend on hidden task state, so they opt out of the content-addressed cache

    def __init__(self, name: str, price_in: float | None = None, price_out: float | None = None, max_tokens: int = 700,
                 temperature: float = 0.0, **extra: Any):
        self.name, self.price_in, self.price_out = name, price_in, price_out
        self.max_tokens, self.temperature, self.extra = max_tokens, temperature, extra

    @property
    def cache_id(self) -> str:
        """Everything that changes the model's behaviour, for the content-addressed cache."""
        return f"{self.__class__.__name__}|{self.name}|{self.max_tokens}|{self.temperature}"

    @abstractmethod
    async def generate(self, req: Request) -> ModelResponse: ...

    def cost(self, in_tok: int, out_tok: int) -> float | None:
        if self.price_in is None or self.price_out is None:
            return None
        return (in_tok * self.price_in + out_tok * self.price_out) / 1e6

    def estimate_tokens(self, req: Request, image_px: tuple[int, int] | None) -> tuple[int, int]:
        """Rough (input, output) token estimate for dry-run cost estimation."""
        txt = len(req.prompt) // 4 + 20
        img = 0 if image_px is None else max(85, int(image_px[0] * image_px[1] / 750))
        out = 12 if req.condition == "direct" else 180
        return txt + img, out
