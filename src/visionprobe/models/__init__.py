"""Model adapters: Anthropic, OpenAI, Google (keys from environment variables only) and offline mocks."""
from __future__ import annotations

from .base import ModelAdapter, ModelResponse, Request  # noqa: F401
from .mock import MockModel  # noqa: F401


def build_model(spec: dict, tasks=None, seed: int = 0) -> ModelAdapter:
    """Build an adapter from a config dict: ``{name, provider, model, price_in, price_out, ...}``."""
    spec = dict(spec)
    provider = spec.pop("provider")
    name = spec.pop("name", spec.get("model", provider))
    if provider == "mock":
        kind = spec.pop("kind", "random")
        return MockModel(name, kind, tasks=tasks, seed=seed, **spec)
    from .providers import PROVIDERS
    if provider not in PROVIDERS:
        raise ValueError(f"unknown provider {provider!r}; expected one of {sorted(PROVIDERS)} or 'mock'")
    return PROVIDERS[provider](name, **spec)
