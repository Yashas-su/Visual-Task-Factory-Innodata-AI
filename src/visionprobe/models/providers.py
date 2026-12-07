"""HTTP adapters for Anthropic, OpenAI and Google. API keys are read from environment variables only and are
never logged or stored (``core.logging`` also redacts key-shaped strings)."""
from __future__ import annotations

import base64
import os
import time
from pathlib import Path

import httpx

from .base import ModelAdapter, ModelResponse, Request


class MissingKeyError(RuntimeError):
    pass


def _b64(path: str) -> tuple[str, str]:
    data = Path(path).read_bytes()
    mt = "image/jpeg" if path.lower().endswith((".jpg", ".jpeg")) else "image/png"
    return mt, base64.b64encode(data).decode()


class _HTTPModel(ModelAdapter):
    env_vars: tuple[str, ...] = ()
    timeout = 120.0

    def __init__(self, name, model: str | None = None, base_url: str | None = None, transport: httpx.AsyncBaseTransport | None = None,
                 api_key_env: str | None = None, **kw):
        super().__init__(name, **kw)
        self.model = model or name
        self.base_url = base_url
        self.transport = transport
        self.api_key_env = api_key_env

    def _key(self) -> str:
        names = (self.api_key_env,) if self.api_key_env else self.env_vars
        for n in names:
            if n and os.environ.get(n):
                return os.environ[n]
        raise MissingKeyError(f"set one of the environment variables {list(names)} to use {self.name}")

    @property
    def cache_id(self) -> str:
        return f"{self.__class__.__name__}|{self.model}|{self.max_tokens}|{self.temperature}"

    def build(self, req: Request) -> tuple[str, dict, dict]:  # url, headers, json
        raise NotImplementedError

    def parse(self, data: dict) -> tuple[str, int, int]:
        raise NotImplementedError

    async def generate(self, req: Request) -> ModelResponse:
        url, headers, body = self.build(req)
        t0 = time.perf_counter()
        try:
            async with httpx.AsyncClient(transport=self.transport, timeout=self.timeout) as c:
                r = await c.post(url, headers=headers, json=body)
            dt = time.perf_counter() - t0
            if r.status_code >= 400:
                return ModelResponse("", 0, 0, dt, f"http {r.status_code}", {"retryable": r.status_code in (408, 409, 429) or r.status_code >= 500,
                                                                           "body": r.text[:200]})
            text, i, o = self.parse(r.json())
            return ModelResponse(text, i, o, dt)
        except (httpx.TimeoutException, httpx.TransportError) as e:
            return ModelResponse("", 0, 0, time.perf_counter() - t0, f"transport: {type(e).__name__}", {"retryable": True})


class AnthropicModel(_HTTPModel):
    env_vars = ("ANTHROPIC_API_KEY",)

    def build(self, req):
        content = []
        if req.image_path:
            mt, b = _b64(req.image_path)
            content.append({"type": "image", "source": {"type": "base64", "media_type": mt, "data": b}})
        content.append({"type": "text", "text": req.prompt})
        return ((self.base_url or "https://api.anthropic.com") + "/v1/messages",
                {"x-api-key": self._key(), "anthropic-version": "2023-06-01", "content-type": "application/json"},
                {"model": self.model, "max_tokens": self.max_tokens, "temperature": self.temperature,
                 "messages": [{"role": "user", "content": content}]})

    def parse(self, data):
        text = "".join(b.get("text", "") for b in data.get("content", []) if b.get("type") == "text")
        u = data.get("usage", {})
        return text, int(u.get("input_tokens", 0)), int(u.get("output_tokens", 0))


class OpenAIModel(_HTTPModel):
    env_vars = ("OPENAI_API_KEY",)

    def build(self, req):
        content = []
        if req.image_path:
            mt, b = _b64(req.image_path)
            content.append({"type": "image_url", "image_url": {"url": f"data:{mt};base64,{b}"}})
        content.append({"type": "text", "text": req.prompt})
        return ((self.base_url or "https://api.openai.com") + "/v1/chat/completions",
                {"Authorization": f"Bearer {self._key()}", "content-type": "application/json"},
                {"model": self.model, "max_completion_tokens": self.max_tokens, "temperature": self.temperature,
                 "messages": [{"role": "user", "content": content}]})

    def parse(self, data):
        text = (data.get("choices") or [{}])[0].get("message", {}).get("content") or ""
        u = data.get("usage", {})
        return text, int(u.get("prompt_tokens", 0)), int(u.get("completion_tokens", 0))


class GoogleModel(_HTTPModel):
    env_vars = ("GOOGLE_API_KEY", "GEMINI_API_KEY")

    def build(self, req):
        parts = []
        if req.image_path:
            mt, b = _b64(req.image_path)
            parts.append({"inline_data": {"mime_type": mt, "data": b}})
        parts.append({"text": req.prompt})
        base = self.base_url or "https://generativelanguage.googleapis.com"
        return (f"{base}/v1beta/models/{self.model}:generateContent",
                {"x-goog-api-key": self._key(), "content-type": "application/json"},
                {"contents": [{"role": "user", "parts": parts}],
                 "generationConfig": {"temperature": self.temperature, "maxOutputTokens": self.max_tokens}})

    def parse(self, data):
        cands = data.get("candidates") or [{}]
        text = "".join(p.get("text", "") for p in cands[0].get("content", {}).get("parts", []))
        u = data.get("usageMetadata", {})
        return text, int(u.get("promptTokenCount", 0)), int(u.get("candidatesTokenCount", 0))


PROVIDERS = {"anthropic": AnthropicModel, "openai": OpenAIModel, "google": GoogleModel}
