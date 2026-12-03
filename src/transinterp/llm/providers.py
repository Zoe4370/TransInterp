"""Provider transports.

Three wire formats cover essentially every hosted model today:

* **Anthropic Messages** — ``/v1/messages`` with ``x-api-key``.
* **OpenAI Chat Completions** — ``/chat/completions`` with a bearer token.
  Groq, OpenRouter, Together, Fireworks, DeepSeek, Mistral, Cerebras,
  SambaNova, NVIDIA, the HF router, Ollama, vLLM and LM Studio all speak it.
* **Google Gemini** — ``:generateContent`` with a query-string key.

Each transport is a small async function with the same signature, so the
router can treat them uniformly. Retries are exponential with jitter and only
on retryable status codes (429, 5xx, timeouts); a 400 is a bug in the request
and is surfaced immediately rather than retried into a rate limit.
"""

from __future__ import annotations

import asyncio
import os
import random
from dataclasses import dataclass
from typing import Any

import httpx

from .registry import OPENAI_COMPATIBLE, PROVIDER_ENV, ModelSpec


class ProviderError(RuntimeError):
    """A provider call failed in a way the caller should see."""

    def __init__(self, provider: str, model: str, message: str, status: int | None = None):
        self.provider = provider
        self.model = model
        self.status = status
        super().__init__(f"[{provider}:{model}] {message}")


@dataclass
class LLMResponse:
    provider: str
    model_id: str
    content: str
    latency_ms: float
    prompt_tokens: int = 0
    completion_tokens: int = 0
    attempts: int = 1
    raw: dict[str, Any] | None = None

    @property
    def ok(self) -> bool:
        return bool(self.content and self.content.strip())

    def to_dict(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "model_id": self.model_id,
            "content": self.content,
            "latency_ms": self.latency_ms,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "attempts": self.attempts,
        }


RETRYABLE = {408, 409, 425, 429, 500, 502, 503, 504, 529}


def _base_url(provider: str) -> str:
    _, base_var, default = PROVIDER_ENV[provider]
    if base_var and os.getenv(base_var):
        return os.environ[base_var].rstrip("/")
    return (default or "").rstrip("/")


def _api_key(provider: str) -> str | None:
    key_var, _, _ = PROVIDER_ENV[provider]
    if key_var is None:
        return None
    return os.getenv(key_var)


async def _post_with_retry(
    client: httpx.AsyncClient,
    url: str,
    *,
    headers: dict[str, str],
    json_body: dict[str, Any],
    provider: str,
    model: str,
    max_retries: int = 3,
    base_delay: float = 1.0,
) -> tuple[dict[str, Any], int]:
    """POST with exponential backoff + jitter on retryable failures."""
    last_exc: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            r = await client.post(url, headers=headers, json=json_body)
            if r.status_code in RETRYABLE and attempt < max_retries:
                delay = base_delay * (2 ** (attempt - 1)) + random.uniform(0, 0.5)
                await asyncio.sleep(delay)
                continue
            if r.status_code >= 400:
                raise ProviderError(
                    provider, model,
                    f"HTTP {r.status_code}: {r.text[:400]}",
                    status=r.status_code,
                )
            return r.json(), attempt
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            last_exc = exc
            if attempt < max_retries:
                delay = base_delay * (2 ** (attempt - 1)) + random.uniform(0, 0.5)
                await asyncio.sleep(delay)
                continue
            raise ProviderError(provider, model, f"transport error: {exc}") from exc
    raise ProviderError(provider, model, f"exhausted retries: {last_exc}")


# ----------------------------------------------------------------------
# Anthropic
# ----------------------------------------------------------------------
async def call_anthropic(
    client: httpx.AsyncClient,
    spec: ModelSpec,
    system: str,
    user: str,
    *,
    max_tokens: int = 2048,
    temperature: float = 0.2,
    max_retries: int = 3,
) -> LLMResponse:
    key = _api_key("anthropic")
    if not key:
        raise ProviderError("anthropic", spec.model_id, "ANTHROPIC_API_KEY not set")
    payload: dict[str, Any] = {
        "model": spec.model_id,
        "max_tokens": min(max_tokens, spec.max_output),
        "system": system,
        "messages": [{"role": "user", "content": user}],
        "temperature": temperature,
    }
    if spec.reasoning:
        budget = max(1024, min(4096, payload["max_tokens"] // 2))
        payload["thinking"] = {"type": "enabled", "budget_tokens": budget}
        payload.pop("temperature", None)

    loop = asyncio.get_running_loop()
    t0 = loop.time()
    data, attempts = await _post_with_retry(
        client,
        f"{_base_url('anthropic')}/messages",
        headers={
            "x-api-key": key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        },
        json_body=payload,
        provider="anthropic",
        model=spec.model_id,
        max_retries=max_retries,
    )
    blocks = [b.get("text", "") for b in data.get("content", []) if b.get("type") == "text"]
    usage = data.get("usage", {})
    return LLMResponse(
        provider="anthropic",
        model_id=spec.model_id,
        content="\n".join(blocks).strip(),
        latency_ms=(loop.time() - t0) * 1000,
        prompt_tokens=int(usage.get("input_tokens", 0)),
        completion_tokens=int(usage.get("output_tokens", 0)),
        attempts=attempts,
    )


# ----------------------------------------------------------------------
# OpenAI-compatible
# ----------------------------------------------------------------------
async def call_openai_compatible(
    client: httpx.AsyncClient,
    spec: ModelSpec,
    system: str,
    user: str,
    *,
    max_tokens: int = 2048,
    temperature: float = 0.2,
    max_retries: int = 3,
    json_mode: bool = False,
) -> LLMResponse:
    provider = spec.provider
    key = _api_key(provider)
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    if provider == "openrouter":
        headers["HTTP-Referer"] = "https://github.com/Zoe4370/TransInterp"
        headers["X-Title"] = "TransInterp"

    payload: dict[str, Any] = {
        "model": spec.model_id,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "max_tokens": min(max_tokens, spec.max_output),
        "temperature": temperature,
    }
    if json_mode and spec.supports_json:
        payload["response_format"] = {"type": "json_object"}

    loop = asyncio.get_running_loop()
    t0 = loop.time()
    data, attempts = await _post_with_retry(
        client,
        f"{_base_url(provider)}/chat/completions",
        headers=headers,
        json_body=payload,
        provider=provider,
        model=spec.model_id,
        max_retries=max_retries,
    )
    try:
        content = data["choices"][0]["message"]["content"] or ""
    except (KeyError, IndexError) as exc:
        raise ProviderError(provider, spec.model_id, f"malformed response: {data}") from exc
    usage = data.get("usage", {}) or {}
    return LLMResponse(
        provider=provider,
        model_id=spec.model_id,
        content=content.strip(),
        latency_ms=(loop.time() - t0) * 1000,
        prompt_tokens=int(usage.get("prompt_tokens", 0)),
        completion_tokens=int(usage.get("completion_tokens", 0)),
        attempts=attempts,
    )


# ----------------------------------------------------------------------
# Google Gemini
# ----------------------------------------------------------------------
async def call_gemini(
    client: httpx.AsyncClient,
    spec: ModelSpec,
    system: str,
    user: str,
    *,
    max_tokens: int = 2048,
    temperature: float = 0.2,
    max_retries: int = 3,
) -> LLMResponse:
    key = _api_key("google")
    if not key:
        raise ProviderError("google", spec.model_id, "GEMINI_API_KEY not set")
    url = f"{_base_url('google')}/models/{spec.model_id}:generateContent?key={key}"
    gen_cfg: dict[str, Any] = {
        "maxOutputTokens": min(max_tokens, spec.max_output),
        "temperature": temperature,
    }
    if spec.reasoning:
        gen_cfg["thinkingConfig"] = {"thinkingBudget": 2048}

    loop = asyncio.get_running_loop()
    t0 = loop.time()
    data, attempts = await _post_with_retry(
        client,
        url,
        headers={"Content-Type": "application/json"},
        json_body={
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": user}]}],
            "generationConfig": gen_cfg,
        },
        provider="google",
        model=spec.model_id,
        max_retries=max_retries,
    )
    try:
        parts = data["candidates"][0]["content"]["parts"]
    except (KeyError, IndexError) as exc:
        raise ProviderError("google", spec.model_id, f"malformed response: {data}") from exc
    text = "\n".join(p.get("text", "") for p in parts if "text" in p)
    usage = data.get("usageMetadata", {}) or {}
    return LLMResponse(
        provider="google",
        model_id=spec.model_id,
        content=text.strip(),
        latency_ms=(loop.time() - t0) * 1000,
        prompt_tokens=int(usage.get("promptTokenCount", 0)),
        completion_tokens=int(usage.get("candidatesTokenCount", 0)),
        attempts=attempts,
    )


# ----------------------------------------------------------------------
# dispatch
# ----------------------------------------------------------------------
async def call_model(
    client: httpx.AsyncClient,
    spec: ModelSpec,
    system: str,
    user: str,
    *,
    max_tokens: int = 2048,
    temperature: float = 0.2,
    max_retries: int = 3,
    json_mode: bool = False,
) -> LLMResponse:
    """Route a request to the right transport for ``spec.provider``."""
    if spec.provider == "anthropic":
        return await call_anthropic(
            client, spec, system, user,
            max_tokens=max_tokens, temperature=temperature, max_retries=max_retries,
        )
    if spec.provider == "google":
        return await call_gemini(
            client, spec, system, user,
            max_tokens=max_tokens, temperature=temperature, max_retries=max_retries,
        )
    if spec.provider in OPENAI_COMPATIBLE:
        return await call_openai_compatible(
            client, spec, system, user,
            max_tokens=max_tokens, temperature=temperature,
            max_retries=max_retries, json_mode=json_mode,
        )
    raise ProviderError(spec.provider, spec.model_id, "unsupported provider")
