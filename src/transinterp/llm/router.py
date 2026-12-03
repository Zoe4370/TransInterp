"""The multi-model router.

Responsibilities
----------------
1. **Fan-out.** Ask N models the same question concurrently, with a bounded
   semaphore so a 40-model council does not open 40 sockets at once.
2. **Fallback.** If a model's provider is down or rate-limited, optionally
   retry the *same logical slot* on a cheaper/alternate model, so a council
   run degrades gracefully instead of losing a member.
3. **Accounting.** Record latency, token usage, attempts and errors per call,
   because "which model was actually good at this" is an empirical question
   and the answer belongs in the artifact.
4. **Determinism of ordering.** Results come back in the order requested, not
   in completion order, so downstream tables are stable.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

import httpx

from .providers import LLMResponse, ProviderError, call_model
from .registry import ModelRegistry, ModelSpec


@dataclass
class CallRecord:
    spec: ModelSpec
    response: LLMResponse | None
    error: str | None
    wall_ms: float

    @property
    def ok(self) -> bool:
        return self.response is not None and self.response.ok

    def to_dict(self) -> dict[str, Any]:
        return {
            "provider": self.spec.provider,
            "model_id": self.spec.model_id,
            "tier": self.spec.tier,
            "ok": self.ok,
            "error": self.error,
            "wall_ms": round(self.wall_ms, 1),
            "latency_ms": round(self.response.latency_ms, 1) if self.response else None,
            "prompt_tokens": self.response.prompt_tokens if self.response else 0,
            "completion_tokens": self.response.completion_tokens if self.response else 0,
            "attempts": self.response.attempts if self.response else 0,
        }


@dataclass
class RouterStats:
    calls: list[CallRecord] = field(default_factory=list)

    @property
    def n_ok(self) -> int:
        return sum(1 for c in self.calls if c.ok)

    @property
    def n_failed(self) -> int:
        return sum(1 for c in self.calls if not c.ok)

    def by_provider(self) -> dict[str, dict[str, int]]:
        out: dict[str, dict[str, int]] = {}
        for c in self.calls:
            p = c.spec.provider
            out.setdefault(p, {"ok": 0, "failed": 0})
            out[p]["ok" if c.ok else "failed"] += 1
        return out

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_calls": len(self.calls),
            "n_ok": self.n_ok,
            "n_failed": self.n_failed,
            "by_provider": self.by_provider(),
            "calls": [c.to_dict() for c in self.calls],
        }


class MultiModelRouter:
    """Concurrent, fault-tolerant access to many models."""

    def __init__(
        self,
        registry: ModelRegistry | None = None,
        *,
        timeout_s: float = 120.0,
        max_concurrency: int = 8,
        max_retries: int = 3,
    ):
        self.registry = registry or ModelRegistry.load()
        self.timeout_s = timeout_s
        self.max_concurrency = max_concurrency
        self.max_retries = max_retries
        self.stats = RouterStats()

    # ------------------------------------------------------------------
    def available(self, include_paid: bool = True, include_local: bool = True) -> list[ModelSpec]:
        return self.registry.available(include_paid=include_paid, include_local=include_local)

    def resolve(self, keys: Sequence[str]) -> list[ModelSpec]:
        """Turn ``provider:model`` strings (or bare model ids) into specs."""
        out: list[ModelSpec] = []
        for k in keys:
            spec = self.registry.get(k)
            if spec is None:
                raise KeyError(f"unknown model {k!r}; run `transinterp models` to list available ids")
            out.append(spec)
        return out

    # ------------------------------------------------------------------
    async def complete(
        self,
        spec: ModelSpec,
        system: str,
        user: str,
        *,
        max_tokens: int = 2048,
        temperature: float = 0.2,
        json_mode: bool = False,
        fallbacks: Sequence[ModelSpec] = (),
    ) -> CallRecord:
        """Call one model, optionally falling back to alternates on failure."""
        chain = [spec, *fallbacks]
        last_error: str | None = None
        t0 = time.perf_counter()

        async with httpx.AsyncClient(timeout=self.timeout_s) as client:
            for candidate in chain:
                try:
                    resp = await call_model(
                        client, candidate, system, user,
                        max_tokens=max_tokens, temperature=temperature,
                        max_retries=self.max_retries, json_mode=json_mode,
                    )
                    rec = CallRecord(candidate, resp, None, (time.perf_counter() - t0) * 1000)
                    self.stats.calls.append(rec)
                    return rec
                except ProviderError as exc:
                    last_error = str(exc)
                except Exception as exc:  # noqa: BLE001 - surface, don't crash the council
                    last_error = f"{type(exc).__name__}: {exc}"

        rec = CallRecord(spec, None, last_error, (time.perf_counter() - t0) * 1000)
        self.stats.calls.append(rec)
        return rec

    # ------------------------------------------------------------------
    async def fan_out(
        self,
        specs: Iterable[ModelSpec],
        system: str,
        user: str,
        *,
        max_tokens: int = 2048,
        temperature: float = 0.2,
        json_mode: bool = False,
        fallback_map: dict[str, list[ModelSpec]] | None = None,
    ) -> list[CallRecord]:
        """Ask every spec concurrently; return records in input order."""
        specs = list(specs)
        sem = asyncio.Semaphore(self.max_concurrency)
        fallback_map = fallback_map or {}

        async def _one(spec: ModelSpec) -> CallRecord:
            async with sem:
                return await self.complete(
                    spec, system, user,
                    max_tokens=max_tokens, temperature=temperature,
                    json_mode=json_mode,
                    fallbacks=fallback_map.get(spec.key, ()),
                )

        return list(await asyncio.gather(*(_one(s) for s in specs)))

    # ------------------------------------------------------------------
    def build_fallback_map(self, specs: Sequence[ModelSpec]) -> dict[str, list[ModelSpec]]:
        """For each spec, propose up to two alternates from the same tier.

        The point is resilience, not quality: if Claude is rate-limited, a
        Groq-hosted open model still produces a hypothesis that can be
        falsified. The record shows which model actually answered.
        """
        by_tier: dict[str, list[ModelSpec]] = {}
        for s in self.registry.available():
            by_tier.setdefault(s.tier, []).append(s)
        out: dict[str, list[ModelSpec]] = {}
        for s in specs:
            alts = [a for a in by_tier.get(s.tier, []) if a.key != s.key and a.provider != s.provider]
            out[s.key] = alts[:2]
        return out
