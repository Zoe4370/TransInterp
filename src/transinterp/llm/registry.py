"""A data-driven registry of models and providers.

Why a registry instead of a hard-coded list
-------------------------------------------
Model names churn every few weeks. A library that hard-codes them is stale on
release day. This module ships a *default* catalogue (real, current model ids
as of the release) but loads user overrides from ``~/.transinterp/models.yaml``
or ``$TRANSINTERP_MODELS``, so adding a model is a config edit, not a fork.

Every entry declares:

* ``provider``  — which transport to use (see :mod:`transinterp.llm.providers`)
* ``model_id``  — the exact string the provider expects
* ``tier``      — ``frontier`` | ``fast`` | ``free`` | ``local``
* ``context``   — approximate context window, for prompt budgeting
* ``notes``     — human-readable caveat (e.g. "free tier, rate limited")

The registry also knows which environment variable holds each provider's key,
so ``available()`` can tell you what will actually work on this machine
without making a network call.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

Tier = Literal["frontier", "fast", "free", "local"]

# provider -> (api-key env var, base-url env var, default base url)
PROVIDER_ENV: dict[str, tuple[str | None, str | None, str | None]] = {
    "anthropic": ("ANTHROPIC_API_KEY", "ANTHROPIC_BASE_URL", "https://api.anthropic.com/v1"),
    "openai": ("OPENAI_API_KEY", "OPENAI_BASE_URL", "https://api.openai.com/v1"),
    "google": ("GEMINI_API_KEY", "GEMINI_BASE_URL", "https://generativelanguage.googleapis.com/v1beta"),
    "groq": ("GROQ_API_KEY", "GROQ_BASE_URL", "https://api.groq.com/openai/v1"),
    "openrouter": ("OPENROUTER_API_KEY", "OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"),
    "together": ("TOGETHER_API_KEY", "TOGETHER_BASE_URL", "https://api.together.xyz/v1"),
    "fireworks": ("FIREWORKS_API_KEY", "FIREWORKS_BASE_URL", "https://api.fireworks.ai/inference/v1"),
    "deepseek": ("DEEPSEEK_API_KEY", "DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1"),
    "mistral": ("MISTRAL_API_KEY", "MISTRAL_BASE_URL", "https://api.mistral.ai/v1"),
    "cerebras": ("CEREBRAS_API_KEY", "CEREBRAS_BASE_URL", "https://api.cerebras.ai/v1"),
    "sambanova": ("SAMBANOVA_API_KEY", "SAMBANOVA_BASE_URL", "https://api.sambanova.ai/v1"),
    "hyperbolic": ("HYPERBOLIC_API_KEY", "HYPERBOLIC_BASE_URL", "https://api.hyperbolic.xyz/v1"),
    "nvidia": ("NVIDIA_API_KEY", "NVIDIA_BASE_URL", "https://integrate.api.nvidia.com/v1"),
    "huggingface": ("HF_TOKEN", "HF_BASE_URL", "https://router.huggingface.co/v1"),
    "ollama": (None, "OLLAMA_BASE_URL", "http://localhost:11434/v1"),
    "vllm": (None, "VLLM_BASE_URL", "http://localhost:8000/v1"),
    "lmstudio": (None, "LMSTUDIO_BASE_URL", "http://localhost:1234/v1"),
}

# Providers that speak the OpenAI chat-completions wire format.
OPENAI_COMPATIBLE = {
    "openai", "groq", "openrouter", "together", "fireworks", "deepseek",
    "mistral", "cerebras", "sambanova", "hyperbolic", "nvidia",
    "huggingface", "ollama", "vllm", "lmstudio",
}


@dataclass(frozen=True)
class ModelSpec:
    provider: str
    model_id: str
    tier: Tier = "fast"
    context: int = 128_000
    notes: str = ""
    max_output: int = 4096
    supports_json: bool = True
    reasoning: bool = False

    @property
    def key(self) -> str:
        return f"{self.provider}:{self.model_id}"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ----------------------------------------------------------------------
# default catalogue
# ----------------------------------------------------------------------
DEFAULT_MODELS: list[ModelSpec] = [
    # --- Anthropic ---------------------------------------------------
    ModelSpec("anthropic", "claude-opus-4-5-20251101", "frontier", 200_000, "strongest reasoning", reasoning=True),
    ModelSpec("anthropic", "claude-sonnet-4-5-20250929", "frontier", 200_000, "best cost/quality", reasoning=True),
    ModelSpec("anthropic", "claude-haiku-4-5-20251001", "fast", 200_000, "cheap, fast"),
    ModelSpec("anthropic", "claude-3-7-sonnet-20250219", "frontier", 200_000, "extended thinking"),
    # --- OpenAI ------------------------------------------------------
    ModelSpec("openai", "gpt-5", "frontier", 400_000, "flagship", reasoning=True),
    ModelSpec("openai", "gpt-5-mini", "fast", 400_000, "cheap flagship"),
    ModelSpec("openai", "gpt-5-nano", "fast", 400_000, "cheapest"),
    ModelSpec("openai", "o3", "frontier", 200_000, "reasoning", reasoning=True),
    ModelSpec("openai", "o4-mini", "fast", 200_000, "cheap reasoning", reasoning=True),
    ModelSpec("openai", "gpt-4.1", "frontier", 1_000_000, "long context"),
    ModelSpec("openai", "gpt-4o", "fast", 128_000, "legacy workhorse"),
    # --- Google ------------------------------------------------------
    ModelSpec("google", "gemini-2.5-pro", "frontier", 1_000_000, "long context, thinking", reasoning=True),
    ModelSpec("google", "gemini-2.5-flash", "fast", 1_000_000, "free tier available"),
    ModelSpec("google", "gemini-2.5-flash-lite", "free", 1_000_000, "free tier, fastest"),
    ModelSpec("google", "gemini-2.0-flash", "free", 1_000_000, "free tier"),
    # --- Groq (free tier, very fast) ---------------------------------
    ModelSpec("groq", "llama-3.3-70b-versatile", "free", 128_000, "free tier"),
    ModelSpec("groq", "llama-3.1-8b-instant", "free", 128_000, "free tier, fastest"),
    ModelSpec("groq", "openai/gpt-oss-120b", "free", 128_000, "free tier, open weights"),
    ModelSpec("groq", "openai/gpt-oss-20b", "free", 128_000, "free tier"),
    ModelSpec("groq", "meta-llama/llama-4-scout-17b-16e-instruct", "free", 128_000, "free tier"),
    ModelSpec("groq", "meta-llama/llama-4-maverick-17b-128e-instruct", "free", 128_000, "free tier"),
    ModelSpec("groq", "qwen/qwen3-32b", "free", 128_000, "free tier"),
    ModelSpec("groq", "deepseek-r1-distill-llama-70b", "free", 128_000, "free tier, reasoning"),
    ModelSpec("groq", "moonshotai/kimi-k2-instruct", "free", 128_000, "free tier"),
    # --- OpenRouter (one key, hundreds of models) --------------------
    ModelSpec("openrouter", "anthropic/claude-sonnet-4.5", "frontier", 200_000, "via OpenRouter"),
    ModelSpec("openrouter", "openai/gpt-5", "frontier", 400_000, "via OpenRouter"),
    ModelSpec("openrouter", "google/gemini-2.5-pro", "frontier", 1_000_000, "via OpenRouter"),
    ModelSpec("openrouter", "deepseek/deepseek-r1", "free", 128_000, "free variant"),
    ModelSpec("openrouter", "qwen/qwen3-235b-a22b", "free", 128_000, "free variant"),
    ModelSpec("openrouter", "meta-llama/llama-3.3-70b-instruct", "free", 128_000, "free variant"),
    ModelSpec("openrouter", "mistralai/mistral-large", "frontier", 128_000, "via OpenRouter"),
    # --- DeepSeek ----------------------------------------------------
    ModelSpec("deepseek", "deepseek-chat", "fast", 128_000, "cheap"),
    ModelSpec("deepseek", "deepseek-reasoner", "frontier", 128_000, "reasoning", reasoning=True),
    # --- Together ----------------------------------------------------
    ModelSpec("together", "meta-llama/Llama-3.3-70B-Instruct-Turbo", "fast", 128_000, "hosted"),
    ModelSpec("together", "Qwen/Qwen2.5-72B-Instruct-Turbo", "fast", 32_000, "hosted"),
    ModelSpec("together", "deepseek-ai/DeepSeek-R1", "frontier", 128_000, "reasoning", reasoning=True),
    # --- Fireworks ---------------------------------------------------
    ModelSpec("fireworks", "accounts/fireworks/models/llama-v3p3-70b-instruct", "fast", 128_000, "hosted"),
    ModelSpec("fireworks", "accounts/fireworks/models/deepseek-r1", "frontier", 128_000, "reasoning", reasoning=True),
    # --- Mistral -----------------------------------------------------
    ModelSpec("mistral", "mistral-large-latest", "frontier", 128_000, "EU flagship"),
    ModelSpec("mistral", "mistral-small-latest", "fast", 128_000, "cheap"),
    ModelSpec("mistral", "codestral-latest", "fast", 256_000, "code"),
    # --- Cerebras (very fast inference) ------------------------------
    ModelSpec("cerebras", "llama-3.3-70b", "fast", 128_000, "wafer-scale speed"),
    ModelSpec("cerebras", "qwen-3-32b", "fast", 128_000, "wafer-scale speed"),
    # --- SambaNova ---------------------------------------------------
    ModelSpec("sambanova", "Meta-Llama-3.3-70B-Instruct", "fast", 128_000, "hosted"),
    ModelSpec("sambanova", "DeepSeek-R1", "frontier", 128_000, "reasoning", reasoning=True),
    # --- NVIDIA NIM --------------------------------------------------
    ModelSpec("nvidia", "meta/llama-3.3-70b-instruct", "fast", 128_000, "NIM"),
    ModelSpec("nvidia", "deepseek-ai/deepseek-r1", "frontier", 128_000, "NIM reasoning", reasoning=True),
    # --- Hugging Face Inference Router -------------------------------
    ModelSpec("huggingface", "meta-llama/Llama-3.3-70B-Instruct", "free", 128_000, "HF router"),
    ModelSpec("huggingface", "Qwen/Qwen2.5-72B-Instruct", "free", 32_000, "HF router"),
    ModelSpec("huggingface", "mistralai/Mistral-7B-Instruct-v0.3", "free", 32_000, "HF router"),
    ModelSpec("huggingface", "HuggingFaceH4/zephyr-7b-beta", "free", 32_000, "HF router"),
    # --- Local -------------------------------------------------------
    ModelSpec("ollama", "llama3.3", "local", 128_000, "local, no key"),
    ModelSpec("ollama", "qwen2.5:32b", "local", 32_000, "local, no key"),
    ModelSpec("ollama", "deepseek-r1:14b", "local", 128_000, "local reasoning"),
    ModelSpec("vllm", "any-model", "local", 128_000, "point at your vLLM server"),
]


@dataclass
class ModelRegistry:
    """A queryable catalogue of :class:`ModelSpec` entries."""

    models: list[ModelSpec] = field(default_factory=lambda: list(DEFAULT_MODELS))

    @classmethod
    def load(cls, path: str | Path | None = None) -> ModelRegistry:
        """Load the default catalogue plus any user overrides."""
        models = list(DEFAULT_MODELS)
        candidates = []
        if path:
            candidates.append(Path(path))
        if os.getenv("TRANSINTERP_MODELS"):
            candidates.append(Path(os.environ["TRANSINTERP_MODELS"]))
        candidates.append(Path.home() / ".transinterp" / "models.yaml")
        candidates.append(Path.home() / ".transinterp" / "models.json")

        for cand in candidates:
            if not cand.exists():
                continue
            try:
                data = _read_any(cand)
            except Exception:
                continue
            for entry in data.get("models", []):
                try:
                    models.append(ModelSpec(**entry))
                except TypeError:
                    continue
        seen: dict[str, ModelSpec] = {}
        for m in models:
            seen[m.key] = m
        return cls(models=list(seen.values()))

    def all(self) -> list[ModelSpec]:
        return list(self.models)

    def by_provider(self, provider: str) -> list[ModelSpec]:
        return [m for m in self.models if m.provider == provider]

    def by_tier(self, tier: Tier) -> list[ModelSpec]:
        return [m for m in self.models if m.tier == tier]

    def get(self, key: str) -> ModelSpec | None:
        for m in self.models:
            if m.key == key or m.model_id == key:
                return m
        return None

    def providers(self) -> list[str]:
        return sorted({m.provider for m in self.models})

    @staticmethod
    def provider_ready(provider: str) -> bool:
        key_var, base_var, _ = PROVIDER_ENV.get(provider, (None, None, None))
        if key_var is None:
            return bool(base_var and os.getenv(base_var))
        return bool(os.getenv(key_var))

    def available(self, include_paid: bool = True, include_local: bool = True) -> list[ModelSpec]:
        """Models whose provider has credentials configured on this machine."""
        out = []
        for m in self.models:
            if not include_paid and m.tier not in ("free", "local"):
                continue
            if not include_local and m.tier == "local":
                continue
            if self.provider_ready(m.provider):
                out.append(m)
        return out

    def free_only(self) -> list[ModelSpec]:
        return [m for m in self.available() if m.tier in ("free", "local")]

    def summary(self) -> dict[str, Any]:
        by_provider: dict[str, int] = {}
        for m in self.models:
            by_provider[m.provider] = by_provider.get(m.provider, 0) + 1
        return {
            "total_models": len(self.models),
            "providers": len(by_provider),
            "by_provider": by_provider,
            "by_tier": {t: len(self.by_tier(t)) for t in ("frontier", "fast", "free", "local")},
            "ready_providers": [p for p in by_provider if self.provider_ready(p)],
        }


def _read_any(path: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    if path.suffix in (".yaml", ".yml"):
        try:
            import yaml  # type: ignore
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError("PyYAML is required to read YAML model overrides") from exc
        return yaml.safe_load(text) or {}
    return json.loads(text)
