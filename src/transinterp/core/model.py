"""A small, fully hookable decoder-only Transformer.

The point of this module is not to be fast. It is to be *transparent*: every
tensor that a mechanistic-interpretability study might want to intervene on is
named, cached, and replaceable through a hook, so that a causal claim can be
executed rather than asserted.

Design notes
------------
* **Named hook points.** ``resid_pre``, ``attn_pattern``, ``head_out``,
  ``attn_out``, ``resid_mid``, ``mlp_out``, ``resid_post`` per layer, plus
  ``resid_embed``. Hooks are ``Callable[[Tensor], Tensor]`` keyed by name.
* **Grouped-query attention.** ``n_kv_heads`` may be smaller than ``n_heads``;
  this is what modern open models actually ship, and a head-level audit that
  cannot express it is auditing a toy.
* **Optional RoPE.** Positional information can be learned (default) or
  rotary, so the "positional shortcut" experiments can be run against both
  positional encodings rather than only the one that is convenient.
* **Deterministic by construction.** No dropout at eval, no fused kernels, no
  nondeterministic reductions beyond what torch itself guarantees on CPU.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

Hook = Callable[[torch.Tensor], torch.Tensor]


@dataclass(frozen=True)
class TransformerConfig:
    """Static shape/behaviour of a :class:`HookedTransformer`."""

    vocab_size: int = 64
    seq_len: int = 32
    d_model: int = 128
    n_heads: int = 4
    n_kv_heads: int | None = None  # defaults to n_heads (no GQA)
    n_layers: int = 2
    d_mlp: int = 256
    dropout: float = 0.0
    use_rope: bool = False
    rope_base: float = 10000.0
    norm_eps: float = 1e-5
    tie_embeddings: bool = False

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        kv = self.n_kv_heads or self.n_heads
        if self.n_heads % kv != 0:
            raise ValueError("n_heads must be divisible by n_kv_heads")
        object.__setattr__(self, "n_kv_heads", kv)

    @property
    def d_head(self) -> int:
        return self.d_model // self.n_heads

    def to_dict(self) -> dict:
        return asdict(self)


def _rope_cache(seq_len: int, d_head: int, base: float, device, dtype):
    """Precompute cos/sin tables for rotary position embeddings."""
    half = d_head // 2
    inv_freq = 1.0 / (base ** (torch.arange(0, half, device=device, dtype=torch.float32) / half))
    t = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)  # [T, half]
    return freqs.cos().to(dtype), freqs.sin().to(dtype)


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate the last dimension of ``x`` ([B, H, T, d_head]) in pairs."""
    x1, x2 = x[..., 0::2], x[..., 1::2]
    c = cos[None, None, :, :]
    s = sin[None, None, :, :]
    rot1 = x1 * c - x2 * s
    rot2 = x1 * s + x2 * c
    out = torch.stack((rot1, rot2), dim=-1)
    return out.flatten(-2)


class HookedAttention(nn.Module):
    """Multi-head (optionally grouped-query) causal self-attention with hooks."""

    def __init__(self, cfg: TransformerConfig, layer_idx: int):
        super().__init__()
        self.cfg = cfg
        self.layer_idx = layer_idx
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads or cfg.n_heads
        self.d_head = cfg.d_head
        self.group_size = self.n_heads // self.n_kv_heads

        self.W_Q = nn.Linear(cfg.d_model, cfg.n_heads * self.d_head, bias=False)
        self.W_K = nn.Linear(cfg.d_model, self.n_kv_heads * self.d_head, bias=False)
        self.W_V = nn.Linear(cfg.d_model, self.n_kv_heads * self.d_head, bias=False)
        self.W_O = nn.Linear(cfg.n_heads * self.d_head, cfg.d_model, bias=False)
        self.attn_dropout = nn.Dropout(cfg.dropout)
        self.register_buffer(
            "causal_mask",
            torch.tril(torch.ones(cfg.seq_len, cfg.seq_len)).view(1, 1, cfg.seq_len, cfg.seq_len),
            persistent=False,
        )

    def forward(
        self,
        x: torch.Tensor,
        cache: dict[str, torch.Tensor] | None = None,
        hooks: dict[str, Hook] | None = None,
    ) -> torch.Tensor:
        B, T, _ = x.shape
        q = self.W_Q(x).view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        k = self.W_K(x).view(B, T, self.n_kv_heads, self.d_head).transpose(1, 2)
        v = self.W_V(x).view(B, T, self.n_kv_heads, self.d_head).transpose(1, 2)

        if self.cfg.use_rope:
            cos, sin = _rope_cache(T, self.d_head, self.cfg.rope_base, x.device, x.dtype)
            q = _apply_rope(q, cos, sin)
            k = _apply_rope(k, cos, sin)

        if self.group_size > 1:
            k = k.repeat_interleave(self.group_size, dim=1)
            v = v.repeat_interleave(self.group_size, dim=1)

        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_head)
        scores = scores.masked_fill(self.causal_mask[:, :, :T, :T] == 0, float("-inf"))
        attn = F.softmax(scores, dim=-1)
        attn = self.attn_dropout(attn)

        if hooks and f"L{self.layer_idx}.attn_pattern" in hooks:
            attn = hooks[f"L{self.layer_idx}.attn_pattern"](attn)
        if cache is not None:
            cache[f"L{self.layer_idx}.attn_pattern"] = attn.detach()

        head_out = attn @ v  # [B, H, T, d_head]
        if hooks and f"L{self.layer_idx}.head_out" in hooks:
            head_out = hooks[f"L{self.layer_idx}.head_out"](head_out)
        if cache is not None:
            cache[f"L{self.layer_idx}.head_out"] = head_out.detach()

        merged = head_out.transpose(1, 2).contiguous().view(B, T, self.n_heads * self.d_head)
        out = self.W_O(merged)
        if hooks and f"L{self.layer_idx}.attn_out" in hooks:
            out = hooks[f"L{self.layer_idx}.attn_out"](out)
        if cache is not None:
            cache[f"L{self.layer_idx}.attn_out"] = out.detach()
        return out


class HookedBlock(nn.Module):
    """Pre-norm transformer block with residual-stream hook points."""

    def __init__(self, cfg: TransformerConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.ln1 = nn.LayerNorm(cfg.d_model, eps=cfg.norm_eps)
        self.attn = HookedAttention(cfg, layer_idx)
        self.ln2 = nn.LayerNorm(cfg.d_model, eps=cfg.norm_eps)
        self.mlp = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.d_mlp),
            nn.GELU(),
            nn.Linear(cfg.d_mlp, cfg.d_model),
        )
        self.drop = nn.Dropout(cfg.dropout)

    def forward(
        self,
        x: torch.Tensor,
        cache: dict[str, torch.Tensor] | None = None,
        hooks: dict[str, Hook] | None = None,
    ) -> torch.Tensor:
        if cache is not None:
            cache[f"L{self.layer_idx}.resid_pre"] = x.detach()
        if hooks and f"L{self.layer_idx}.resid_pre" in hooks:
            x = hooks[f"L{self.layer_idx}.resid_pre"](x)

        x = x + self.drop(self.attn(self.ln1(x), cache=cache, hooks=hooks))
        if cache is not None:
            cache[f"L{self.layer_idx}.resid_mid"] = x.detach()
        if hooks and f"L{self.layer_idx}.resid_mid" in hooks:
            x = hooks[f"L{self.layer_idx}.resid_mid"](x)

        mlp_out = self.mlp(self.ln2(x))
        if hooks and f"L{self.layer_idx}.mlp_out" in hooks:
            mlp_out = hooks[f"L{self.layer_idx}.mlp_out"](mlp_out)
        if cache is not None:
            cache[f"L{self.layer_idx}.mlp_out"] = mlp_out.detach()

        x = x + self.drop(mlp_out)
        if hooks and f"L{self.layer_idx}.resid_post" in hooks:
            x = hooks[f"L{self.layer_idx}.resid_post"](x)
        if cache is not None:
            cache[f"L{self.layer_idx}.resid_post"] = x.detach()
        return x


class HookedTransformer(nn.Module):
    """A decoder-only Transformer whose internals are addressable by name."""

    def __init__(self, cfg: TransformerConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos_emb = nn.Embedding(cfg.seq_len, cfg.d_model)
        self.blocks = nn.ModuleList([HookedBlock(cfg, i) for i in range(cfg.n_layers)])
        self.ln_f = nn.LayerNorm(cfg.d_model, eps=cfg.norm_eps)
        self.unembed = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.unembed.weight = self.tok_emb.weight
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self,
        tokens: torch.Tensor,
        cache: dict[str, torch.Tensor] | None = None,
        hooks: dict[str, Hook] | None = None,
    ) -> torch.Tensor:
        B, T = tokens.shape
        if T > self.cfg.seq_len:
            raise ValueError(f"sequence length {T} exceeds configured seq_len {self.cfg.seq_len}")
        pos = torch.arange(T, device=tokens.device).unsqueeze(0)
        x = self.tok_emb(tokens)
        if not self.cfg.use_rope:
            x = x + self.pos_emb(pos)
        if cache is not None:
            cache["resid_embed"] = x.detach()
        for blk in self.blocks:
            x = blk(x, cache=cache, hooks=hooks)
        logits = self.unembed(self.ln_f(x))
        return logits

    # ------------------------------------------------------------------
    # convenience
    # ------------------------------------------------------------------
    @property
    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def head_count(self) -> int:
        return self.cfg.n_layers * self.cfg.n_heads

    def all_heads(self) -> list[tuple[int, int]]:
        return [(l, h) for l in range(self.cfg.n_layers) for h in range(self.cfg.n_heads)]
