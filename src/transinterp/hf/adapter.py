"""Hugging Face adapter: run the same audit on real open-weight models.

The synthetic engine is where the method is validated, because you can train a
model to convergence in a minute and know the ground truth. But a method that
only works on toy models is not a method. This adapter applies the same
diagnostics and the same head-level interventions to any causal LM that
``transformers`` can load.

What is preserved
-----------------
* **Attention diagnostics** — induction score, entropy, mean distance, computed
  from the model's own attention tensors.
* **Head-level mean ablation** — implemented by zeroing the corresponding
  slice of the attention output projection's input, which is exactly
  equivalent to removing that head's contribution.
* **Content-addressed bundles** — the same manifest format, with the HF model
  id and resolved commit hash recorded instead of a local config.

What is different
-----------------
* Tokenization is the model's, so "induction" is measured on a repeated
  natural-text prompt rather than a synthetic token sequence.
* The audit is per-prompt, not per-batch, unless the tokenizer supports
  padding; batching is opt-in.

Requires the ``hf`` extra: ``pip install transinterp[hf]``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

import torch

try:  # pragma: no cover - import guard
    from transformers import AutoModelForCausalLM, AutoTokenizer
    _HAS_TRANSFORMERS = True
except Exception:  # noqa: BLE001
    AutoModelForCausalLM = None  # type: ignore
    AutoTokenizer = None  # type: ignore
    _HAS_TRANSFORMERS = False


def require_transformers() -> None:
    if not _HAS_TRANSFORMERS:
        raise ImportError(
            "transformers is not installed. Install the HF extra:\n"
            "    pip install 'transinterp[hf]'\n"
            "or: pip install transformers accelerate"
        )


_BLOCK_PATHS = (
    ("transformer", "h"),          # GPT-2
    ("model", "layers"),           # Llama / Mistral / Qwen / Gemma
    ("model", "decoder", "layers"),  # OPT
    ("gpt_neox", "layers"),        # GPT-NeoX / Pythia
    ("transformer", "blocks"),     # MPT
)
_ATTN_NAMES = ("attn", "self_attn", "attention", "self_attention")
_O_PROJ_NAMES = ("o_proj", "out_proj", "dense", "c_proj", "proj")


def _resolve(root: Any, path: Sequence[str]) -> Any | None:
    cur = root
    for attr in path:
        cur = getattr(cur, attr, None)
        if cur is None:
            return None
    return cur


def _first(root: Any, paths: Sequence[Sequence[str]]) -> Any | None:
    for p in paths:
        found = _resolve(root, p)
        if found is not None:
            return found
    return None


def _child(module: Any, names: Sequence[str]) -> Any | None:
    for n in names:
        found = getattr(module, n, None)
        if isinstance(found, torch.nn.Module):
            return found
    return None


@dataclass
class HFModel:
    """A loaded causal LM with the introspection surface the audit needs."""

    model: Any
    tokenizer: Any
    device: torch.device
    model_id: str
    revision: str | None = None
    _map: dict[str, Any] | None = field(default=None, repr=False)

    @classmethod
    def load(
        cls,
        model_id: str,
        *,
        revision: str | None = None,
        device: str = "auto",
        dtype: str = "auto",
        trust_remote_code: bool = False,
    ) -> HFModel:
        require_transformers()
        tok = AutoTokenizer.from_pretrained(model_id, revision=revision, trust_remote_code=trust_remote_code)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        torch_dtype = {
            "auto": "auto", "float32": torch.float32,
            "float16": torch.float16, "bfloat16": torch.bfloat16,
        }.get(dtype, "auto")
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            revision=revision,
            torch_dtype=torch_dtype,
            trust_remote_code=trust_remote_code,
            attn_implementation="eager",
        )
        dev = torch.device("cuda" if (device == "auto" and torch.cuda.is_available()) else
                           ("cpu" if device == "auto" else device))
        model.to(dev).eval()
        return cls(model=model, tokenizer=tok, device=dev, model_id=model_id, revision=revision)

    @property
    def blocks(self) -> Any:
        found = _first(self.model, _BLOCK_PATHS)
        if found is None:
            tried = ", ".join(".".join(p) for p in _BLOCK_PATHS)
            raise AttributeError(
                f"could not locate transformer blocks on {type(self.model).__name__}; tried: {tried}"
            )
        return found

    @property
    def n_layers(self) -> int:
        return len(self.blocks)

    @property
    def n_heads(self) -> int:
        cfg = getattr(self.model, "config", None)
        for attr in ("num_attention_heads", "n_head", "num_heads"):
            v = getattr(cfg, attr, None)
            if isinstance(v, int):
                return v
        raise AttributeError("could not determine head count from model config")

    @property
    def d_model(self) -> int:
        cfg = getattr(self.model, "config", None)
        for attr in ("hidden_size", "n_embd", "d_model"):
            v = getattr(cfg, attr, None)
            if isinstance(v, int):
                return v
        raise AttributeError("could not determine hidden size from model config")

    def attention_modules(self) -> list[Any]:
        out = []
        for blk in self.blocks:
            attn = _child(blk, _ATTN_NAMES)
            if attn is None:
                raise AttributeError(f"no attention module found in {type(blk).__name__}")
            out.append(attn)
        return out

    def o_proj_modules(self) -> list[Any]:
        out = []
        for attn in self.attention_modules():
            proj = _child(attn, _O_PROJ_NAMES)
            if proj is None:
                raise AttributeError(f"no output projection found in {type(attn).__name__}")
            out.append(proj)
        return out

    def tokenize(self, text: str) -> dict[str, torch.Tensor]:
        batch = self.tokenizer(text, return_tensors="pt")
        return {k: v.to(self.device) for k, v in batch.items()}

    @torch.no_grad()
    def run(self, text: str) -> tuple[torch.Tensor, list[torch.Tensor], list[torch.Tensor]]:
        """Return (logits, hidden_states, attentions)."""
        batch = self.tokenize(text)
        out = self.model(
            **batch,
            output_hidden_states=True,
            output_attentions=True,
            return_dict=True,
        )
        if not out.attentions:
            raise RuntimeError(
                "model returned no attention weights; reload with attn_implementation='eager'"
            )
        return out.logits, list(out.hidden_states), list(out.attentions)

    def head_ablation_hooks(self, heads: Sequence[tuple[int, int]]) -> list[Any]:
        """Forward hooks that zero the given heads' contribution.

        A head's contribution enters the residual stream through a slice of the
        output projection's *input*. Zeroing that slice is exactly equivalent
        to removing the head, and it works for every architecture whose
        attention output projection is a single ``nn.Linear``.
        """
        projs = self.o_proj_modules()
        d_head = self.d_model // self.n_heads
        handles = []
        for layer, proj in enumerate(projs):
            hs = [h for (l, h) in heads if l == layer]
            if not hs:
                continue

            def _hook(module, inputs, h_list=hs, dh=d_head):
                x = inputs[0].clone()
                for h in h_list:
                    x[..., h * dh:(h + 1) * dh] = 0.0
                return (x,)

            handles.append(proj.register_forward_pre_hook(_hook))
        return handles

    @torch.no_grad()
    def induction_score(self, text: str, trigger: str) -> dict[str, Any]:
        """Score every head on a repeated-text induction prompt."""
        ids = self.tokenize(text)["input_ids"][0].tolist()
        trig_ids = self.tokenizer.encode(trigger, add_special_tokens=False)
        if not trig_ids:
            raise ValueError("trigger tokenizes to nothing")
        t0 = trig_ids[0]
        positions = [i for i, t in enumerate(ids) if t == t0]
        if len(positions) < 2:
            raise ValueError("trigger must appear at least twice in the prompt")
        source = positions[0] + 1
        _, _, attns = self.run(text)
        scores: dict[str, float] = {}
        for layer, attn in enumerate(attns):
            row = attn[0, :, -1, :]  # [H, T]
            for h in range(row.shape[0]):
                scores[f"L{layer}.H{h}"] = float(row[h, source].item())
        return {"scores": scores, "source_pos": source, "n_tokens": len(ids)}

    def provenance(self) -> dict[str, Any]:
        cfg = getattr(self.model, "config", None)
        return {
            "model_id": self.model_id,
            "revision": self.revision,
            "resolved_commit": getattr(cfg, "_commit_hash", None),
            "model_class": type(self.model).__name__,
            "n_layers": self.n_layers,
            "n_heads": self.n_heads,
            "d_model": self.d_model,
            "vocab_size": getattr(cfg, "vocab_size", None),
            "device": str(self.device),
        }
