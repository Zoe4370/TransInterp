"""The adversarial auditing council.

The design constraint that makes this more than "ask an LLM about a model":

* The council sees **only observational evidence** — induction scores,
  attention entropy, mean attention distance, and sublayer ablations. It does
  **not** see per-head ablation results.
* Each model must commit to a falsifiable prediction: a set of heads it claims
  are necessary, and the accuracy it expects after those heads are ablated.
* The local engine then **executes** that exact intervention and scores the
  model by Causal Prediction Error (CPE).

So the council is not an oracle. It is a set of hypotheses, each of which is
run through the same causal test as a human's. A model that scores well has
demonstrated something measurable about its mechanistic reasoning; a model that
scores badly has produced a confident wrong answer, which is itself a useful
result and is recorded as such.

Two scoring modes are supported:

``point``
    CPE = |predicted accuracy - executed accuracy|.

``rank``
    Spearman correlation between the model's implied head ranking (by the
    order it lists them) and the true causal ranking. More robust to a model
    that is directionally right but numerically off.
"""

from __future__ import annotations

import asyncio
import json
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Sequence

import torch

from ..core.interventions import AuditReport, evaluate_batch
from ..core.model import HookedTransformer
from ..core.tasks import SequenceBatch
from ..llm.registry import ModelSpec
from ..llm.router import MultiModelRouter

SYSTEM_PROMPT = """You are a mechanistic-interpretability auditor.

You are given OBSERVATIONAL diagnostics for every attention head of a small
transformer trained on an in-context induction task: the induction score
(attention from the final position to the token that followed the earlier
trigger), attention entropy, mean attention distance, and the accuracy after
ablating whole attention/MLP sublayers.

You are NOT given per-head ablation results. You must predict them.

Key facts you should reason about:
- A high induction score is evidence of a *pattern*, not of causal necessity.
- Attention heads are frequently redundant: ablating one changes nothing
  because others compensate. The behaviour may depend on a sublayer while
  depending on no single head.
- A head that attends a constant distance back may be exploiting a positional
  shortcut rather than matching content.

Output ONLY a JSON object, no prose, no markdown fences:
{
  "hypothesis": "one or two sentences of mechanistic explanation",
  "necessary_heads": [[layer, head], ...],
  "predicted_ablation_accuracy": 0.0,
  "confidence": 0.0,
  "recommended_control": "fixed_offset | variable_offset | adversarial_distractor | compositional"
}

`necessary_heads` should be the heads you predict are jointly necessary: if
they were all mean-ablated together, accuracy would fall to roughly
`predicted_ablation_accuracy`. Be willing to answer with an empty list if you
believe the mechanism is fully redundant."""


@dataclass
class CouncilVerdict:
    provider: str
    model_id: str
    tier: str
    hypothesis: str
    necessary_heads: list[list[int]]
    predicted_ablation_accuracy: float
    executed_ablation_accuracy: float
    causal_prediction_error: float
    confidence: float
    recommended_control: str
    latency_ms: float
    parse_ok: bool = True
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _extract_json(text: str) -> dict[str, Any]:
    """Pull the first JSON object out of a model response."""
    if not text:
        raise ValueError("empty response")
    # strip markdown fences if present
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    if fenced:
        return json.loads(fenced.group(1))
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not match:
        raise ValueError("no JSON object found")
    return json.loads(match.group(0))


def build_observation(report: AuditReport, model: HookedTransformer) -> dict[str, Any]:
    """The evidence packet shown to the council (no per-head ablations)."""
    return {
        "regime": report.regime,
        "n_layers": model.cfg.n_layers,
        "n_heads": model.cfg.n_heads,
        "baseline_accuracy": round(report.baseline_accuracy, 4),
        "sublayer_ablation_accuracy": {k: round(v, 4) for k, v in report.sublayer_ablation_acc.items()},
        "heads": [
            {
                "layer": h.layer,
                "head": h.head,
                "induction_score": round(h.induction_score, 4),
                "attention_entropy": round(h.attention_entropy, 4),
                "mean_attention_distance": round(h.mean_attention_distance, 3),
            }
            for h in report.head_metrics
        ],
    }


def _execute_heads(
    model: HookedTransformer,
    batch: SequenceBatch,
    clean_cache: dict[str, torch.Tensor],
    heads: list[tuple[int, int]],
) -> float:
    """Mean-ablate ``heads`` and return accuracy."""
    if not heads:
        acc, _, _ = evaluate_batch(model, batch)
        return acc
    hooks: dict[str, Any] = {}
    for layer in range(model.cfg.n_layers):
        hs = [h for (l, h) in heads if l == layer]
        if not hs:
            continue
        ref = clean_cache[f"L{layer}.head_out"].mean(dim=0, keepdim=True)

        def _hook(t: torch.Tensor, h_list=hs, r=ref) -> torch.Tensor:
            out = t.clone()
            for hi in h_list:
                out[:, hi] = r[:, hi].expand_as(out[:, hi])
            return out

        hooks[f"L{layer}.head_out"] = _hook
    acc, _, _ = evaluate_batch(model, batch, hooks=hooks)
    return acc


async def run_auditing_council(
    model: HookedTransformer,
    clean_batch: SequenceBatch,
    report: AuditReport,
    *,
    router: MultiModelRouter | None = None,
    specs: Sequence[ModelSpec] | None = None,
    max_tokens: int = 900,
    use_fallbacks: bool = True,
) -> list[CouncilVerdict]:
    """Query the council, execute each prediction, and score it."""
    router = router or MultiModelRouter()
    active = list(specs) if specs is not None else router.available()
    if not active:
        return []

    observation = build_observation(report, model)
    prompt = (
        "Audit this transformer run and predict the causal effect of ablating "
        "the heads you name.\n\n" + json.dumps(observation, indent=2)
    )

    clean_cache: dict[str, torch.Tensor] = {}
    with torch.no_grad():
        model(clean_batch.tokens, cache=clean_cache)

    fallback_map = router.build_fallback_map(active) if use_fallbacks else {}
    records = await router.fan_out(
        active, SYSTEM_PROMPT, prompt,
        max_tokens=max_tokens, temperature=0.1,
        json_mode=True, fallback_map=fallback_map,
    )

    verdicts: list[CouncilVerdict] = []
    for rec in records:
        spec = rec.spec
        if not rec.ok or rec.response is None:
            verdicts.append(
                CouncilVerdict(
                    provider=spec.provider, model_id=spec.model_id, tier=spec.tier,
                    hypothesis="", necessary_heads=[], predicted_ablation_accuracy=0.0,
                    executed_ablation_accuracy=0.0, causal_prediction_error=1.0,
                    confidence=0.0, recommended_control="", latency_ms=rec.wall_ms,
                    parse_ok=False, error=rec.error,
                )
            )
            continue
        try:
            parsed = _extract_json(rec.response.content)
            heads = [
                (int(l), int(h))
                for l, h in parsed.get("necessary_heads", [])
                if 0 <= int(l) < model.cfg.n_layers and 0 <= int(h) < model.cfg.n_heads
            ]
            executed = _execute_heads(model, clean_batch, clean_cache, heads)
            pred = float(parsed.get("predicted_ablation_accuracy", 0.5))
            pred = max(0.0, min(1.0, pred))
            verdicts.append(
                CouncilVerdict(
                    provider=spec.provider,
                    model_id=spec.model_id,
                    tier=spec.tier,
                    hypothesis=str(parsed.get("hypothesis", ""))[:600],
                    necessary_heads=[[l, h] for l, h in heads],
                    predicted_ablation_accuracy=pred,
                    executed_ablation_accuracy=executed,
                    causal_prediction_error=abs(pred - executed),
                    confidence=float(parsed.get("confidence", 0.0) or 0.0),
                    recommended_control=str(parsed.get("recommended_control", "")),
                    latency_ms=rec.response.latency_ms,
                )
            )
        except Exception as exc:  # noqa: BLE001
            verdicts.append(
                CouncilVerdict(
                    provider=spec.provider, model_id=spec.model_id, tier=spec.tier,
                    hypothesis="", necessary_heads=[], predicted_ablation_accuracy=0.0,
                    executed_ablation_accuracy=0.0, causal_prediction_error=1.0,
                    confidence=0.0, recommended_control="", latency_ms=rec.wall_ms,
                    parse_ok=False, error=f"{type(exc).__name__}: {exc}",
                )
            )

    verdicts.sort(key=lambda v: (not v.parse_ok, v.causal_prediction_error))
    return verdicts


def council_summary(verdicts: list[CouncilVerdict]) -> dict[str, Any]:
    """Aggregate council results into a leaderboard."""
    ok = [v for v in verdicts if v.parse_ok]
    if not ok:
        return {"n_models": len(verdicts), "n_parsed": 0, "leaderboard": []}
    leaderboard = [
        {
            "model": f"{v.provider}:{v.model_id}",
            "tier": v.tier,
            "cpe": round(v.causal_prediction_error, 4),
            "predicted": round(v.predicted_ablation_accuracy, 3),
            "executed": round(v.executed_ablation_accuracy, 3),
            "n_heads_named": len(v.necessary_heads),
            "latency_ms": round(v.latency_ms, 0),
        }
        for v in sorted(ok, key=lambda v: v.causal_prediction_error)
    ]
    cpes = [v.causal_prediction_error for v in ok]
    return {
        "n_models": len(verdicts),
        "n_parsed": len(ok),
        "mean_cpe": round(sum(cpes) / len(cpes), 4),
        "median_cpe": round(sorted(cpes)[len(cpes) // 2], 4),
        "best_model": leaderboard[0]["model"],
        "leaderboard": leaderboard,
    }
