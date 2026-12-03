"""Causal audit engine: diagnostics, interventions, and the DCMI.

Everything in this module is *executed*. A diagnostic score is computed from
attention patterns; a causal score is computed by actually running the model
with a component removed or restored. The gap between the two is the object of
study, and it is reported per head rather than averaged away.

Definitions
-----------
induction_score(l, h)
    Mean attention weight from the final query position to the ground-truth
    ``source_pos`` (the token that followed the earlier trigger). This is the
    standard observational diagnostic.

ablation_drop(l, h)
    Accuracy lost when head ``(l, h)``'s output is replaced by its batch mean
    (mean ablation, which is less destructive than zeroing and therefore a
    fairer necessity test).

patch_recovery(l, h)
    Fraction of the clean-vs-corrupt accuracy gap recovered when head
    ``(l, h)``'s clean output is spliced into a corrupted run. This is a
    sufficiency test.

DCMI(l, h)
    ``|normalised induction score - max(ablation_drop, patch_recovery)|``.
    High DCMI means the diagnostic and the causal evidence disagree.

minimal_sufficient_set
    Greedy search for the smallest head set whose joint mean-ablation drops
    accuracy below a threshold. Its size is the redundancy factor: how many
    heads must be removed before the behaviour actually breaks.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Callable

import torch
import torch.nn.functional as F

from .model import HookedTransformer
from .tasks import SequenceBatch

Hook = Callable[[torch.Tensor], torch.Tensor]


# ----------------------------------------------------------------------
# data classes
# ----------------------------------------------------------------------
@dataclass
class HeadMetrics:
    layer: int
    head: int
    induction_score: float
    attention_entropy: float
    mean_attention_distance: float
    ablation_acc_drop: float
    ablation_kl: float
    patch_recovery: float
    dcmi: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class AuditReport:
    regime: str
    baseline_accuracy: float
    baseline_loss: float
    corrupt_accuracy: float
    sublayer_ablation_acc: dict[str, float]
    minimal_sufficient_head_set: list[tuple[int, int]]
    minimal_set_ablation_acc: float
    redundancy_factor: float
    mean_dcmi: float
    max_dcmi: float
    head_metrics: list[HeadMetrics] = field(default_factory=list)
    baseline_ci: tuple[float, float] = (0.0, 0.0)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["minimal_sufficient_head_set"] = [list(x) for x in self.minimal_sufficient_head_set]
        d["baseline_ci"] = list(self.baseline_ci)
        return d

    def top_heads(self, k: int = 3) -> list[HeadMetrics]:
        return sorted(self.head_metrics, key=lambda m: m.induction_score, reverse=True)[:k]

    def most_causal_heads(self, k: int = 3) -> list[HeadMetrics]:
        return sorted(
            self.head_metrics,
            key=lambda m: max(m.ablation_acc_drop, m.patch_recovery),
            reverse=True,
        )[:k]


# ----------------------------------------------------------------------
# evaluation helpers
# ----------------------------------------------------------------------
@torch.no_grad()
def evaluate_batch(
    model: HookedTransformer,
    batch: SequenceBatch,
    hooks: dict[str, Hook] | None = None,
) -> tuple[float, float, torch.Tensor]:
    """Return (accuracy, loss, final-position logits) for a batch."""
    logits = model(batch.tokens, hooks=hooks)[:, -1, :]
    loss = F.cross_entropy(logits, batch.targets).item()
    acc = (logits.argmax(dim=-1) == batch.targets).float().mean().item()
    return acc, loss, logits


@torch.no_grad()
def bootstrap_accuracy_ci(
    model: HookedTransformer,
    batch: SequenceBatch,
    n_boot: int = 500,
    seed: int = 0,
) -> tuple[float, float]:
    """Percentile bootstrap CI for accuracy over the batch dimension."""
    logits = model(batch.tokens)[:, -1, :]
    correct = (logits.argmax(-1) == batch.targets).float().cpu()
    n = correct.numel()
    if n == 0:
        return (0.0, 0.0)
    g = torch.Generator().manual_seed(seed)
    means = []
    for _ in range(n_boot):
        idx = torch.randint(0, n, (n,), generator=g)
        means.append(float(correct[idx].mean().item()))
    means.sort()
    lo = means[int(0.025 * len(means))]
    hi = means[int(0.975 * len(means)) - 1]
    return (lo, hi)


@torch.no_grad()
def compute_attention_diagnostics(
    cache: dict[str, torch.Tensor],
    batch: SequenceBatch,
    n_layers: int,
    n_heads: int,
) -> tuple[dict[tuple[int, int], float], dict[tuple[int, int], float], dict[tuple[int, int], float]]:
    """Induction score, attention entropy, and mean attention distance per head."""
    scores: dict[tuple[int, int], float] = {}
    entropies: dict[tuple[int, int], float] = {}
    distances: dict[tuple[int, int], float] = {}
    B, T = batch.tokens.shape
    b_idx = torch.arange(B, device=batch.tokens.device)
    positions = torch.arange(T, device=batch.tokens.device, dtype=torch.float32)

    # Read attention at the *query* position, not blindly at the last token.
    # The query is where the model must produce the answer; using -1 would
    # measure the wrong row whenever the query is not the final token.
    q = batch.query_pos
    for layer in range(n_layers):
        attn = cache[f"L{layer}.attn_pattern"]  # [B, H, T, T]
        query_row = attn[b_idx, :, q, :]        # [B, H, T]
        eps = 1e-9
        ent = -(query_row * (query_row + eps).log()).sum(dim=-1).mean(dim=0)  # [H]
        dist = (q[:, None].float() - positions[None, :]).abs()  # [B, T]
        mean_dist = (query_row * dist[:, None, :]).sum(-1).mean(0)  # [H]
        for head in range(n_heads):
            # The answer token lives at source_pos + 1 (source_pos is the
            # matching trigger position; the token that followed it is the
            # label). A head that has learned induction attends to the answer
            # token itself, so that is what the diagnostic must measure.
            ind = query_row[b_idx, head, batch.source_pos + 1].mean().item()
            scores[(layer, head)] = float(ind)
            entropies[(layer, head)] = float(ent[head].item())
            distances[(layer, head)] = float(mean_dist[head].item())
    return scores, entropies, distances


# ----------------------------------------------------------------------
# hook factories
# ----------------------------------------------------------------------
def _mean_ablate_heads(
    cache: dict[str, torch.Tensor], heads: list[tuple[int, int]], n_layers: int
) -> dict[str, Hook]:
    """Hooks that replace the given heads' outputs with their batch mean."""
    hooks: dict[str, Hook] = {}
    for layer in range(n_layers):
        hs = [h for (l, h) in heads if l == layer]
        if not hs:
            continue
        ref = cache[f"L{layer}.head_out"].mean(dim=0, keepdim=True)

        def _hook(t: torch.Tensor, h_list=hs, r=ref) -> torch.Tensor:
            out = t.clone()
            for hi in h_list:
                out[:, hi] = r[:, hi].expand_as(out[:, hi])
            return out

        hooks[f"L{layer}.head_out"] = _hook
    return hooks


def _zero_ablate_heads(heads: list[tuple[int, int]], n_layers: int) -> dict[str, Hook]:
    hooks: dict[str, Hook] = {}
    for layer in range(n_layers):
        hs = [h for (l, h) in heads if l == layer]
        if not hs:
            continue

        def _hook(t: torch.Tensor, h_list=hs) -> torch.Tensor:
            out = t.clone()
            for hi in h_list:
                out[:, hi] = 0.0
            return out

        hooks[f"L{layer}.head_out"] = _hook
    return hooks


def _patch_heads(
    clean_cache: dict[str, torch.Tensor], heads: list[tuple[int, int]], n_layers: int
) -> dict[str, Hook]:
    """Hooks that splice clean head outputs into a corrupted run."""
    hooks: dict[str, Hook] = {}
    for layer in range(n_layers):
        hs = [h for (l, h) in heads if l == layer]
        if not hs:
            continue
        src = clean_cache[f"L{layer}.head_out"]

        def _hook(t: torch.Tensor, h_list=hs, s=src) -> torch.Tensor:
            out = t.clone()
            for hi in h_list:
                out[:, hi] = s[:, hi]
            return out

        hooks[f"L{layer}.head_out"] = _hook
    return hooks


# ----------------------------------------------------------------------
# the audit
# ----------------------------------------------------------------------
@torch.no_grad()
def run_full_causal_audit(
    model: HookedTransformer,
    clean_batch: SequenceBatch,
    corrupt_batch: SequenceBatch,
    *,
    redundancy_threshold: float = 0.25,
    max_set_size: int | None = None,
    bootstrap: bool = True,
) -> AuditReport:
    """Run the complete diagnostic + causal audit for one model/regime pair."""
    model.eval()
    n_layers, n_heads = model.cfg.n_layers, model.cfg.n_heads

    clean_cache: dict[str, torch.Tensor] = {}
    corrupt_cache: dict[str, torch.Tensor] = {}
    clean_logits = model(clean_batch.tokens, cache=clean_cache)[:, -1, :]
    clean_probs = F.softmax(clean_logits, dim=-1)
    base_acc = (clean_logits.argmax(-1) == clean_batch.targets).float().mean().item()
    base_loss = F.cross_entropy(clean_logits, clean_batch.targets).item()

    corrupt_logits = model(corrupt_batch.tokens, cache=corrupt_cache)[:, -1, :]
    corrupt_acc = (corrupt_logits.argmax(-1) == clean_batch.targets).float().mean().item()

    ind, ent, dist = compute_attention_diagnostics(clean_cache, clean_batch, n_layers, n_heads)

    # --- sublayer ablations -------------------------------------------
    sublayer_acc: dict[str, float] = {}
    for layer in range(n_layers):
        mean_attn = clean_cache[f"L{layer}.attn_out"].mean(dim=0, keepdim=True)
        acc_a, _, _ = evaluate_batch(
            model, clean_batch,
            hooks={f"L{layer}.attn_out": lambda t, m=mean_attn: m.expand_as(t)},
        )
        sublayer_acc[f"L{layer}.attn_out"] = acc_a

        mean_mlp = clean_cache[f"L{layer}.mlp_out"].mean(dim=0, keepdim=True)
        acc_m, _, _ = evaluate_batch(
            model, clean_batch,
            hooks={f"L{layer}.mlp_out": lambda t, m=mean_mlp: m.expand_as(t)},
        )
        sublayer_acc[f"L{layer}.mlp_out"] = acc_m

    # --- per-head metrics ---------------------------------------------
    head_metrics: list[HeadMetrics] = []
    max_ind = max(max(ind.values()), 1e-6)

    for layer in range(n_layers):
        for head in range(n_heads):
            ab_acc, _, ab_logits = evaluate_batch(
                model, clean_batch, hooks=_mean_ablate_heads(clean_cache, [(layer, head)], n_layers)
            )
            ab_log_probs = F.log_softmax(ab_logits, dim=-1)
            kl = F.kl_div(ab_log_probs, clean_probs, reduction="batchmean").item()
            acc_drop = max(0.0, base_acc - ab_acc)

            patched_logits = model(
                corrupt_batch.tokens,
                hooks=_patch_heads(clean_cache, [(layer, head)], n_layers),
            )[:, -1, :]
            patched_acc = (patched_logits.argmax(-1) == clean_batch.targets).float().mean().item()
            denom = max(base_acc - corrupt_acc, 1e-6)
            recovery = max(0.0, min(1.0, (patched_acc - corrupt_acc) / denom))

            norm_diag = ind[(layer, head)] / max_ind
            causal = max(acc_drop, recovery)
            head_metrics.append(
                HeadMetrics(
                    layer=layer,
                    head=head,
                    induction_score=ind[(layer, head)],
                    attention_entropy=ent[(layer, head)],
                    mean_attention_distance=dist[(layer, head)],
                    ablation_acc_drop=acc_drop,
                    ablation_kl=kl,
                    patch_recovery=recovery,
                    dcmi=abs(norm_diag - causal),
                )
            )

    # --- greedy minimal sufficient set --------------------------------
    remaining = [(l, h) for l in range(n_layers) for h in range(n_heads)]
    ablate_set: list[tuple[int, int]] = []
    cur_acc = base_acc
    limit = max_set_size or len(remaining)

    while remaining and cur_acc > redundancy_threshold and len(ablate_set) < limit:
        best_cand = None
        best_acc = cur_acc
        for cand in remaining:
            trial = ablate_set + [cand]
            trial_acc, _, _ = evaluate_batch(
                model, clean_batch, hooks=_mean_ablate_heads(clean_cache, trial, n_layers)
            )
            if trial_acc <= best_acc:
                best_acc = trial_acc
                best_cand = cand
        if best_cand is None:
            break
        ablate_set.append(best_cand)
        remaining.remove(best_cand)
        cur_acc = best_acc

    single_max_drop = max((m.ablation_acc_drop for m in head_metrics), default=0.0)
    redundancy = float(len(ablate_set)) if single_max_drop < 0.1 and cur_acc < 0.5 else 1.0
    mean_dcmi = sum(m.dcmi for m in head_metrics) / max(len(head_metrics), 1)
    max_dcmi = max((m.dcmi for m in head_metrics), default=0.0)
    ci = bootstrap_accuracy_ci(model, clean_batch) if bootstrap else (base_acc, base_acc)

    return AuditReport(
        regime=clean_batch.regime,
        baseline_accuracy=base_acc,
        baseline_loss=base_loss,
        corrupt_accuracy=corrupt_acc,
        sublayer_ablation_acc=sublayer_acc,
        minimal_sufficient_head_set=ablate_set,
        minimal_set_ablation_acc=cur_acc,
        redundancy_factor=redundancy,
        mean_dcmi=mean_dcmi,
        max_dcmi=max_dcmi,
        head_metrics=head_metrics,
        baseline_ci=ci,
    )


@torch.no_grad()
def positional_shortcut_probe(
    model: HookedTransformer,
    batch: SequenceBatch,
    n_layers: int | None = None,
) -> dict[str, Any]:
    """Quantify how positional each head's final-position attention is.

    Returns, per head, the weighted mean and standard deviation of the
    *distance* to the attended token. A head that solves fixed-offset induction
    by attending a constant distance back shows a small std at that distance; a
    content head does not.
    """
    n_layers = n_layers or model.cfg.n_layers
    cache: dict[str, torch.Tensor] = {}
    model(batch.tokens, cache=cache)
    T = batch.tokens.shape[1]
    positions = torch.arange(T, dtype=torch.float32)
    q = batch.query_pos
    dist = (q[:, None].float() - positions[None, :]).abs().mean(0)  # [T]
    out: dict[str, Any] = {}
    for layer in range(n_layers):
        b_idx = torch.arange(batch.tokens.shape[0])
        attn = cache[f"L{layer}.attn_pattern"][b_idx, :, q, :].mean(0)  # [H, T]
        for head in range(model.cfg.n_heads):
            w = attn[head]
            mu = float((w * dist).sum().item())
            var = float((w * (dist - mu) ** 2).sum().item())
            out[f"L{layer}.H{head}"] = {"mean_distance": mu, "std_distance": var ** 0.5}
    return out
