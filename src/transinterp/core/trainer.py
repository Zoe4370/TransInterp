"""Training loop for the synthetic induction models.

Deliberately small and deterministic: the scientific object of study is the
*circuit*, not the benchmark score. A two-layer model that reaches ~100% on
variable-offset induction is enough to exhibit the diagnostic/causal mismatch,
and it trains in under a minute on a laptop CPU.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .model import HookedTransformer, TransformerConfig
from .tasks import Regime, generate_induction_batch


@dataclass
class TrainHistory:
    steps: list[int]
    loss: list[float]
    accuracy: list[float]

    def to_dict(self) -> dict:
        return {"steps": self.steps, "loss": self.loss, "accuracy": self.accuracy}


def train_induction_model(
    regime: Regime = "variable_offset",
    steps: int = 600,
    batch_size: int = 64,
    seq_len: int = 32,
    vocab_size: int = 64,
    n_layers: int = 2,
    n_heads: int = 4,
    d_model: int = 128,
    lr: float = 3e-3,
    weight_decay: float = 1e-2,
    seed: int = 42,
    device: str = "cpu",
    use_rope: bool = False,
    log_every: int = 50,
    return_history: bool = False,
) -> HookedTransformer | tuple[HookedTransformer, TrainHistory]:
    """Train a hooked transformer to perform in-context induction."""
    torch.manual_seed(seed)
    cfg = TransformerConfig(
        vocab_size=vocab_size,
        seq_len=seq_len,
        d_model=d_model,
        n_heads=n_heads,
        n_layers=n_layers,
        d_mlp=d_model * 2,
        use_rope=use_rope,
    )
    model = HookedTransformer(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=lr, total_steps=max(steps, 1), pct_start=0.1
    )

    hist = TrainHistory(steps=[], loss=[], accuracy=[])
    model.train()
    for step in range(steps):
        batch = generate_induction_batch(
            batch_size=batch_size,
            seq_len=seq_len,
            vocab_size=vocab_size,
            regime=regime,
            seed=seed + step + 1,
            device=device,
        )
        logits = model(batch.tokens)[:, -1, :]
        loss = F.cross_entropy(logits, batch.targets)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        if log_every and (step % log_every == 0 or step == steps - 1):
            with torch.no_grad():
                acc = (logits.argmax(-1) == batch.targets).float().mean().item()
            hist.steps.append(step)
            hist.loss.append(float(loss.item()))
            hist.accuracy.append(float(acc))

    model.eval()
    if return_history:
        return model, hist
    return model


@torch.no_grad()
def evaluate_accuracy(
    model: HookedTransformer,
    regime: Regime,
    n_batches: int = 4,
    batch_size: int = 128,
    seed: int = 12345,
    device: str = "cpu",
) -> float:
    """Held-out accuracy across several fresh batches."""
    model.eval()
    correct = 0
    total = 0
    for i in range(n_batches):
        batch = generate_induction_batch(
            batch_size=batch_size,
            seq_len=model.cfg.seq_len,
            vocab_size=model.cfg.vocab_size,
            regime=regime,
            seed=seed + i * 7919,
            device=device,
        )
        logits = model(batch.tokens)[:, -1, :]
        correct += int((logits.argmax(-1) == batch.targets).sum().item())
        total += int(batch.targets.numel())
    return correct / max(total, 1)
