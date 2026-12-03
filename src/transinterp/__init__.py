"""TransInterp v2.1 — verifiable causal interpretability with frontier-model auditing.

Quick start
-----------
>>> from transinterp import train_induction_model, run_full_causal_audit
>>> from transinterp import generate_induction_batch, corrupt_batch
>>> model = train_induction_model(regime="variable_offset", steps=600)
>>> clean = generate_induction_batch(128, regime="variable_offset", seed=5000)
>>> report = run_full_causal_audit(model, clean, corrupt_batch(clean, seed=9999))
>>> report.top_heads(1)[0].induction_score > 0.5
True
"""

from __future__ import annotations

__version__ = "2.1.0"

from .runtime import configure_threads

# Small transformers are memory-bandwidth bound; torch's default thread count
# is actively harmful. See transinterp.runtime for the measurements.
configure_threads()

from .core import (
    AuditReport,
    HeadMetrics,
    HookedTransformer,
    REGIMES,
    Regime,
    SequenceBatch,
    TransformerConfig,
    VerificationResult,
    corrupt_batch,
    evaluate_accuracy,
    evaluate_batch,
    generate_induction_batch,
    load_bundle_manifest,
    positional_shortcut_probe,
    run_full_causal_audit,
    save_experiment_bundle,
    train_induction_model,
    verify_and_replay_bundle,
)
from .llm import ModelRegistry, ModelSpec, MultiModelRouter

__all__ = [
    "AuditReport",
    "HeadMetrics",
    "HookedTransformer",
    "ModelRegistry",
    "ModelSpec",
    "MultiModelRouter",
    "REGIMES",
    "Regime",
    "SequenceBatch",
    "TransformerConfig",
    "VerificationResult",
    "__version__",
    "corrupt_batch",
    "evaluate_accuracy",
    "evaluate_batch",
    "generate_induction_batch",
    "load_bundle_manifest",
    "positional_shortcut_probe",
    "run_full_causal_audit",
    "save_experiment_bundle",
    "train_induction_model",
    "verify_and_replay_bundle",
]
