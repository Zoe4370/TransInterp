"""Core causal-interpretability engine."""

from .bundle import (
    VerificationResult,
    load_bundle_manifest,
    save_experiment_bundle,
    verify_and_replay_bundle,
)
from .interventions import (
    AuditReport,
    HeadMetrics,
    evaluate_batch,
    positional_shortcut_probe,
    run_full_causal_audit,
)
from .model import HookedTransformer, TransformerConfig
from .tasks import REGIMES, Regime, SequenceBatch, corrupt_batch, generate_induction_batch
from .trainer import TrainHistory, evaluate_accuracy, train_induction_model

__all__ = [
    "AuditReport",
    "HeadMetrics",
    "HookedTransformer",
    "REGIMES",
    "Regime",
    "SequenceBatch",
    "TrainHistory",
    "TransformerConfig",
    "VerificationResult",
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
