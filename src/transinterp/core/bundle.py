"""Content-addressed experiment bundles with tolerance-aware replay.

A bundle is the deliverable. It contains the weights, the exact config, the
audit report, the environment provenance, and a SHA-256 digest over a
canonical JSON encoding of all of it. The bundle id is derived from that
digest, so two runs that produce the same science produce the same id.

Verification is deliberately split in two:

* **Identity** is cryptographic. Canonical JSON (sorted keys, no whitespace,
  UTF-8) is hashed; any byte change to the manifest or the weights fails.
* **Numerical replay** is tolerance-based. Floating-point reductions differ
  across CPU/GPU and across torch versions, so bitwise equality is the wrong
  test. Replay re-executes the audit from the stored spec and passes when
  every recorded metric is within ``atol``.

That split is the whole point: you can prove *what* was run without pretending
that *the numbers* are bit-identical on hardware you do not control.
"""

from __future__ import annotations

import hashlib
import json
import platform
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

from .interventions import run_full_causal_audit
from .model import HookedTransformer, TransformerConfig
from .tasks import Regime, corrupt_batch, generate_induction_batch

SCHEMA_VERSION = "transinterp-bundle-v2.1"


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _canonical_json(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class VerificationResult:
    bundle_id: str
    hash_valid: bool
    replay_passed: bool
    max_metric_drift: float
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "bundle_id": self.bundle_id,
            "hash_valid": self.hash_valid,
            "replay_passed": self.replay_passed,
            "max_metric_drift": self.max_metric_drift,
            **self.details,
        }


def _environment() -> dict[str, Any]:
    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "executable": sys.executable,
    }


def save_experiment_bundle(
    out_dir: Path,
    model: HookedTransformer,
    regime: Regime,
    seed: int,
    *,
    batch_size: int = 128,
    seq_len: int | None = None,
    fixed_offset: int = 10,
    council_findings: dict[str, Any] | None = None,
    extra: dict[str, Any] | None = None,
) -> Path:
    """Run the audit, write a content-addressed bundle, return its directory."""
    seq_len = seq_len or model.cfg.seq_len
    clean = generate_induction_batch(
        batch_size, seq_len=seq_len, vocab_size=model.cfg.vocab_size,
        regime=regime, fixed_offset=fixed_offset, seed=seed,
    )
    corrupt = corrupt_batch(clean, seed=seed + 9999, vocab_size=model.cfg.vocab_size)
    report = run_full_causal_audit(model, clean, corrupt)

    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_weights = out_dir / "_tmp_weights.pt"
    torch.save(model.state_dict(), tmp_weights)
    weights_sha = _sha256_file(tmp_weights)

    manifest_body: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "created_unix": int(time.time()),
        "environment": _environment(),
        "model_config": model.cfg.to_dict(),
        "experiment_spec": {
            "regime": regime,
            "seed": seed,
            "batch_size": batch_size,
            "seq_len": seq_len,
            "fixed_offset": fixed_offset,
        },
        "weights_sha256": weights_sha,
        "audit_report": report.to_dict(),
        "council_findings": council_findings or {},
        "extra": extra or {},
    }
    manifest_bytes = _canonical_json(manifest_body)
    bundle_id = _sha256_bytes(manifest_bytes)[:16]

    bundle_dir = out_dir / f"bundle_{bundle_id}"
    bundle_dir.mkdir(parents=True, exist_ok=True)
    tmp_weights.replace(bundle_dir / "weights.pt")
    (bundle_dir / "manifest.json").write_bytes(
        json.dumps(
            {
                "bundle_id": bundle_id,
                "manifest_sha256": _sha256_bytes(manifest_bytes),
                **manifest_body,
            },
            indent=2,
            sort_keys=True,
        ).encode("utf-8")
    )
    return bundle_dir


def verify_and_replay_bundle(
    bundle_dir: Path,
    atol: float = 1e-3,
    replay: bool = True,
) -> VerificationResult:
    """Verify a bundle's hashes and, optionally, re-execute its audit."""
    raw = json.loads((bundle_dir / "manifest.json").read_text(encoding="utf-8"))
    bundle_id = raw["bundle_id"]
    stored_manifest_sha = raw["manifest_sha256"]

    body = {k: v for k, v in raw.items() if k not in ("bundle_id", "manifest_sha256")}
    computed_manifest_sha = _sha256_bytes(_canonical_json(body))
    weights_sha = _sha256_file(bundle_dir / "weights.pt")
    hash_valid = (computed_manifest_sha == stored_manifest_sha) and (weights_sha == raw["weights_sha256"])

    if not replay:
        return VerificationResult(
            bundle_id, hash_valid, hash_valid, 0.0,
            {"mode": "hash-only", "manifest_sha256": computed_manifest_sha},
        )

    cfg = TransformerConfig(**raw["model_config"])
    model = HookedTransformer(cfg)
    model.load_state_dict(torch.load(bundle_dir / "weights.pt", map_location="cpu", weights_only=True))
    model.eval()

    spec = raw["experiment_spec"]
    clean = generate_induction_batch(
        spec["batch_size"], seq_len=spec["seq_len"], vocab_size=cfg.vocab_size,
        regime=spec["regime"], fixed_offset=spec["fixed_offset"], seed=spec["seed"],
    )
    corrupt = corrupt_batch(clean, seed=spec["seed"] + 9999, vocab_size=cfg.vocab_size)
    replayed = run_full_causal_audit(model, clean, corrupt, bootstrap=False).to_dict()
    recorded = raw["audit_report"]

    drifts = [
        abs(replayed["baseline_accuracy"] - recorded["baseline_accuracy"]),
        abs(replayed["mean_dcmi"] - recorded["mean_dcmi"]),
        abs(replayed["minimal_set_ablation_acc"] - recorded["minimal_set_ablation_acc"]),
    ]
    for m_rep, m_rec in zip(replayed["head_metrics"], recorded["head_metrics"]):
        drifts.append(abs(m_rep["induction_score"] - m_rec["induction_score"]))
        drifts.append(abs(m_rep["patch_recovery"] - m_rec["patch_recovery"]))
        drifts.append(abs(m_rep["ablation_acc_drop"] - m_rec["ablation_acc_drop"]))

    max_drift = max(drifts) if drifts else 0.0
    return VerificationResult(
        bundle_id=bundle_id,
        hash_valid=hash_valid,
        replay_passed=hash_valid and (max_drift <= atol),
        max_metric_drift=max_drift,
        details={
            "atol": atol,
            "replayed_dcmi": replayed["mean_dcmi"],
            "recorded_dcmi": recorded["mean_dcmi"],
            "n_heads_compared": len(replayed["head_metrics"]),
        },
    )


def load_bundle_manifest(bundle_dir: Path) -> dict[str, Any]:
    """Read a bundle manifest without verifying it."""
    return json.loads((bundle_dir / "manifest.json").read_text(encoding="utf-8"))
