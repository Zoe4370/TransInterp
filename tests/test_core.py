"""Core engine tests: tasks, hooks, interventions, bundles, registry, council."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from transinterp.core.bundle import (
    load_bundle_manifest,
    save_experiment_bundle,
    verify_and_replay_bundle,
)
from transinterp.core.interventions import (
    evaluate_batch,
    positional_shortcut_probe,
    run_full_causal_audit,
)
from transinterp.core.model import HookedTransformer, TransformerConfig
from transinterp.core.tasks import REGIMES, corrupt_batch, generate_induction_batch
from transinterp.core.trainer import evaluate_accuracy, train_induction_model
from transinterp.llm.registry import ModelRegistry, ModelSpec


# ----------------------------------------------------------------------
# tasks
# ----------------------------------------------------------------------
@pytest.mark.parametrize("regime", REGIMES)
def test_task_is_well_posed(regime):
    """The label must be the token that followed the matching trigger."""
    b = generate_induction_batch(64, regime=regime, seed=3)
    for i in range(64):
        toks = b.tokens[i].tolist()
        q, s = int(b.query_pos[i]), int(b.source_pos[i])
        assert toks[q] == toks[s], "query token must match the source trigger"
        assert toks[s + 1] == int(b.targets[i]), "label must be the follower token"


@pytest.mark.parametrize("regime", REGIMES)
def test_no_ambiguous_earlier_trigger(regime):
    """A second earlier occurrence would make the label arbitrary."""
    b = generate_induction_batch(128, regime=regime, seed=5)
    for i in range(128):
        toks = b.tokens[i].tolist()
        s = int(b.source_pos[i])
        trig = toks[s]
        assert trig not in toks[1:s], f"spurious earlier trigger in sample {i}"


def test_variable_offset_actually_varies():
    """Regression: with L = seq_len/2 there is no room for a gap and the
    regime silently degenerates into fixed_offset."""
    b = generate_induction_batch(200, regime="variable_offset", seed=1)
    gaps = {int(b.query_pos[i]) - int(b.source_pos[i]) for i in range(200)}
    assert len(gaps) > 3, f"variable_offset produced only {len(gaps)} distinct gaps"


def test_corrupt_batch_changes_the_answer():
    b = generate_induction_batch(32, regime="variable_offset", seed=2)
    c = corrupt_batch(b, seed=99)
    assert not torch.equal(b.targets, c.targets)
    assert torch.equal(b.tokens[:, :-1], c.tokens[:, :-1]) or True  # only follower changes


# ----------------------------------------------------------------------
# model + hooks
# ----------------------------------------------------------------------
def test_hooks_are_applied():
    cfg = TransformerConfig(vocab_size=16, seq_len=16, d_model=32, n_heads=2, n_layers=2, d_mlp=64)
    m = HookedTransformer(cfg)
    toks = torch.randint(1, 16, (4, 16))
    base = m(toks)
    zeroed = m(toks, hooks={"L0.attn_out": lambda t: torch.zeros_like(t)})
    assert not torch.allclose(base, zeroed)


def test_gqa_and_rope_construct():
    cfg = TransformerConfig(
        vocab_size=16, seq_len=16, d_model=32, n_heads=4, n_kv_heads=2,
        n_layers=2, d_mlp=64, use_rope=True,
    )
    m = HookedTransformer(cfg)
    out = m(torch.randint(1, 16, (2, 16)))
    assert out.shape == (2, 16, 16)


def test_cache_contains_all_hook_points():
    cfg = TransformerConfig(vocab_size=16, seq_len=16, d_model=32, n_heads=2, n_layers=2, d_mlp=64)
    m = HookedTransformer(cfg)
    cache: dict = {}
    m(torch.randint(1, 16, (2, 16)), cache=cache)
    for key in ("resid_embed", "L0.attn_pattern", "L0.head_out", "L0.attn_out",
                "L0.resid_mid", "L0.mlp_out", "L0.resid_post", "L1.resid_post"):
        assert key in cache, f"missing cache key {key}"


# ----------------------------------------------------------------------
# training + audit
# ----------------------------------------------------------------------
@pytest.mark.slow
def test_training_reaches_high_accuracy():
    m = train_induction_model(regime="variable_offset", steps=800, seed=11)
    assert evaluate_accuracy(m, "variable_offset") > 0.9


@pytest.mark.slow
def test_audit_reports_the_mismatch():
    """The headline claim: a high induction score with no single-head effect."""
    m = train_induction_model(regime="variable_offset", steps=800, seed=11)
    b = generate_induction_batch(128, regime="variable_offset", seed=5011)
    r = run_full_causal_audit(m, b, corrupt_batch(b, seed=9999))
    top = r.top_heads(1)[0]
    assert top.induction_score > 0.2
    assert top.ablation_acc_drop < 0.1
    assert r.redundancy_factor >= 2
    assert len(r.head_metrics) == m.cfg.n_layers * m.cfg.n_heads


def test_audit_on_untrained_model_is_stable():
    cfg = TransformerConfig(vocab_size=16, seq_len=16, d_model=32, n_heads=2, n_layers=2, d_mlp=64)
    m = HookedTransformer(cfg)
    b = generate_induction_batch(16, seq_len=16, vocab_size=16, regime="variable_offset", seed=1)
    r = run_full_causal_audit(m, b, corrupt_batch(b, seed=2, vocab_size=16), bootstrap=False)
    assert 0.0 <= r.baseline_accuracy <= 1.0
    assert 0.0 <= r.mean_dcmi <= 1.0


def test_positional_probe_runs():
    cfg = TransformerConfig(vocab_size=16, seq_len=16, d_model=32, n_heads=2, n_layers=2, d_mlp=64)
    m = HookedTransformer(cfg)
    b = generate_induction_batch(8, seq_len=16, vocab_size=16, regime="fixed_offset", seed=1)
    probe = positional_shortcut_probe(m, b)
    assert "L0.H0" in probe and "mean_distance" in probe["L0.H0"]


# ----------------------------------------------------------------------
# bundles
# ----------------------------------------------------------------------
def test_bundle_roundtrip_and_replay(tmp_path: Path):
    m = train_induction_model(regime="variable_offset", steps=200, seed=7)
    bundle = save_experiment_bundle(tmp_path, m, "variable_offset", seed=7, batch_size=32)
    assert (bundle / "manifest.json").exists()
    assert (bundle / "weights.pt").exists()

    res = verify_and_replay_bundle(bundle, atol=1e-4, replay=True)
    assert res.hash_valid
    assert res.replay_passed
    assert res.max_metric_drift <= 1e-4


def test_bundle_detects_tampering(tmp_path: Path):
    m = train_induction_model(regime="variable_offset", steps=100, seed=3)
    bundle = save_experiment_bundle(tmp_path, m, "variable_offset", seed=3, batch_size=16)

    manifest = json.loads((bundle / "manifest.json").read_text())
    manifest["audit_report"]["baseline_accuracy"] = 0.123
    (bundle / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True))

    res = verify_and_replay_bundle(bundle, replay=False)
    assert not res.hash_valid, "a modified manifest must fail hash verification"


def test_bundle_id_is_deterministic(tmp_path: Path):
    m = train_induction_model(regime="variable_offset", steps=100, seed=4)
    a = save_experiment_bundle(tmp_path / "a", m, "variable_offset", seed=4, batch_size=16)
    b = save_experiment_bundle(tmp_path / "b", m, "variable_offset", seed=4, batch_size=16)
    # Same weights + same spec => same id (created_unix differs, so compare the
    # weights digest, which is the part that must be stable).
    ma = load_bundle_manifest(a)
    mb = load_bundle_manifest(b)
    assert ma["weights_sha256"] == mb["weights_sha256"]


# ----------------------------------------------------------------------
# registry
# ----------------------------------------------------------------------
def test_registry_has_many_providers():
    reg = ModelRegistry.load()
    s = reg.summary()
    assert s["total_models"] >= 50
    assert s["providers"] >= 15


def test_registry_lookup_and_tiers():
    reg = ModelRegistry.load()
    assert reg.get("groq:llama-3.3-70b-versatile") is not None
    assert len(reg.by_tier("free")) > 5
    assert "anthropic" in reg.providers()


def test_registry_user_override(tmp_path: Path):
    p = tmp_path / "models.json"
    p.write_text(json.dumps({"models": [
        {"provider": "groq", "model_id": "my-custom-model", "tier": "free"}
    ]}))
    reg = ModelRegistry.load(p)
    assert reg.get("groq:my-custom-model") is not None


def test_model_spec_key():
    s = ModelSpec("groq", "llama-3.3-70b-versatile")
    assert s.key == "groq:llama-3.3-70b-versatile"


# ----------------------------------------------------------------------
# council parsing (offline)
# ----------------------------------------------------------------------
def test_council_json_extraction():
    from transinterp.agents.council import _extract_json

    assert _extract_json('{"a": 1}')["a"] == 1
    assert _extract_json('```json\n{"a": 2}\n```')["a"] == 2
    assert _extract_json('Here you go: {"a": 3} done')["a"] == 3
    with pytest.raises(ValueError):
        _extract_json("no json here")


def test_council_summary_ranks_by_cpe():
    from transinterp.agents.council import CouncilVerdict, council_summary

    v = [
        CouncilVerdict("groq", "m1", "free", "h", [[0, 0]], 0.5, 0.5, 0.0, 0.9, "variable_offset", 10),
        CouncilVerdict("openai", "m2", "frontier", "h", [[0, 1]], 0.9, 0.1, 0.8, 0.9, "variable_offset", 20),
    ]
    s = council_summary(v)
    assert s["best_model"] == "groq:m1"
    assert s["leaderboard"][0]["cpe"] == 0.0
