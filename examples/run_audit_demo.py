#!/usr/bin/env python
"""End-to-end demo: train, audit, bundle, verify.

Run it:

    python examples/run_audit_demo.py

It takes about 20 seconds on a laptop CPU and downloads nothing. The output is
the central result of the project: a head with a high induction score whose
individual ablation changes nothing, and a sublayer whose ablation destroys the
task.
"""

from __future__ import annotations

import json
from pathlib import Path

from transinterp import (
    corrupt_batch,
    generate_induction_batch,
    run_full_causal_audit,
    save_experiment_bundle,
    train_induction_model,
    verify_and_replay_bundle,
)
from transinterp.core.trainer import evaluate_accuracy


def main() -> None:
    out = Path("artifacts/demo")
    out.mkdir(parents=True, exist_ok=True)

    print("1. Training a 2-layer, 4-head transformer on variable-offset induction …")
    model = train_induction_model(regime="variable_offset", steps=800, seed=11)
    acc = evaluate_accuracy(model, "variable_offset")
    print(f"   held-out accuracy: {acc:.3f}\n")

    print("2. Running the causal audit …")
    clean = generate_induction_batch(128, regime="variable_offset", seed=5011)
    report = run_full_causal_audit(model, clean, corrupt_batch(clean, seed=9999))

    print(f"   baseline accuracy : {report.baseline_accuracy:.3f} "
          f"(95% CI {report.baseline_ci[0]:.3f}–{report.baseline_ci[1]:.3f})")
    print(f"   mean DCMI         : {report.mean_dcmi:.3f}")
    print(f"   redundancy factor : x{report.redundancy_factor:.0f}\n")

    print("3. Per-head evidence (sorted by induction score):")
    print(f"   {'head':8s} {'induction':>10s} {'abl.drop':>9s} {'patch':>7s} {'DCMI':>6s}")
    for h in report.top_heads(len(report.head_metrics)):
        print(f"   L{h.layer}.H{h.head:<5d} {h.induction_score:10.3f} "
              f"{h.ablation_acc_drop:9.3f} {h.patch_recovery:7.3f} {h.dcmi:6.3f}")

    print("\n4. Sublayer ablations:")
    for name, a in report.sublayer_ablation_acc.items():
        print(f"   {name:14s} -> accuracy {a:.3f}")

    top = report.top_heads(1)[0]
    print("\n   >>> The mismatch:")
    print(f"       L{top.layer}.H{top.head} has the highest induction score "
          f"({top.induction_score:.3f})")
    print(f"       but ablating it changes accuracy by {top.ablation_acc_drop:.3f}.")
    print(f"       Removing all {len(report.minimal_sufficient_head_set)} heads is needed "
          f"to reach {report.minimal_set_ablation_acc:.3f}.")

    print("\n5. Writing a content-addressed bundle …")
    bundle = save_experiment_bundle(out, model, "variable_offset", seed=11)
    print(f"   {bundle}")

    print("6. Verifying and replaying …")
    res = verify_and_replay_bundle(bundle, atol=1e-4)
    print(f"   hash_valid={res.hash_valid} replay_passed={res.replay_passed} "
          f"max_drift={res.max_metric_drift:.2e}")

    (out / "summary.json").write_text(json.dumps({
        "held_out_accuracy": acc,
        "report": report.to_dict(),
        "verification": res.to_dict(),
    }, indent=2))
    print(f"\nWrote {out / 'summary.json'}")


if __name__ == "__main__":
    main()
