"""Render a bundle to a human-readable Markdown report."""

from __future__ import annotations

from pathlib import Path

from ..core.bundle import load_bundle_manifest


def _fmt(x: float, nd: int = 3) -> str:
    return f"{x:.{nd}f}"


def render_bundle_markdown(bundle_dir: Path) -> str:
    raw = load_bundle_manifest(bundle_dir)
    rep = raw["audit_report"]
    spec = raw["experiment_spec"]
    env = raw["environment"]
    heads = sorted(rep["head_metrics"], key=lambda h: h["induction_score"], reverse=True)

    lines: list[str] = []
    lines.append(f"# TransInterp audit — `{raw['bundle_id']}`\n")
    lines.append(f"**Regime:** `{spec['regime']}` · **Seed:** {spec['seed']} · "
                 f"**Batch:** {spec['batch_size']} · **Seq len:** {spec['seq_len']}\n")
    lines.append(f"**Schema:** `{raw['schema_version']}` · **Created:** {raw['created_unix']}\n")
    lines.append(f"**Environment:** Python {env['python']}, torch {env['torch']}, {env['platform']}\n")

    lines.append("\n## Headline\n")
    lo, hi = rep["baseline_ci"]
    lines.append(f"- Baseline accuracy: **{_fmt(rep['baseline_accuracy'])}** "
                 f"(95% CI {_fmt(lo)}–{_fmt(hi)})")
    lines.append(f"- Corrupted accuracy: {_fmt(rep['corrupt_accuracy'])}")
    lines.append(f"- Mean DCMI: **{_fmt(rep['mean_dcmi'])}** (max {_fmt(rep['max_dcmi'])})")
    lines.append(f"- Minimal sufficient head set: `{rep['minimal_sufficient_head_set']}` "
                 f"→ accuracy {_fmt(rep['minimal_set_ablation_acc'])}")
    lines.append(f"- Redundancy factor: **×{rep['redundancy_factor']:.0f}**\n")

    lines.append("\n## Sublayer ablations\n")
    lines.append("| Sublayer | Accuracy after mean ablation |")
    lines.append("|---|---|")
    for k, v in rep["sublayer_ablation_acc"].items():
        lines.append(f"| `{k}` | {_fmt(v)} |")

    lines.append("\n## Per-head metrics\n")
    lines.append("| Head | Induction | Entropy | Mean dist | Abl. drop | Patch rec. | DCMI |")
    lines.append("|---|---|---|---|---|---|---|")
    for h in heads:
        lines.append(
            f"| L{h['layer']}.H{h['head']} | {_fmt(h['induction_score'])} | "
            f"{_fmt(h['attention_entropy'], 2)} | {_fmt(h['mean_attention_distance'], 2)} | "
            f"{_fmt(h['ablation_acc_drop'])} | {_fmt(h['patch_recovery'])} | {_fmt(h['dcmi'])} |"
        )

    council = raw.get("council_findings") or {}
    if council.get("summary", {}).get("leaderboard"):
        lines.append("\n## LLM council leaderboard\n")
        lines.append("| Model | Tier | CPE | Predicted | Executed | Heads named |")
        lines.append("|---|---|---|---|---|---|")
        for row in council["summary"]["leaderboard"]:
            lines.append(
                f"| `{row['model']}` | {row['tier']} | {_fmt(row['cpe'])} | "
                f"{_fmt(row['predicted'], 2)} | {_fmt(row['executed'], 2)} | {row['n_heads_named']} |"
            )

    lines.append("\n## Verification\n")
    lines.append(f"- Manifest SHA-256: `{raw['manifest_sha256']}`")
    lines.append(f"- Weights SHA-256: `{raw['weights_sha256']}`")
    lines.append("\nReplay with:\n\n```bash\ntransinterp verify " + str(bundle_dir) + "\n```\n")
    return "\n".join(lines)
