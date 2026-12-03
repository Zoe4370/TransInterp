"""TransInterp command line.

Commands are grouped by what a user is trying to do:

* ``audit``      — train, diagnose, intervene, bundle. The main entry point.
* ``benchmark``  — the multi-regime, multi-seed study that produces the paper's
                   tables.
* ``verify``     — check a bundle's hashes and replay its numbers.
* ``models``     — what can this machine actually call?
* ``council``    — run the LLM auditing council against an existing bundle.
* ``hf``         — audit a real Hugging Face model.
* ``report``     — render a bundle to Markdown/HTML.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from ..core.bundle import save_experiment_bundle, verify_and_replay_bundle
from ..core.interventions import run_full_causal_audit
from ..core.tasks import REGIMES, Regime, corrupt_batch, generate_induction_batch
from ..core.trainer import evaluate_accuracy, train_induction_model
from ..llm.registry import ModelRegistry
from ..llm.router import MultiModelRouter

app = typer.Typer(
    help="TransInterp — verifiable causal interpretability with frontier-model auditing.",
    no_args_is_help=True,
    add_completion=False,
)
console = Console()


# ----------------------------------------------------------------------
@app.command()
def audit(
    regime: str = typer.Option("variable_offset", help=f"one of {', '.join(REGIMES)}"),
    steps: int = typer.Option(600, help="training steps"),
    seed: int = typer.Option(42),
    out_dir: Path = typer.Option(Path("artifacts")),
    with_council: bool = typer.Option(False, "--with-council", help="query configured LLM APIs"),
    free_only: bool = typer.Option(False, "--free-only", help="council: free/local models only"),
    rope: bool = typer.Option(False, help="use rotary position embeddings"),
    n_layers: int = typer.Option(2),
    n_heads: int = typer.Option(4),
    d_model: int = typer.Option(128),
):
    """Train a model, run the causal audit, and write a verifiable bundle."""
    if regime not in REGIMES:
        raise typer.BadParameter(f"regime must be one of {REGIMES}")
    reg: Regime = regime  # type: ignore[assignment]

    console.print(f"[bold cyan]Training[/bold cyan] {n_layers}L/{n_heads}H d={d_model} on [bold]{reg}[/bold] …")
    model = train_induction_model(
        regime=reg, steps=steps, seed=seed,
        n_layers=n_layers, n_heads=n_heads, d_model=d_model, use_rope=rope,
    )
    held_out = evaluate_accuracy(model, reg)
    console.print(f"Held-out accuracy: [green]{held_out:.3f}[/green]")

    clean = generate_induction_batch(128, seq_len=model.cfg.seq_len, vocab_size=model.cfg.vocab_size,
                                     regime=reg, seed=seed + 5000)
    corrupt = corrupt_batch(clean, seed=seed + 9999, vocab_size=model.cfg.vocab_size)
    report = run_full_causal_audit(model, clean, corrupt)

    council_data = {}
    if with_council:
        from ..agents.council import council_summary, run_auditing_council

        router = MultiModelRouter()
        specs = router.available(include_paid=not free_only)
        if not specs:
            console.print("[yellow]No API keys configured; skipping council.[/yellow]")
        else:
            console.print(f"Querying [bold]{len(specs)}[/bold] models …")
            verdicts = asyncio.run(run_auditing_council(model, clean, report, router=router, specs=specs))
            council_data = {
                "summary": council_summary(verdicts),
                "verdicts": [v.to_dict() for v in verdicts],
            }

    bundle = save_experiment_bundle(
        out_dir, model, reg, seed,
        council_findings=council_data,
        extra={"held_out_accuracy": held_out},
    )

    _print_report(report)
    console.print(f"\nBundle: [bold]{bundle}[/bold]")
    if council_data.get("summary", {}).get("leaderboard"):
        _print_leaderboard(council_data["summary"])


def _print_report(report) -> None:
    tbl = Table(title=f"Causal audit — {report.regime}")
    for col in ("Head", "Induction", "Entropy", "AblDrop", "PatchRec", "DCMI"):
        tbl.add_column(col, justify="right" if col != "Head" else "left")
    for m in sorted(report.head_metrics, key=lambda x: x.induction_score, reverse=True):
        tbl.add_row(
            f"L{m.layer}.H{m.head}",
            f"{m.induction_score:.3f}",
            f"{m.attention_entropy:.2f}",
            f"{m.ablation_acc_drop:.3f}",
            f"{m.patch_recovery:.3f}",
            f"{m.dcmi:.3f}",
        )
    console.print(tbl)
    lo, hi = report.baseline_ci
    console.print(
        f"Baseline acc [green]{report.baseline_accuracy:.3f}[/green] "
        f"(95% CI {lo:.3f}–{hi:.3f}) | corrupt {report.corrupt_accuracy:.3f}\n"
        f"Minimal sufficient head set: [yellow]{report.minimal_sufficient_head_set}[/yellow] "
        f"→ acc {report.minimal_set_ablation_acc:.3f} | redundancy ×{report.redundancy_factor:.0f}\n"
        f"Mean DCMI [magenta]{report.mean_dcmi:.3f}[/magenta] | max {report.max_dcmi:.3f}"
    )


def _print_leaderboard(summary: dict) -> None:
    tbl = Table(title="Council leaderboard (lower CPE is better)")
    for col in ("Model", "Tier", "CPE", "Pred", "Exec", "Heads"):
        tbl.add_column(col)
    for row in summary["leaderboard"][:12]:
        tbl.add_row(row["model"], row["tier"], f"{row['cpe']:.3f}",
                    f"{row['predicted']:.2f}", f"{row['executed']:.2f}", str(row["n_heads_named"]))
    console.print(tbl)


# ----------------------------------------------------------------------
@app.command()
def benchmark(
    out_json: Path = typer.Option(Path("artifacts/benchmark.json")),
    seeds: str = typer.Option("11,22,33", help="comma-separated seeds"),
    steps: int = typer.Option(600),
    regimes: str = typer.Option(",".join(REGIMES)),
):
    """Multi-regime, multi-seed study. Produces the paper's main table."""
    seed_list = [int(s) for s in seeds.split(",") if s.strip()]
    reg_list = [r.strip() for r in regimes.split(",") if r.strip()]
    results = []
    for reg in reg_list:
        for seed in seed_list:
            console.print(f"[cyan]{reg}[/cyan] seed={seed} …")
            model = train_induction_model(regime=reg, steps=steps, seed=seed)  # type: ignore[arg-type]
            held = evaluate_accuracy(model, reg)  # type: ignore[arg-type]
            clean = generate_induction_batch(128, seq_len=model.cfg.seq_len,
                                             vocab_size=model.cfg.vocab_size,
                                             regime=reg, seed=seed + 5000)  # type: ignore[arg-type]
            corrupt = corrupt_batch(clean, seed=seed + 9999, vocab_size=model.cfg.vocab_size)
            rep = run_full_causal_audit(model, clean, corrupt)
            top = rep.top_heads(1)[0]
            results.append({
                "regime": reg,
                "seed": seed,
                "held_out_accuracy": held,
                "baseline_accuracy": rep.baseline_accuracy,
                "mean_dcmi": rep.mean_dcmi,
                "max_dcmi": rep.max_dcmi,
                "redundancy_factor": rep.redundancy_factor,
                "minimal_set_size": len(rep.minimal_sufficient_head_set),
                "top_head": f"L{top.layer}.H{top.head}",
                "top_head_induction": top.induction_score,
                "top_head_ablation_drop": top.ablation_acc_drop,
                "sublayer_ablation_acc": rep.sublayer_ablation_acc,
            })
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    console.print(f"Wrote [bold]{out_json}[/bold] ({len(results)} runs)")


# ----------------------------------------------------------------------
@app.command()
def verify(
    bundle_dir: Path = typer.Argument(...),
    atol: float = typer.Option(1e-3),
    replay: bool = typer.Option(True),
):
    """Verify a bundle's hashes and replay its metrics."""
    res = verify_and_replay_bundle(bundle_dir, atol=atol, replay=replay)
    console.print_json(json.dumps(res.to_dict(), indent=2))
    if not res.replay_passed:
        raise typer.Exit(code=1)


# ----------------------------------------------------------------------
@app.command("models")
def list_models(
    provider: str = typer.Option(None, help="filter by provider"),
    tier: str = typer.Option(None, help="frontier | fast | free | local"),
    ready_only: bool = typer.Option(False, "--ready", help="only providers with keys set"),
):
    """List the model catalogue and which providers are configured."""
    reg = ModelRegistry.load()
    models = reg.all()
    if provider:
        models = [m for m in models if m.provider == provider]
    if tier:
        models = [m for m in models if m.tier == tier]
    if ready_only:
        models = [m for m in models if reg.provider_ready(m.provider)]

    tbl = Table(title=f"Models ({len(models)})")
    for col in ("Provider", "Model", "Tier", "Ctx", "Ready", "Notes"):
        tbl.add_column(col)
    for m in models:
        tbl.add_row(m.provider, m.model_id, m.tier, f"{m.context // 1000}k",
                    "✓" if reg.provider_ready(m.provider) else "·", m.notes)
    console.print(tbl)
    s = reg.summary()
    console.print(
        f"\n[bold]{s['total_models']}[/bold] models across [bold]{s['providers']}[/bold] providers. "
        f"Ready: {', '.join(s['ready_providers']) or 'none'}"
    )


# ----------------------------------------------------------------------
@app.command()
def council(
    bundle_dir: Path = typer.Argument(...),
    free_only: bool = typer.Option(False, "--free-only"),
    out_json: Path = typer.Option(None),
):
    """Run the LLM auditing council against an existing bundle."""
    from ..agents.council import council_summary, run_auditing_council
    from ..core.bundle import load_bundle_manifest
    from ..core.model import HookedTransformer, TransformerConfig

    raw = load_bundle_manifest(bundle_dir)
    cfg = TransformerConfig(**raw["model_config"])
    import torch

    model = HookedTransformer(cfg)
    model.load_state_dict(torch.load(bundle_dir / "weights.pt", map_location="cpu", weights_only=True))
    model.eval()

    spec = raw["experiment_spec"]
    clean = generate_induction_batch(
        spec["batch_size"], seq_len=spec["seq_len"], vocab_size=cfg.vocab_size,
        regime=spec["regime"], fixed_offset=spec["fixed_offset"], seed=spec["seed"],
    )
    corrupt = corrupt_batch(clean, seed=spec["seed"] + 9999, vocab_size=cfg.vocab_size)
    report = run_full_causal_audit(model, clean, corrupt, bootstrap=False)

    router = MultiModelRouter()
    specs = router.available(include_paid=not free_only)
    if not specs:
        console.print("[red]No providers configured. Set GROQ_API_KEY or GEMINI_API_KEY (free).[/red]")
        raise typer.Exit(code=1)

    verdicts = asyncio.run(run_auditing_council(model, clean, report, router=router, specs=specs))
    summary = council_summary(verdicts)
    _print_leaderboard(summary)
    if out_json:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps({"summary": summary, "verdicts": [v.to_dict() for v in verdicts]}, indent=2))
        console.print(f"Wrote {out_json}")


# ----------------------------------------------------------------------
@app.command("hf")
def hf_audit(
    model_id: str = typer.Argument(..., help="e.g. gpt2, EleutherAI/pythia-70m"),
    prompt: str = typer.Option("The cat sat on the mat. The cat", help="repeated-text prompt"),
    trigger: str = typer.Option("cat"),
    out_json: Path = typer.Option(Path("artifacts/hf_audit.json")),
):
    """Audit a real Hugging Face model's induction heads."""
    from ..hf.adapter import HFModel

    console.print(f"Loading [bold]{model_id}[/bold] …")
    m = HFModel.load(model_id)
    console.print(f"{m.n_layers} layers × {m.n_heads} heads, d_model={m.d_model}")
    res = m.induction_score(prompt, trigger)
    ranked = sorted(res["scores"].items(), key=lambda kv: kv[1], reverse=True)[:10]
    tbl = Table(title=f"Top induction heads — {model_id}")
    tbl.add_column("Head")
    tbl.add_column("Score", justify="right")
    for head, score in ranked:
        tbl.add_row(head, f"{score:.4f}")
    console.print(tbl)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps({"provenance": m.provenance(), **res}, indent=2))
    console.print(f"Wrote {out_json}")


# ----------------------------------------------------------------------
@app.command()
def report(
    bundle_dir: Path = typer.Argument(...),
    out: Path = typer.Option(Path("artifacts/report.md")),
):
    """Render a bundle to a Markdown report."""
    from ..report.render import render_bundle_markdown

    md = render_bundle_markdown(bundle_dir)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(md, encoding="utf-8")
    console.print(f"Wrote [bold]{out}[/bold]")


if __name__ == "__main__":
    app()
