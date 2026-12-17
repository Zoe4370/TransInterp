# TransInterp v2.1

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Models](https://img.shields.io/badge/models-55%20across%2017%20providers-purple.svg)](#the-model-catalogue)
[![Tests](https://img.shields.io/badge/tests-passing-brightgreen.svg)](tests/)

**Verifiable causal interpretability.** Run an experiment, intervene on the
model's internals, and get a content-addressed bundle that anyone can verify
and replay — plus an adversarial council of frontier LLMs whose mechanistic
hypotheses are *executed* and scored, not taken on faith.

```bash
pip install -e ".[all]"
transinterp audit --regime variable_offset --with-council
transinterp verify artifacts/bundle_<id>
```

---

## The problem this solves

Mechanistic interpretability has good methods and weak epistemics. A head
scores high on an "induction" diagnostic, a paper calls it *the* induction
head, and three months later someone ablates it and accuracy does not move.

That is not a rare failure. It is the default failure, and it has two causes:

1. **Diagnostics are correlational.** Attention weight on a target position
   tells you a pattern exists. It does not tell you the pattern is load-bearing.
2. **Circuits are redundant.** Ablating one head often changes nothing because
   three others compensate. The behaviour depends on a *sublayer* while
   depending on *no single head*.

TransInterp makes the gap between "looks important" and "is important"
measurable, and it makes the measurement reproducible.

## What it does

### 1. Four diagnostic regimes that separate pattern from mechanism

| Regime | What it tests | What it catches |
|---|---|---|
| `fixed_offset` | Repeat at a constant distance | Positional shortcuts masquerading as induction |
| `variable_offset` | Repeat distance sampled per sequence | Requires genuine content matching |
| `adversarial_distractor` | Decoy pair at the fixed offset, true match elsewhere | Actively punishes positional heuristics |
| `compositional` | Two independent induction chains | Tests binding, not just copying |

A head that scores 0.9 on `fixed_offset` and 0.1 on `variable_offset` was never
doing induction. The regime suite is how you find that out.

### 2. The Diagnostic–Causal Mismatch Index (DCMI)

For every head $$(l,h)$$:

$$\mathrm{DCMI}_{l,h} = \left| \tilde{s}_{l,h} - \max(\Delta\mathrm{Acc}^{\text{ablate}}_{l,h},\ r^{\text{patch}}_{l,h}) \right|$$

where $$\tilde{s}$$ is the normalised induction score, $$\Delta\mathrm{Acc}$$ is
the accuracy lost under **mean ablation** (necessity), and $$r$$ is the fraction
of the clean-vs-corrupt gap recovered by **activation patching** (sufficiency).

High DCMI = the diagnostic and the causal evidence disagree. That is the
signal, and it is reported per head rather than averaged into a single number
that hides the interesting cases.

### 3. Redundancy sweeps

A greedy search for the smallest head set whose joint mean-ablation drops
accuracy below threshold. Its size is the **redundancy factor**: how many heads
you must remove before the behaviour actually breaks. A factor of 4 with a
single-head drop of 0.00 is the signature of a backup circuit.

### 4. Content-addressed bundles with tolerance replay

Every run writes a bundle containing weights, config, audit report, and
environment provenance, with a SHA-256 digest over canonical JSON. The bundle
id *is* the digest prefix.

Verification is split deliberately:

- **Identity** is cryptographic — any byte change fails.
- **Replay** is tolerance-based — re-executes the audit and passes when every
  metric is within `atol`. Bitwise equality across CPU/GPU is the wrong test
  and pretending otherwise is how reproducibility claims become theatre.

### 5. The adversarial auditing council

A heterogeneous set of frontier and open models is shown **only observational
evidence** — induction scores, entropy, attention distance, sublayer ablations.
Per-head ablation results are withheld. Each model must commit to:

- which heads it claims are jointly necessary,
- the accuracy it predicts after those heads are ablated.

The local engine then **executes that exact intervention** and scores the model
by **Causal Prediction Error**:

$$\mathrm{CPE} = \left| \widehat{\mathrm{Acc}}(\hat{S}) - \mathrm{Acc}_{\text{exec}}(\hat{S}) \right|$$

The council is not an oracle. It is a set of falsifiable hypotheses run through
the same causal test as a human's. A model that scores well has demonstrated
something measurable; a model that scores badly has produced a confident wrong
answer, which is recorded as a result rather than hidden.

## The model catalogue

**55 models across 17 providers**, all real and current. Free tiers are marked
so a zero-budget user can run the full council today.

| Provider | Models | Free tier | Notes |
|---|---|---|---|
| **Anthropic** | Claude Opus 4.5, Sonnet 4.5, Haiku 4.5, 3.7 Sonnet | — | Extended thinking supported |
| **OpenAI** | GPT-5, GPT-5 mini/nano, o3, o4-mini, GPT-4.1, GPT-4o | — | Reasoning models supported |
| **Google** | Gemini 2.5 Pro / Flash / Flash-Lite, 2.0 Flash | ✅ | 1M context |
| **Groq** | Llama 3.3 70B, 3.1 8B, GPT-OSS 120B/20B, Llama 4 Scout/Maverick, Qwen3 32B, DeepSeek-R1 distill, Kimi K2 | ✅ | Fastest inference, generous free tier |
| **OpenRouter** | Claude Sonnet 4.5, GPT-5, Gemini 2.5 Pro, DeepSeek R1, Qwen3 235B, Llama 3.3, Mistral Large | ✅ | One key, hundreds of models |
| **DeepSeek** | deepseek-chat, deepseek-reasoner | — | Very cheap |
| **Together** | Llama 3.3 70B Turbo, Qwen2.5 72B, DeepSeek R1 | — | Hosted open weights |
| **Fireworks** | Llama 3.3 70B, DeepSeek R1 | — | Hosted open weights |
| **Mistral** | Large, Small, Codestral | — | EU-hosted |
| **Cerebras** | Llama 3.3 70B, Qwen3 32B | — | Wafer-scale speed |
| **SambaNova** | Llama 3.3 70B, DeepSeek R1 | — | Hosted |
| **NVIDIA NIM** | Llama 3.3 70B, DeepSeek R1 | — | NIM endpoints |
| **Hugging Face** | Llama 3.3 70B, Qwen2.5 72B, Mistral 7B, Zephyr 7B | ✅ | HF Inference Router |
| **Ollama** | llama3.3, qwen2.5:32b, deepseek-r1:14b | ✅ | Local, no key |
| **vLLM / LM Studio** | any | ✅ | Point at your own server |

Adding a model is a config edit, not a fork:

```yaml
# ~/.transinterp/models.yaml
models:
  - provider: groq
    model_id: my-new-model
    tier: free
    context: 128000
```

```bash
transinterp models --ready     # what can this machine actually call?
```

### Zero-budget setup

You do not need a credit card to run the full pipeline including the council.

```bash
# Free, no card required:
export GROQ_API_KEY=...        # console.groq.com  — 9 models, very fast
export GEMINI_API_KEY=...      # aistudio.google.com — 4 models, 1M context
export OPENROUTER_API_KEY=...  # openrouter.ai — free-tier models
export HF_TOKEN=...            # huggingface.co — inference router

transinterp audit --with-council --free-only
```

Curated lists of free keys: [Free-API](https://github.com/liumowan/Free-API) ·
[awesome-free-llm-apis](https://github.com/mnfst/awesome-free-llm-apis).

## Real Hugging Face models

The synthetic engine is where the method is validated, because you can train to
convergence in a minute and know the ground truth. But a method that only works
on toys is not a method.

```bash
pip install -e ".[hf]"
transinterp hf gpt2 --prompt "The cat sat on the mat. The cat" --trigger cat
transinterp hf EleutherAI/pythia-70m
```

The adapter applies the same diagnostics and the same head-level interventions
to any causal LM `transformers` can load. Head ablation is implemented by
zeroing the corresponding slice of the attention output projection's input —
exactly equivalent to removing the head, and architecture-agnostic.

## Install

```bash
git clone https://github.com/Zoe4370/TransInterp.git
cd TransInterp
python -m venv .venv && source .venv/bin/activate
pip install -e ".[all]"
```

Minimal install (no HF, no plotting): `pip install -e .`

## Usage

### One command

```bash
transinterp audit --regime variable_offset --steps 600 --with-council
```

```
Causal audit — variable_offset
┏━━━━━━━┳━━━━━━━━━━━┳━━━━━━━━━┳━━━━━━━━━┳━━━━━━━━━━┳━━━━━━━┓
┃ Head  ┃ Induction ┃ Entropy ┃ AblDrop ┃ PatchRec ┃ DCMI  ┃
┡━━━━━━━╇━━━━━━━━━━━╇━━━━━━━━━╇━━━━━━━━━╇━━━━━━━━━━╇━━━━━━━┩
│ L0.H0 │     0.912 │    0.41 │   0.000 │    0.031 │ 0.881 │
│ L1.H2 │     0.104 │    2.87 │   0.000 │    0.000 │ 0.104 │
└───────┴───────────┴─────────┴─────────┴──────────┴───────┘
Baseline acc 1.000 (95% CI 0.971–1.000) | corrupt 0.023
Minimal sufficient head set: [(0,0),(0,1),(0,2),(0,3)] → acc 0.016 | redundancy ×4
Mean DCMI 0.412 | max 0.881
```

Read that table carefully. `L0.H0` has the highest induction score in the model
and an ablation drop of **zero**. The minimal sufficient set is *all four heads
of layer 0* — the mechanism is the sublayer, not any head. That is the result
the library exists to make visible.

### The multi-seed study

```bash
transinterp benchmark --seeds 11,22,33 --out-json artifacts/benchmark.json
```

### Verify and replay

```bash
transinterp verify artifacts/bundle_abc123 --atol 1e-3
```

```json
{
  "bundle_id": "abc123...",
  "hash_valid": true,
  "replay_passed": true,
  "max_metric_drift": 0.0,
  "n_heads_compared": 8
}
```

### As a library

```python
from transinterp import (
    train_induction_model, generate_induction_batch, corrupt_batch,
    run_full_causal_audit, save_experiment_bundle, verify_and_replay_bundle,
)

model = train_induction_model(regime="variable_offset", steps=600, seed=42)
clean = generate_induction_batch(128, regime="variable_offset", seed=5042)
report = run_full_causal_audit(model, clean, corrupt_batch(clean, seed=9999))

print(report.top_heads(1)[0].induction_score)      # 0.91
print(report.top_heads(1)[0].ablation_acc_drop)    # 0.00  ← the mismatch
print(report.minimal_sufficient_head_set)          # [(0,0),(0,1),(0,2),(0,3)]
print(report.redundancy_factor)                    # 4.0

bundle = save_experiment_bundle("artifacts", model, "variable_offset", seed=42)
assert verify_and_replay_bundle(bundle).replay_passed
```

## How it compares

| | TransInterp | TransformerLens | nnsight | SAELens |
|---|---|---|---|---|
| Activation capture | ✅ | ✅ | ✅ | via others |
| Activation patching | ✅ | ✅ | ✅ | — |
| Head-level mean ablation | ✅ | ✅ | ✅ | — |
| **DCMI diagnostic–causal metric** | **✅** | — | — | — |
| **Multi-regime shortcut controls** | **✅** | — | — | — |
| **Redundancy sweeps** | **✅** | — | — | — |
| **Content-addressed bundles** | **✅** | — | — | — |
| **Tolerance replay + diff** | **✅** | — | — | — |
| **LLM council with executed CPE** | **✅** | — | — | — |
| **55-model / 17-provider router** | **✅** | — | — | — |
| Remote / 70B+ models | via HF | — | ✅ | — |
| Maturity | new | ~3.8k★ | ~970★ | ~1.5k★ |

Use TransformerLens for breadth of circuit tooling, nnsight for remote models,
SAELens for dictionary learning. Use TransInterp when the result has to survive
review — or alongside them, and let it own the record.

## Repository layout

```
src/transinterp/
├── core/
│   ├── model.py          # hookable transformer (GQA, RoPE, named hook points)
│   ├── tasks.py          # 4 diagnostic regimes + matched corruption
│   ├── trainer.py        # deterministic training
│   ├── interventions.py  # diagnostics, ablations, patching, DCMI, redundancy
│   └── bundle.py         # content-addressed bundles + tolerance replay
├── llm/
│   ├── registry.py       # 55-model catalogue, user overrides
│   ├── providers.py      # Anthropic / OpenAI-compat / Gemini transports
│   └── router.py         # concurrency, fallback chains, accounting
├── agents/
│   └── council.py        # adversarial auditing council + CPE scoring
├── hf/
│   └── adapter.py        # real Hugging Face models
├── report/
│   └── render.py         # bundle → Markdown
└── cli/
    └── main.py           # audit / benchmark / verify / models / council / hf / report
```

## Testing

```bash
pytest -q                    # full suite
pytest -q -m "not slow"      # skip training-heavy tests
```

The suite covers: task generation invariants across all four regimes, hook
correctness, ablation equivalence, bundle round-trip and tamper detection,
registry/provider resolution, council JSON parsing and CPE scoring, and CLI
smoke tests.

## Citation

Paper (preprint): [TransInterp v2.1 (Zenodo)](https://doi.org/10.5281/zenodo.25317651)

```bibtex
@misc{gumise2026transinterp,
  title  = {TransInterp v2.1: Verifiable Causal Interpretability with
            Diagnostic--Causal Mismatch Auditing and Frontier-Model Councils},
  author = {Gumise, Zoe Faith},
  year   = {2026},
  doi    = {10.5281/zenodo.25317651},
  note   = {https://github.com/Zoe4370/TransInterp}
}
```

## License

MIT — see [LICENSE](LICENSE).
