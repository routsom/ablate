# CLAUDE.md — ablate

## What this project is

ablate is a Python CLI tool for causal forensics on LLM context failures. Given a failing LLM interaction (case.json), it systematically ablates (masks or removes) each context segment and reruns the LLM to attribute the failure to specific spans. Think "git blame" for your prompt.

## Quick commands

```bash
pip install -e ".[dev]"    # install in dev mode
pytest tests/ -v           # run tests (15 tests, all should pass)
ruff check src/ablate/     # lint
ablate demo                # run bundled demo (requires ANTHROPIC_API_KEY)
ablate validate case.json  # validate a case file
```

## Project structure

```
src/ablate/
  __init__.py      # package root, re-exports
  models.py        # Case, Segment, Attribution, AblationResult (Pydantic)
  operators.py     # remove() and mask() — ablation operators
  targets.py       # Target predicates: regex_target, persistence_target, embedding_target
  cache.py         # ResponseCache — SQLite-backed LLM response cache
  client.py        # LLMClient protocol + AnthropicClient wrapper
  engine.py        # AttributionEngine — LOO ablation loop
  report.py        # Terminal blame chart (Rich)
  cli.py           # Typer CLI entry point
  demo_case.json   # Bundled demo: poisoned RAG chunk
tests/
  test_models.py   # Case/Segment model tests
  test_engine.py   # Attribution engine tests with mock client
  test_cache.py    # Cache hit/miss tests
  test_budget.py   # Budget enforcement tests
```

## Key design decisions

- **Mask is the default operator** (not remove) — it preserves message structure, isolating content effects from position effects
- **Behavioral attribution, not mechanistic interpretability** — we rerun the model, we don't inspect attention/logits
- The engine uses a **deterministic mock client protocol** in tests — no real API calls needed
- **Response cache** is keyed on `(context_hash, params)` — ablation sets overlap heavily, so caching saves significant cost
- **Budget enforcement** checks *before* each call — the engine never starts a call it can't afford

## Current status

M1 is complete. M2 (hierarchical search, Shapley sampling, HTML reports) is planned.
