
<div align="center"><pre>
     █████╗ ██████╗ ██╗      █████╗ ████████╗███████╗
    ██╔══██╗██╔══██╗██║     ██╔══██╗╚══██╔══╝██╔════╝
    ███████║██████╔╝██║     ███████║   ██║   █████╗
    ██╔══██║██╔══██╗██║     ██╔══██║   ██║   ██╔══╝
    ██║  ██║██████╔╝███████╗██║  ██║   ██║   ███████╗
    ╚═╝  ╚═╝╚═════╝ ╚══════╝╚═╝  ╚═╝   ╚═╝   ╚══════╝
Causal Forensics for Context Failures
</pre></div>

**When an LLM answers wrong, ablate finds which context span caused it.**

[![CI](https://github.com/routsom/ablate/actions/workflows/ci.yml/badge.svg)](https://github.com/routsom/ablate/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/ablate-llm)](https://pypi.org/project/ablate-llm/)
[![Python](https://img.shields.io/pypi/pyversions/ablate-llm)](https://pypi.org/project/ablate-llm/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> Your RAG pipeline returns a wrong answer. Twenty chunks in the context window. Which one caused it?

**ablate** systematically removes or masks each context span — retrieved chunks, tool outputs, memory, system prompt sections — and reruns the LLM to measure which span flipped the answer. A blame heatmap over your prompt. Shapley values for context windows.

---

## The problem

Debugging "why did it say that?" is pure vibes today. The failure cause is usually *in the context* — a poisoned retrieved chunk, an ignored tool result, a stale memory — but nobody can point to which span caused it.

You stare at 20 chunks, guess which one, manually edit the prompt, rerun, repeat. That's not debugging. That's archaeology.

## The solution

One command. Ablate finds the guilty span.

```bash
ablate run case.json --target "mentions 2019 revenue" --budget 1.50
```

```
╭──────────────────────── ablate ─────────────────────────╮
│ Blame Map  |  method: leave_one_out  |  calls: 9  |    │
│ cache hits: 3  |  cost: $0.2700                         │
╰─────────────────────────────────────────────────────────╯

 Segment              Kind              Score    Bar                     Verdict
 chunk_4_poisoned     retrieved_chunk    0.87    ████████████████████    removing chunk_4_poisoned flips the answer in 1/1 reruns
 chunk_3             retrieved_chunk    0.21    ████░░░░░░░░░░░░░░░░    removing chunk_3 weakens the failure
 tool_out_1          tool_output        0.02    ░░░░░░░░░░░░░░░░░░░░    tool_out_1 has no measurable effect
 sys_1               system_section     0.00    ░░░░░░░░░░░░░░░░░░░░    sys_1 has no measurable effect
 chunk_1             retrieved_chunk    0.00    ░░░░░░░░░░░░░░░░░░░░    chunk_1 has no measurable effect
 chunk_2             retrieved_chunk    0.00    ░░░░░░░░░░░░░░░░░░░░    chunk_2 has no measurable effect
 chunk_5             retrieved_chunk    0.00    ░░░░░░░░░░░░░░░░░░░░    chunk_5 has no measurable effect
```

One poisoned chunk in seven — found in 9 LLM calls for $0.27.

---

## Install

```bash
pip install ablate-llm
```

---

## Quick Start

### 1. Create a case file

A case file is the failing interaction as structured context — a list of labeled segments:

```json
{
  "segments": [
    {"id": "sys_1", "role": "system", "kind": "system_section", "content": "You are a helpful assistant."},
    {"id": "chunk_1", "role": "user", "kind": "retrieved_chunk", "content": "Document: Annual Report..."},
    {"id": "chunk_2", "role": "user", "kind": "retrieved_chunk", "content": "Document: Corrected Filing..."},
    {"id": "question", "role": "user", "kind": "user_turn", "content": "What was 2019 revenue?"}
  ],
  "model": "claude-sonnet-4-6",
  "original_answer": "Revenue was $890 million after restatement.",
  "temperature": 0.0,
  "max_tokens": 256
}
```

Segment kinds: `system_section`, `retrieved_chunk`, `tool_output`, `memory`, `user_turn`, `few_shot_example`.

### 2. Run ablation

```bash
ablate run case.json --budget 1.50
```

### 3. Try the bundled demo

```bash
ablate demo
```

Finds the poisoned chunk planted in a 8-segment RAG case.

---

## How It Works

1. **Baseline** — run the full context, score the behavior (does the failure persist?)
2. **Leave-one-out** — for each segment, mask it (or remove it) and rerun
3. **Score** — measure how much the behavior changed: `attribution = baseline_score - ablated_score`
4. **Report** — rank segments by attribution score, print the blame map

### Ablation operators

| Operator | What it does | When to use |
|---|---|---|
| `mask` (default) | Replaces content with `[REDACTED]`, preserving message structure | Fairer — isolates content effect from position effect |
| `remove` | Drops the segment entirely | Tests whether the model even needs this slot |

### Target predicates

| Target | What it measures |
|---|---|
| `persist` (default) | Word overlap with the original bad answer — "does the failure persist?" |
| `--target "regex"` | Regex match — `1.0` if pattern found, `0.0` otherwise |
| Embedding similarity | Cosine similarity via sentence-transformers (install `ablate-llm[embeddings]`) |

---

## CLI Reference

```
ablate run <case.json>                   Run ablation and print blame map
    --target, -t <pattern>               Target predicate (regex or "persist")
    --budget, -b <usd>                   Max USD to spend on reruns
    --operator, -o <mask|remove>         Ablation operator (default: mask)
    --samples, -s <n>                    Samples per rerun for temp>0 (default: 1)
    --no-cache                           Disable response cache

ablate demo                              Run the bundled demo case
ablate validate <case.json>              Validate a case file without running
```

---

## Python API

```python
from ablate import Case, AttributionEngine
from ablate.client import AnthropicClient
from ablate.targets import regex_target

case = Case.model_validate_json(open("case.json").read())
client = AnthropicClient()

engine = AttributionEngine(
    client=client,
    operator="mask",
    budget_usd=1.50,
)

result = engine.leave_one_out(case, regex_target(r"\$890 million"))

for attr in result.sorted_attributions:
    print(f"{attr.segment_id}: {attr.score:.2f} — {attr.verdict}")
```

---

## Features

- **Leave-one-out attribution** — mask or remove each context span, measure behavior change
- **Budget control** — hard USD cap; engine plans its schedule to fit the budget
- **Response cache** — SQLite-backed, keyed on `(context_hash, params)` — ablation sets overlap heavily, caching is a major cost lever
- **Multiple target predicates** — regex match, word overlap persistence, embedding similarity
- **Terminal blame chart** — Rich-powered colored bar chart with per-segment verdicts
- **Case validation** — validate your case file before spending API credits
- **Bundled demo** — `ablate demo` finds a planted poisoned chunk out of the box

---

## What This Is (and Isn't)

This is **behavioral attribution** — causal with respect to the rerun distribution. It tells you "removing this chunk changes the answer." It does *not* tell you what the model internally attended to (that's mechanistic interpretability — different tool, different field).

The distinction matters. Behavioral attribution is:
- Cheaper (no logit access needed)
- Model-agnostic (works with any API)
- Actionable (you can fix the retrieval pipeline)

But it can miss interaction effects (two chunks jointly causing a failure where neither alone does). That's what sampled Shapley is for — coming in M2.

---

## Roadmap

| Milestone | Status | What ships |
|---|---|---|
| **M1** | **shipped** | Case format, mask+remove operators, LOO attribution, persistence+regex targets, terminal blame chart, budget cap, caching, demo case |
| **M2** | planned | Hierarchical search, LLM-judge targets, HTML heatmap report, sampled Shapley with CIs |
| **M3** | planned | Trace importers (LangChain/LlamaIndex/OTel), position-shuffle probe, batch mode |

---

## Configuration

| Variable | Default | Description |
|---|---|---|
| `ANTHROPIC_API_KEY` | — | Anthropic API key (required) |

Cache and internal data are stored in `.ablate/` in the working directory.

---

## Development

```bash
git clone https://github.com/routsom/ablate
cd ablate
pip install -e ".[dev]"

pytest tests/ -v
mypy src/ablate/ --strict
ruff check src/ablate/
```

---

## License

[MIT](LICENSE) — Copyright (c) 2026 ablate contributors
