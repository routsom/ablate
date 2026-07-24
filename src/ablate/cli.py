"""CLI entry point — Typer app for ablate."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console

from ablate.cache import ResponseCache
from ablate.client import AnthropicClient
from ablate.engine import AttributionEngine
from ablate.models import Case
from ablate.report import print_blame
from ablate.targets import persistence_target, regex_target

app = typer.Typer(
    name="ablate",
    help="Causal forensics for LLM context failures.",
    no_args_is_help=True,
)
console = Console()


@app.command()
def run(
    case_file: Path = typer.Argument(..., help="Path to case.json"),
    target: Optional[str] = typer.Option(
        None, "--target", "-t", help='Target predicate: regex pattern or "persist" (default)'
    ),
    budget: Optional[float] = typer.Option(
        None, "--budget", "-b", help="Max USD to spend on reruns"
    ),
    operator: str = typer.Option("mask", "--operator", "-o", help="Ablation operator: mask|remove"),
    samples: int = typer.Option(1, "--samples", "-s", help="Samples per rerun (for temp>0)"),
    no_cache: bool = typer.Option(False, "--no-cache", help="Disable response cache"),
) -> None:
    """Run ablation on a case file and print the blame map."""
    if not case_file.exists():
        console.print(f"[red]Error:[/red] {case_file} not found")
        raise typer.Exit(1)

    with open(case_file) as f:
        data = json.load(f)

    case = Case(**data)

    # Set up target function
    if target and target != "persist":
        target_fn = regex_target(target)
    else:
        target_fn = persistence_target()

    # Set up cache
    cache = None if no_cache else ResponseCache()

    # Set up client
    client = AnthropicClient()

    # Run engine
    engine = AttributionEngine(
        client=client,
        operator=operator,
        samples_per_rerun=samples,
        cache=cache,
        budget_usd=budget,
    )

    console.print(f"[cyan]Running {operator} ablation on {len(case.segments)} segments...[/cyan]")
    if budget:
        console.print(f"[dim]Budget: ${budget:.2f}[/dim]")

    result = engine.leave_one_out(case, target_fn)
    print_blame(result)

    if cache:
        cache.close()


@app.command()
def demo() -> None:
    """Run the bundled demo case — a RAG answer poisoned by one bad chunk."""
    demo_path = Path(__file__).parent / "demo_case.json"
    if not demo_path.exists():
        console.print("[red]Error:[/red] demo case not found")
        raise typer.Exit(1)

    console.print("[bold cyan]ablate demo[/bold cyan] — finding the poisoned chunk\n")

    with open(demo_path) as f:
        data = json.load(f)

    case = Case(**data)
    console.print(f"[dim]Case: {len(case.segments)} segments, model: {case.model}[/dim]")

    target_fn = persistence_target()
    cache = ResponseCache()
    client = AnthropicClient()

    engine = AttributionEngine(
        client=client,
        operator="mask",
        cache=cache,
        budget_usd=1.50,
    )

    result = engine.leave_one_out(case, target_fn)
    print_blame(result)
    cache.close()


@app.command()
def validate(
    case_file: Path = typer.Argument(..., help="Path to case.json"),
) -> None:
    """Validate a case file without running ablation."""
    if not case_file.exists():
        console.print(f"[red]Error:[/red] {case_file} not found")
        raise typer.Exit(1)

    with open(case_file) as f:
        data = json.load(f)

    try:
        case = Case(**data)
        console.print(f"[green]Valid case:[/green] {len(case.segments)} segments")
        for seg in case.segments:
            console.print(f"  {seg.id} ({seg.kind.value}) — {len(seg.content)} chars")
    except Exception as e:
        console.print(f"[red]Invalid case:[/red] {e}")
        raise typer.Exit(1)


if __name__ == "__main__":
    app()
