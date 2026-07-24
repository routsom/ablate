"""Terminal blame report — Rich-powered bar chart and summary."""

from __future__ import annotations

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from ablate.models import AblationResult


def _bar(score: float, width: int = 20) -> str:
    filled = int(score * width)
    return "\u2588" * filled + "\u2591" * (width - filled)


def print_blame(result: AblationResult, console: Console | None = None) -> None:
    """Print a terminal blame chart for the ablation result."""
    console = console or Console()

    # Header
    console.print()
    console.print(
        Panel(
            f"[bold]Blame Map[/bold]  |  method: {result.method}  |  "
            f"calls: {result.total_calls}  |  cache hits: {result.cache_hits}  |  "
            f"cost: ${result.total_cost_usd:.4f}"
            + ("  |  [yellow]budget exhausted[/yellow]" if result.budget_exhausted else ""),
            title="[bold cyan]ablate[/bold cyan]",
            border_style="cyan",
        )
    )

    # Attribution table
    table = Table(show_header=True, header_style="bold")
    table.add_column("Segment", style="white", min_width=20)
    table.add_column("Kind", style="dim")
    table.add_column("Score", justify="right", min_width=6)
    table.add_column("Bar", min_width=22)
    table.add_column("Verdict", style="italic")

    for attr in result.sorted_attributions:
        # Color based on score
        if attr.score > 0.7:
            color = "red"
        elif attr.score > 0.3:
            color = "yellow"
        else:
            color = "green"

        score_text = Text(f"{attr.score:.2f}", style=f"bold {color}")
        bar_text = Text(_bar(attr.score), style=color)

        table.add_row(
            attr.segment_id,
            attr.kind.value,
            score_text,
            bar_text,
            attr.verdict,
        )

    console.print(table)
    console.print()
