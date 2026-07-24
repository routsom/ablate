"""Ablation operators — ways to modify context segments."""

from __future__ import annotations

from ablate.models import Case


def remove(case: Case, segment_ids: set[str]) -> list[dict[str, str]]:
    """Remove segments entirely from the context."""
    return case.to_messages(exclude=segment_ids)


def mask(
    case: Case,
    segment_ids: set[str],
    placeholder: str = "[REDACTED]",
) -> list[dict[str, str]]:
    """Replace segment content with a neutral placeholder, preserving structure."""
    return case.to_messages_masked(mask_ids=segment_ids, placeholder=placeholder)
