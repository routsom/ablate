"""Data models for ablate cases, segments, and results."""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class SegmentKind(str, Enum):
    system_section = "system_section"
    retrieved_chunk = "retrieved_chunk"
    tool_output = "tool_output"
    memory = "memory"
    user_turn = "user_turn"
    few_shot_example = "few_shot_example"


class Segment(BaseModel):
    """A labeled span of the context window."""

    id: str
    role: str = "user"
    kind: SegmentKind = SegmentKind.retrieved_chunk
    content: str


class Case(BaseModel):
    """A failing interaction packaged for ablation."""

    segments: list[Segment]
    model: str = "claude-sonnet-4-6"
    original_answer: str = ""
    temperature: float = 0.0
    max_tokens: int = 1024
    metadata: dict[str, Any] = Field(default_factory=dict)

    def to_messages(self, exclude: set[str] | None = None) -> list[dict[str, str]]:
        """Convert segments to an LLM messages array, optionally excluding segment IDs."""
        exclude = exclude or set()
        system_parts: list[str] = []
        messages: list[dict[str, str]] = []

        for seg in self.segments:
            if seg.id in exclude:
                continue
            if seg.role == "system" or seg.kind == SegmentKind.system_section:
                system_parts.append(seg.content)
            else:
                messages.append({"role": seg.role, "content": seg.content})

        if system_parts:
            messages.insert(0, {"role": "system", "content": "\n\n".join(system_parts)})

        return messages

    def to_messages_masked(
        self, mask_ids: set[str], placeholder: str = "[REDACTED]"
    ) -> list[dict[str, str]]:
        """Convert segments, replacing masked segment content with a placeholder."""
        system_parts: list[str] = []
        messages: list[dict[str, str]] = []

        for seg in self.segments:
            content = placeholder if seg.id in mask_ids else seg.content
            if seg.role == "system" or seg.kind == SegmentKind.system_section:
                system_parts.append(content)
            else:
                messages.append({"role": seg.role, "content": content})

        if system_parts:
            messages.insert(0, {"role": "system", "content": "\n\n".join(system_parts)})

        return messages


class Attribution(BaseModel):
    """Attribution score for a single segment."""

    segment_id: str
    kind: SegmentKind
    score: float = 0.0
    flips: int = 0
    total_runs: int = 0
    verdict: str = ""


class AblationResult(BaseModel):
    """Full result of an ablation run."""

    attributions: list[Attribution] = Field(default_factory=list)
    total_cost_usd: float = 0.0
    total_calls: int = 0
    cache_hits: int = 0
    budget_exhausted: bool = False
    method: str = "leave_one_out"

    @property
    def sorted_attributions(self) -> list[Attribution]:
        return sorted(self.attributions, key=lambda a: a.score, reverse=True)
