"""Tests for budget enforcement — engine should halt when budget is exhausted."""

from ablate.engine import AttributionEngine
from ablate.models import Case, Segment, SegmentKind
from ablate.targets import persistence_target


class MockClient:
    def __init__(self, cost_per_call: float = 0.10):
        self.cost_per_call = cost_per_call
        self.call_count = 0

    def complete(self, messages, model, temperature, max_tokens):
        self.call_count += 1
        return "some response", self.cost_per_call


def _make_case(n_segments: int = 10) -> Case:
    segments = [
        Segment(
            id="sys", role="system", kind=SegmentKind.system_section,
            content="System prompt.",
        )
    ]
    for i in range(n_segments):
        segments.append(
            Segment(
                id=f"chunk_{i}", role="user", kind=SegmentKind.retrieved_chunk,
                content=f"Document {i} content.",
            )
        )
    segments.append(
        Segment(id="q", role="user", kind=SegmentKind.user_turn, content="Question?")
    )
    return Case(
        segments=segments,
        model="test-model",
        original_answer="some response",
    )


def test_budget_halts_early():
    """With $0.25 budget and $0.10/call, engine should stop before processing all 12 segments."""
    client = MockClient(cost_per_call=0.10)
    engine = AttributionEngine(
        client=client, operator="mask", budget_usd=0.25,
    )
    case = _make_case(n_segments=10)  # 12 segments total

    result = engine.leave_one_out(case, persistence_target())

    assert result.budget_exhausted is True
    # Should have stopped well before 13 calls (1 baseline + 12 segments)
    assert result.total_calls < 13
    assert result.total_cost_usd <= 0.30 + 1e-9  # small overshoot tolerance for float math


def test_no_budget_runs_all():
    """Without a budget, all segments should be processed."""
    client = MockClient(cost_per_call=0.01)
    engine = AttributionEngine(client=client, operator="mask")
    case = _make_case(n_segments=5)  # 7 segments total

    result = engine.leave_one_out(case, persistence_target())

    assert result.budget_exhausted is False
    assert result.total_calls == 8  # 1 baseline + 7 segments
    assert len(result.attributions) == 7


def test_budget_reports_partial_attributions():
    """When budget is exhausted, we should still get attributions for segments we did process."""
    client = MockClient(cost_per_call=0.10)
    engine = AttributionEngine(
        client=client, operator="mask", budget_usd=0.25,
    )
    case = _make_case(n_segments=10)

    result = engine.leave_one_out(case, persistence_target())

    assert len(result.attributions) > 0
    assert len(result.attributions) < 12  # didn't finish all
