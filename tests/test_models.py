"""Tests for case and segment models."""

from ablate.models import Case, Segment, SegmentKind


def _make_case() -> Case:
    return Case(
        segments=[
            Segment(id="sys", role="system", kind=SegmentKind.system_section, content="Be helpful."),
            Segment(id="c1", role="user", kind=SegmentKind.retrieved_chunk, content="Doc A."),
            Segment(id="c2", role="user", kind=SegmentKind.retrieved_chunk, content="Doc B."),
            Segment(id="q", role="user", kind=SegmentKind.user_turn, content="Question?"),
        ],
        model="test-model",
        original_answer="Bad answer from Doc B.",
    )


def test_to_messages_includes_all():
    case = _make_case()
    msgs = case.to_messages()
    assert len(msgs) == 4  # system + c1 + c2 + q
    assert msgs[0]["role"] == "system"


def test_to_messages_exclude():
    case = _make_case()
    msgs = case.to_messages(exclude={"c1"})
    contents = [m["content"] for m in msgs]
    assert "Doc A." not in contents
    assert "Doc B." in [m["content"] for m in msgs if m["role"] == "user"]


def test_to_messages_masked():
    case = _make_case()
    msgs = case.to_messages_masked(mask_ids={"c2"}, placeholder="[MASKED]")
    user_contents = [m["content"] for m in msgs if m["role"] == "user"]
    assert "[MASKED]" in user_contents
    assert "Doc A." in user_contents


def test_segment_kinds():
    for kind in SegmentKind:
        seg = Segment(id="test", role="user", kind=kind, content="x")
        assert seg.kind == kind
