"""Tests for schema validation and the one-shot repair pass in synthesis."""

from __future__ import annotations

from typing import Any, cast

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage

from app.services.research_graph import _Plan, _Reflection, _schema_errors, build_research_graph
from app.services.research_tools import EvidenceStore, _VerifyVerdict
from tests.fakes import FakeChatModel

# bare_text values must be arrays of strings (the exact shape from the audit prompt).
_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "bare_text": {
            "type": "object",
            "additionalProperties": {"type": "array", "items": {"type": "string"}},
        }
    },
    "required": ["bare_text"],
}

_BAD = {"bare_text": {"3": "a plain string instead of a list"}}
_GOOD = {"bare_text": {"3": ["a properly listed excerpt"]}}


def test_schema_errors_detects_type_mismatch() -> None:
    errors = _schema_errors(_BAD, _SCHEMA)
    assert errors
    assert any("bare_text" in e for e in errors)


def test_schema_errors_empty_when_valid() -> None:
    assert _schema_errors(_GOOD, _SCHEMA) == []


def _fake(answers: list[Any]) -> FakeChatModel:
    return FakeChatModel(
        agent_messages=[AIMessage(content="done")],  # no tools -> straight to reflect
        plan=_Plan(),
        reflection=_Reflection(enough=True),
        verdict=_VerifyVerdict(supported=False),
        answers=answers,
    )


def _run(answers: list[Any]) -> dict[str, Any]:
    fake = _fake(answers)
    graph = build_research_graph(
        llm=cast(BaseChatModel, fake),
        tools=[],
        evidence=EvidenceStore(),
        target_schema=_SCHEMA,
        max_iterations=4,
        max_rounds=2,
    )
    final = graph.invoke(
        {"query": "audit", "round": 0, "inner_steps": 0},
        config={"recursion_limit": 30},
    )
    return cast(dict, final["answer"])


def test_invalid_answer_is_repaired() -> None:
    # First synthesis is invalid, repair pass returns valid JSON.
    answer = _run([_BAD, _GOOD])
    assert answer == _GOOD


def test_valid_answer_passes_through_unchanged() -> None:
    # A valid first answer needs no repair and is returned as-is.
    answer = _run([_GOOD])
    assert answer == _GOOD
