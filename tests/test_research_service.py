"""Tests for ResearchService: schema validation and response assembly."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import cast

import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage

from langchain_openai import ChatOpenAI

from app.core.exceptions import BadRequestError
from app.schemas.research import DefaultReport, ResearchRequest
from app.services.research_graph import _Plan, _Reflection
from app.services.research_service import (
    ResearchService,
    _prepare_output_schema,
    _validate_output_schema,
)
from app.services.research_tools import _VerifyVerdict
from tests.fakes import FakeChatModel, build_tiny_corpus


def _fake_factory() -> FakeChatModel:
    return FakeChatModel(
        agent_messages=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "verify",
                        "args": {"page_id": 1, "claim": "Gross NPA was 2.45%"},
                        "id": "c1",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(content="done"),
        ],
        plan=_Plan(sub_questions=["NPA?"], search_terms=["NPA"]),
        reflection=_Reflection(enough=True),
        verdict=_VerifyVerdict(supported=True, quote="Gross NPA ... was 2.45%."),
        answer=DefaultReport(summary="NPA 2.45%.", confidence="medium"),
    )


def test_validate_output_schema_rejects_non_object() -> None:
    with pytest.raises(BadRequestError):
        _validate_output_schema({"type": "array", "items": {"type": "string"}})


def test_validate_output_schema_rejects_shapeless() -> None:
    with pytest.raises(BadRequestError):
        _validate_output_schema({"description": "no properties here"})


def test_validate_output_schema_accepts_object() -> None:
    _validate_output_schema({"type": "object", "properties": {"x": {"type": "string"}}})


def test_prepared_titleless_schema_is_accepted_by_structured_output() -> None:
    # A caller schema with no top-level "title" must still bind cleanly — this is
    # the exact case that previously raised "Unsupported function". No network: the
    # schema is processed locally when building the structured-output runnable.
    schema = {
        "type": "object",
        "properties": {"company": {"type": "string"}},
        "required": ["company"],
    }
    prepared = _prepare_output_schema(schema)
    assert prepared["title"] == "ResearchAnswer"
    llm = ChatOpenAI(model="gpt-5.4-mini", api_key="sk-test")  # type: ignore[arg-type]
    llm.with_structured_output(prepared)  # must not raise


def test_run_default_schema_assembles_response(tmp_path: Path) -> None:
    corpus = build_tiny_corpus(tmp_path)
    factory = cast(Callable[[], BaseChatModel], _fake_factory)
    service = ResearchService(corpus=corpus, llm_factory=factory)

    result = service.run(ResearchRequest(query="What was the gross NPA?"))

    assert result.schema_used == "default"
    assert result.answer["summary"] == "NPA 2.45%."
    assert result.iterations_used == 1  # one verify call
    assert result.citations and result.citations[0].page_id == 1
    assert 1 in result.pages_consulted


def test_run_bad_custom_schema_raises_before_llm(tmp_path: Path) -> None:
    corpus = build_tiny_corpus(tmp_path)

    def exploding_factory() -> BaseChatModel:  # must never be called
        raise AssertionError("llm_factory should not run when schema is invalid")

    service = ResearchService(corpus=corpus, llm_factory=exploding_factory)
    with pytest.raises(BadRequestError):
        service.run(
            ResearchRequest(query="anything here", output_schema={"type": "array"})
        )
