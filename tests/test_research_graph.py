"""Integration test for the LangGraph research flow using a scripted fake model.

Exercises plan -> act -> tools -> act ... -> reflect -> synthesize end-to-end
against a real corpus and real tools, with no network calls.
"""

from __future__ import annotations

from pathlib import Path
from typing import cast

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage

from app.schemas.research import DefaultReport
from app.services.research_graph import _Plan, _Reflection, build_research_graph
from app.services.research_tools import EvidenceStore, _VerifyVerdict, build_tools
from tests.fakes import FakeChatModel, build_tiny_corpus


def _tool_call(name: str, args: dict, call_id: str) -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[{"name": name, "args": args, "id": call_id, "type": "tool_call"}],
    )


def _make_fake() -> FakeChatModel:
    return FakeChatModel(
        agent_messages=[
            _tool_call("search", {"query": "gross NPA"}, "c1"),
            _tool_call("read", {"page_id": 1}, "c2"),
            _tool_call("verify", {"page_id": 1, "claim": "Gross NPA was 2.45%"}, "c3"),
            AIMessage(content="Found the gross NPA figure."),
        ],
        plan=_Plan(sub_questions=["What was gross NPA?"], search_terms=["gross NPA"]),
        reflection=_Reflection(enough=True, missing=[], next_searches=[]),
        verdict=_VerifyVerdict(supported=True, quote="Gross NPA as at March 31, 2025 was 2.45%."),
        answer=DefaultReport(
            summary="Gross NPA was 2.45% as at March 31, 2025.",
            key_findings=["Gross NPA 2.45%"],
            confidence="high",
        ),
    )


def test_graph_runs_full_flow_and_collects_evidence(tmp_path: Path) -> None:
    corpus = build_tiny_corpus(tmp_path)
    evidence = EvidenceStore()
    fake = _make_fake()
    tools = build_tools(
        corpus=corpus, evidence=evidence, verify_llm=cast(BaseChatModel, fake), default_top_k=3
    )
    graph = build_research_graph(
        llm=cast(BaseChatModel, fake),
        tools=tools,
        evidence=evidence,
        target_schema=DefaultReport,
        max_iterations=15,
        max_rounds=5,
    )

    final = graph.invoke(
        {"query": "What was the gross NPA?", "round": 0, "inner_steps": 0},
        config={"recursion_limit": 50},
    )

    # The synthesized answer is surfaced as a dict.
    assert final["answer"]["summary"].startswith("Gross NPA was 2.45%")
    assert final["answer"]["confidence"] == "high"
    # The verify tool recorded grounded evidence and the page was consulted.
    assert len(evidence.items) == 1
    assert evidence.items[0].page_id == 1
    assert "2.45%" in evidence.items[0].quote
    assert 1 in evidence.consulted_pages
    # search + read + verify were each called once.
    assert evidence.tool_calls == 3


def test_graph_stops_at_round_cap_when_never_enough(tmp_path: Path) -> None:
    corpus = build_tiny_corpus(tmp_path)
    evidence = EvidenceStore()
    fake = _make_fake()
    # Reflection always says "not enough" -> the round cap must force synthesis.
    fake._reflection = _Reflection(
        enough=False, missing=["AUM"], next_searches=["AUM"]
    )
    tools = build_tools(
        corpus=corpus, evidence=evidence, verify_llm=cast(BaseChatModel, fake), default_top_k=3
    )
    graph = build_research_graph(
        llm=cast(BaseChatModel, fake),
        tools=tools,
        evidence=evidence,
        target_schema=DefaultReport,
        max_iterations=4,
        max_rounds=2,
    )

    final = graph.invoke(
        {"query": "What was the gross NPA and AUM?", "round": 0, "inner_steps": 0},
        config={"recursion_limit": 80},
    )

    assert "answer" in final
    assert final["round"] <= 2
    assert final["gaps"] == ["AUM"]
