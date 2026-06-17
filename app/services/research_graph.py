"""The deep-research agent as a LangGraph state machine.

Flow: ``plan -> act <-> tools`` (inner ReAct loop) ``-> reflect`` (gap analysis)
which either loops back to ``act`` for more model-chosen searches or proceeds to
``synthesize`` (structured JSON). Two caps keep it bounded: ``max_iterations``
(tool turns per round) and ``max_rounds`` (reflect<->act loops).

All per-request state (corpus, evidence, llm, schema, caps) is captured via the
builder's closures, so the graph itself stays a pure description of control flow.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated, Any, TypedDict

from jsonschema import Draft202012Validator
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage
from langchain_core.tools import BaseTool
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode
from pydantic import BaseModel, Field

from app.core.logging import get_logger
from app.services.research_tools import EvidenceStore

logger = get_logger(__name__)

# Cap how many validation errors we surface back to the model on a repair pass.
_MAX_REPAIR_ERRORS = 12

_PROMPT_DIR = Path(__file__).resolve().parent.parent / "prompts"


def _load_prompt(name: str) -> str:
    return (_PROMPT_DIR / name).read_text(encoding="utf-8")


_AGENT_SYS = _load_prompt("agent_system.md")
_PLANNER_SYS = _load_prompt("planner_system.md")
_REFLECT_SYS = _load_prompt("reflect_system.md")
_SYNTH_SYS = _load_prompt("synthesis_system.md")


class _Plan(BaseModel):
    sub_questions: list[str] = Field(default_factory=list)
    search_terms: list[str] = Field(default_factory=list)


class _Reflection(BaseModel):
    enough: bool
    missing: list[str] = Field(default_factory=list)
    next_searches: list[str] = Field(default_factory=list)


class ResearchState(TypedDict, total=False):
    """LangGraph channel state for one research run."""

    query: str
    plan: list[str]
    messages: Annotated[list[AnyMessage], add_messages]
    round: int  # reflect<->act loops executed so far
    inner_steps: int  # tool-calling turns in the current round
    gaps: list[str]
    route: str  # set by reflect: "act" | "synth"
    answer: dict[str, Any]


def _evidence_digest(evidence: EvidenceStore) -> str:
    items = evidence.items
    if not items:
        return "(no evidence gathered yet)"
    return "\n".join(f"[page {e.page_id}] {e.quote} — (relevant to: {e.why})" for e in items)


def _schema_errors(instance: Any, schema: dict[str, Any]) -> list[str]:
    """Return human-readable JSON-Schema validation errors (empty if valid)."""

    validator = Draft202012Validator(schema)
    errors = sorted(validator.iter_errors(instance), key=lambda e: list(e.path))
    messages: list[str] = []
    for err in errors[:_MAX_REPAIR_ERRORS]:
        location = "/".join(str(p) for p in err.path) or "(root)"
        messages.append(f"at '{location}': {err.message}")
    return messages


def build_research_graph(
    *,
    llm: BaseChatModel,
    tools: list[BaseTool],
    evidence: EvidenceStore,
    target_schema: Any,
    max_iterations: int,
    max_rounds: int,
) -> CompiledStateGraph:
    """Compile a research graph bound to one request's llm/tools/evidence/schema."""

    planner = llm.with_structured_output(_Plan)
    agent = llm.bind_tools(tools)
    reflector = llm.with_structured_output(_Reflection)
    # Default (function-calling) structured output: tolerant of arbitrary
    # caller-supplied JSON schemas, unlike strict json_schema mode.
    synthesizer = llm.with_structured_output(target_schema)
    tool_node = ToolNode(tools)

    def plan_node(state: ResearchState) -> dict[str, Any]:
        plan = planner.invoke([("system", _PLANNER_SYS), ("human", state["query"])])
        assert isinstance(plan, _Plan)  # noqa: S101 - structured output contract
        sub_qs = "\n".join(f"- {q}" for q in plan.sub_questions) or "- (none)"
        terms = ", ".join(plan.search_terms) or "(derive your own)"
        human = (
            "Research the following query using your tools, then stop and summarize.\n\n"
            f"QUERY:\n{state['query']}\n\n"
            f"SUB-QUESTIONS:\n{sub_qs}\n\n"
            f"SUGGESTED SEARCH TERMS: {terms}\n\nBegin."
        )
        return {
            "plan": plan.sub_questions,
            "messages": [SystemMessage(_AGENT_SYS), HumanMessage(human)],
            "round": 0,
            "inner_steps": 0,
        }

    def act_node(state: ResearchState) -> dict[str, Any]:
        ai = agent.invoke(state["messages"])
        return {"messages": [ai], "inner_steps": state.get("inner_steps", 0) + 1}

    def route_after_act(state: ResearchState) -> str:
        # Always answer pending tool calls — leaving an AIMessage with unanswered
        # tool_calls in history is rejected by the API. The iteration cap is
        # enforced after tools run (route_after_tools), where history is valid.
        last = state["messages"][-1]
        if getattr(last, "tool_calls", None):
            return "tools"
        return "reflect"

    def route_after_tools(state: ResearchState) -> str:
        # Tool results are now in history (tool_calls answered). Stop the inner
        # ReAct loop once this round's tool-call budget is spent.
        if state.get("inner_steps", 0) >= max_iterations:
            return "reflect"
        return "act"

    def reflect_node(state: ResearchState) -> dict[str, Any]:
        digest = _evidence_digest(evidence)
        plan_txt = "\n".join(f"- {q}" for q in state.get("plan", [])) or "(none)"
        refl = reflector.invoke(
            [
                ("system", _REFLECT_SYS),
                (
                    "human",
                    f"QUERY:\n{state['query']}\n\nPLAN:\n{plan_txt}\n\n"
                    f"EVIDENCE GATHERED:\n{digest}",
                ),
            ]
        )
        assert isinstance(refl, _Reflection)  # noqa: S101 - structured output contract
        next_round = state.get("round", 0) + 1
        if refl.enough or next_round >= max_rounds:
            return {"gaps": refl.missing, "route": "synth", "round": state.get("round", 0)}

        searches = ", ".join(refl.next_searches) or "broaden your search terms"
        missing = "; ".join(refl.missing) or "key details"
        nudge = HumanMessage(
            "The evidence so far is insufficient. "
            f"Still missing: {missing}. "
            f"Run these searches next and verify what you find: {searches}. "
            "Continue researching."
        )
        return {
            "gaps": refl.missing,
            "route": "act",
            "round": next_round,
            "inner_steps": 0,
            "messages": [nudge],
        }

    def _synthesize(messages: list[Any]) -> dict[str, Any]:
        result = synthesizer.invoke(messages)
        return result.model_dump() if isinstance(result, BaseModel) else result

    def synthesize_node(state: ResearchState) -> dict[str, Any]:
        digest = _evidence_digest(evidence)
        answer = _synthesize(
            [
                ("system", _SYNTH_SYS),
                (
                    "human",
                    f"QUERY:\n{state['query']}\n\nVERIFIED EVIDENCE:\n{digest}\n\n"
                    "Produce the final answer as a JSON object matching the schema.",
                ),
            ]
        )

        # Validate against the caller's schema and, on failure, attempt exactly one
        # repair pass that feeds the concrete errors back to the model. (Only dict
        # schemas are validated here; Pydantic targets are validated on construction.)
        if isinstance(target_schema, dict):
            errors = _schema_errors(answer, target_schema)
            if errors:
                logger.info("Synthesis failed schema validation; repairing: %s", errors)
                answer = _synthesize(
                    [
                        ("system", _SYNTH_SYS),
                        (
                            "human",
                            f"QUERY:\n{state['query']}\n\nVERIFIED EVIDENCE:\n{digest}\n\n"
                            "Your previous JSON did not satisfy the schema. Fix exactly "
                            "these errors and return corrected JSON:\n"
                            + "\n".join(f"- {e}" for e in errors)
                            + "\n\nPREVIOUS JSON:\n"
                            + json.dumps(answer, ensure_ascii=False),
                        ),
                    ]
                )
                remaining = _schema_errors(answer, target_schema)
                if remaining:
                    logger.warning(
                        "Answer still violates schema after repair: %s", remaining
                    )
        return {"answer": answer}

    graph = StateGraph(ResearchState)
    graph.add_node("plan", plan_node)
    graph.add_node("act", act_node)
    graph.add_node("tools", tool_node)
    graph.add_node("reflect", reflect_node)
    graph.add_node("synthesize", synthesize_node)

    graph.add_edge(START, "plan")
    graph.add_edge("plan", "act")
    graph.add_conditional_edges(
        "act", route_after_act, {"tools": "tools", "reflect": "reflect"}
    )
    graph.add_conditional_edges(
        "tools", route_after_tools, {"act": "act", "reflect": "reflect"}
    )
    graph.add_conditional_edges(
        "reflect", lambda s: s["route"], {"act": "act", "synth": "synthesize"}
    )
    graph.add_edge("synthesize", END)
    return graph.compile()


__all__ = ["ResearchState", "build_research_graph"]
