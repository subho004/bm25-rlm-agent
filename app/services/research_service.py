"""Orchestration for the research feature.

Thin layer: validate the request's output schema, wire a per-request evidence
store + tools + LangGraph graph, run it, and assemble the `ResearchResponse`
(answer + citations + telemetry). No tool logic lives here.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any, Literal

from langchain_core.language_models import BaseChatModel
from openai import OpenAIError

from app.core.exceptions import AppError, BadRequestError, ServiceUnavailableError
from app.core.logging import get_logger
from app.schemas.research import Citation, DefaultReport, ResearchRequest, ResearchResponse
from app.services.corpus_store import CorpusStore
from app.services.research_graph import build_research_graph
from app.services.research_tools import EvidenceStore, build_tools

logger = get_logger(__name__)


def _validate_output_schema(schema: dict[str, Any]) -> None:
    """Reject schemas that are not a JSON object at the root (required by OpenAI)."""

    declared = schema.get("type")
    if declared is not None and declared != "object":
        raise BadRequestError("output_schema must have a JSON object root (type 'object').")
    if declared is None and "properties" not in schema:
        raise BadRequestError("output_schema must describe an object with properties.")


def _prepare_output_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Make a caller schema usable as a structured-output target.

    LangChain uses a JSON schema's top-level ``title`` as the generated function
    name, which must exist and be a valid identifier. Callers rarely supply one, so
    we force a known-safe title (overriding any caller-provided one for the function
    name) while leaving the rest of the schema untouched.
    """

    return {**schema, "title": "ResearchAnswer"}


class ResearchService:
    """Runs a research query end-to-end over the in-memory corpus."""

    def __init__(
        self, corpus: CorpusStore, llm_factory: Callable[[], BaseChatModel]
    ) -> None:
        self._corpus = corpus
        self._llm_factory = llm_factory

    def run(self, request: ResearchRequest) -> ResearchResponse:
        target_schema: Any
        schema_used: Literal["custom", "default"]
        if request.output_schema is not None:
            _validate_output_schema(request.output_schema)
            target_schema = _prepare_output_schema(request.output_schema)
            schema_used = "custom"
        else:
            target_schema = DefaultReport
            schema_used = "default"

        evidence = EvidenceStore()
        llm = self._llm_factory()
        tools = build_tools(
            corpus=self._corpus,
            evidence=evidence,
            verify_llm=llm,
            default_top_k=request.top_k,
        )
        graph = build_research_graph(
            llm=llm,
            tools=tools,
            evidence=evidence,
            target_schema=target_schema,
            max_iterations=request.max_iterations,
            max_rounds=request.max_rounds,
        )
        # Bound graph steps generously above the configured caps so the loop, not
        # LangGraph's recursion guard, is what stops a run.
        recursion_limit = request.max_rounds * (request.max_iterations * 2 + 4) + 10

        logger.info(
            "Research start: query_len=%d schema=%s top_k=%d",
            len(request.query),
            schema_used,
            request.top_k,
        )
        start = time.perf_counter()
        try:
            final = graph.invoke(
                {"query": request.query, "round": 0, "inner_steps": 0},
                config={"recursion_limit": recursion_limit},
            )
        except AppError:
            raise
        except OpenAIError as exc:
            logger.exception("OpenAI call failed during research")
            raise ServiceUnavailableError("Upstream language model is unavailable.") from exc

        elapsed = time.perf_counter() - start
        citations = [
            Citation(page_id=e.page_id, quote=e.quote, why=e.why) for e in evidence.items
        ]
        logger.info(
            "Research done: rounds=%d tool_calls=%d evidence=%d in %.2fs",
            final.get("round", 0),
            evidence.tool_calls,
            len(citations),
            elapsed,
        )
        return ResearchResponse(
            answer=final.get("answer") or {},
            citations=citations,
            pages_consulted=evidence.consulted_pages,
            research_rounds=int(final.get("round", 0)),
            iterations_used=evidence.tool_calls,
            gaps_remaining=list(final.get("gaps", [])),
            schema_used=schema_used,
            time_taken_seconds=round(elapsed, 2),
        )


__all__ = ["ResearchService"]
