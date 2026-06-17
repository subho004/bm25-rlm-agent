"""Pydantic DTOs for the research feature.

`ResearchRequest` is the validated input; `ResearchResponse` is the wrapped
output (itself nested inside the standard `APIResponse` envelope). The inner
`answer` is a free-form object that conforms either to the caller's
`output_schema` or to the built-in `DefaultReport` schema.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from app.core.config import settings


class ResearchRequest(BaseModel):
    """A research query plus optional output-shaping controls."""

    query: str = Field(min_length=3, max_length=settings.max_query_chars)
    output_schema: dict[str, Any] | None = Field(
        default=None,
        description="Optional JSON Schema (object root) the answer must conform to.",
    )
    top_k: int = Field(default=settings.default_top_k, ge=1, le=20)
    max_iterations: int = Field(
        default=settings.max_agent_iterations,
        ge=1,
        le=settings.max_agent_iterations,
        description="Per-request cap on tool calls within one research round.",
    )
    max_rounds: int = Field(
        default=settings.max_research_rounds,
        ge=1,
        le=settings.max_research_rounds,
        description="Per-request cap on reflect<->act deep-research loops.",
    )


class Citation(BaseModel):
    """A single piece of grounding evidence backing the answer."""

    page_id: int
    quote: str
    why: str


class Figure(BaseModel):
    """A labelled numeric/textual datapoint with its source page."""

    label: str
    value: str
    page_id: int | None = None


class DefaultReport(BaseModel):
    """Built-in answer schema used when the caller supplies no `output_schema`."""

    summary: str
    key_findings: list[str] = Field(default_factory=list)
    figures: list[Figure] = Field(default_factory=list)
    confidence: Literal["high", "medium", "low"] = "low"
    unanswered: list[str] = Field(default_factory=list)


class ResearchResponse(BaseModel):
    """The research result plus run telemetry."""

    answer: dict[str, Any]
    citations: list[Citation] = Field(default_factory=list)
    pages_consulted: list[int] = Field(default_factory=list)
    research_rounds: int = 0
    iterations_used: int = 0
    gaps_remaining: list[str] = Field(default_factory=list)
    schema_used: Literal["custom", "default"] = "default"
    time_taken_seconds: float = 0.0


__all__ = [
    "ResearchRequest",
    "Citation",
    "Figure",
    "DefaultReport",
    "ResearchResponse",
]
