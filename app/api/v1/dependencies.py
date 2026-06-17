"""FastAPI dependency providers for the research feature.

`get_corpus_store` hands out the startup-built corpus (read-only); `make_llm` is
the per-request LLM factory; `get_research_service` wires them into a service.
"""

from __future__ import annotations

from typing import cast

from fastapi import Request
from langchain_core.language_models import BaseChatModel
from langchain_openai import ChatOpenAI

from app.core.config import settings
from app.services.corpus_store import CorpusStore
from app.services.research_service import ResearchService


def get_corpus_store(request: Request) -> CorpusStore:
    """Return the corpus built once at startup and stashed on app.state."""

    return cast(CorpusStore, request.app.state.corpus)


def make_llm() -> BaseChatModel:
    """Build a ChatOpenAI client. Falls back to the OPENAI_API_KEY env var."""

    return ChatOpenAI(
        model=settings.openai_model,
        api_key=settings.openai_api_key or None,  # type: ignore[arg-type]
        timeout=60,
        max_retries=2,
    )


def get_research_service(request: Request) -> ResearchService:
    """Provide a `ResearchService` bound to the shared corpus and LLM factory."""

    return ResearchService(corpus=get_corpus_store(request), llm_factory=make_llm)


__all__ = ["get_corpus_store", "make_llm", "get_research_service"]
