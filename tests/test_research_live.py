"""Live end-to-end smoke test against OpenAI + the real DRHP corpus.

Skipped unless OPENAI_API_KEY is set. This is the real evaluation: it runs the
full agent over the 736-page prospectus and checks the answer is grounded.

Run it with:  OPENAI_API_KEY=sk-... uv run pytest tests/test_research_live.py -v -s
"""

from __future__ import annotations

import os

import pytest

from app.api.v1.dependencies import make_llm
from app.core.config import settings
from app.schemas.research import ResearchRequest
from app.services.corpus_store import CorpusStore
from app.services.research_service import ResearchService

pytestmark = pytest.mark.skipif(
    not os.getenv("OPENAI_API_KEY") and not settings.openai_api_key,
    reason="OPENAI_API_KEY not set; skipping live OpenAI test",
)


def test_live_default_report() -> None:
    corpus = CorpusStore.from_dir(settings.corpus_dir)
    service = ResearchService(corpus=corpus, llm_factory=make_llm)

    result = service.run(
        ResearchRequest(
            query="What is the company name and what was its gross NPA? "
            "Summarize the top risk factors."
        )
    )

    assert result.schema_used == "default"
    assert result.answer.get("summary")
    assert result.citations, "expected at least one grounded citation"
    assert result.pages_consulted


def test_live_custom_schema() -> None:
    corpus = CorpusStore.from_dir(settings.corpus_dir)
    service = ResearchService(corpus=corpus, llm_factory=make_llm)

    schema = {
        "type": "object",
        "properties": {
            "company": {"type": "string"},
            "gross_npa_pct": {"type": ["number", "null"]},
            "top_risks": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["company", "gross_npa_pct", "top_risks"],
    }
    result = service.run(
        ResearchRequest(
            query="Give the company name, latest gross NPA %, and top risks.",
            output_schema=schema,
        )
    )

    assert result.schema_used == "custom"
    assert "company" in result.answer
    assert "top_risks" in result.answer
