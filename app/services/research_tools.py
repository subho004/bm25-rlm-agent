"""Research tools (search / read / verify) and the per-request evidence store.

The tools close over a request-scoped `CorpusStore` and `EvidenceStore` (no
globals → safe under concurrency) and are bound to the agent model in the graph.
`verify` is LLM-judged: it re-reads the page and asks the model whether a claim is
grounded, appending the supporting quote to the evidence store only when it is.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.tools import BaseTool, tool
from pydantic import BaseModel, Field

from app.core.logging import get_logger
from app.services.corpus_store import CorpusStore

logger = get_logger(__name__)

# Cap the page text fed to the verifier to keep token use bounded.
_VERIFY_CHAR_LIMIT = 8000


@dataclass
class Evidence:
    """A grounded quote pulled from a page, with why it matters."""

    page_id: int
    quote: str
    why: str


@dataclass
class EvidenceStore:
    """Per-request accumulator for evidence, consulted pages, and tool usage."""

    _items: list[Evidence] = field(default_factory=list)
    _consulted: set[int] = field(default_factory=set)
    tool_calls: int = 0

    def add(self, page_id: int, quote: str, why: str) -> None:
        key = (page_id, quote.strip())
        if any((e.page_id, e.quote.strip()) == key for e in self._items):
            return
        self._items.append(Evidence(page_id=page_id, quote=quote.strip(), why=why.strip()))

    def mark_consulted(self, page_id: int) -> None:
        self._consulted.add(page_id)

    @property
    def items(self) -> list[Evidence]:
        return list(self._items)

    @property
    def consulted_pages(self) -> list[int]:
        return sorted(self._consulted)


class _VerifyVerdict(BaseModel):
    """Structured verdict returned by the LLM-judged `verify` tool."""

    supported: bool = Field(description="True only if the claim is grounded in the page.")
    quote: str = Field(
        default="",
        description="Exact supporting sentence from the page, or empty if unsupported.",
    )


def build_tools(
    corpus: CorpusStore,
    evidence: EvidenceStore,
    verify_llm: BaseChatModel,
    default_top_k: int,
) -> list[BaseTool]:
    """Construct the agent's tools bound to this request's corpus/evidence."""

    verifier = verify_llm.with_structured_output(_VerifyVerdict)

    @tool
    def search(query: str, top_k: int | None = None) -> list[dict[str, Any]]:
        """Keyword-search the document corpus. Returns the best-matching pages as
        {page_id, score, snippet}. Use focused queries; call repeatedly with
        different terms to cover sub-questions."""

        evidence.tool_calls += 1
        hits = corpus.search(query, top_k or default_top_k)
        return [
            {"page_id": h.page_id, "score": round(h.score, 2), "snippet": h.snippet}
            for h in hits
        ]

    @tool
    def read(page_id: int) -> str:
        """Read the full markdown text of one page by its page_id (from search
        results). Use this before quoting or verifying anything from a page."""

        evidence.tool_calls += 1
        page = corpus.get_page(page_id)
        evidence.mark_consulted(page_id)
        return page.raw_text

    @tool
    def verify(page_id: int, claim: str) -> dict[str, Any]:
        """Check whether `claim` is actually supported by page `page_id`. On
        success the exact supporting quote is recorded as evidence. Verify every
        fact before relying on it."""

        evidence.tool_calls += 1
        page = corpus.get_page(page_id)
        evidence.mark_consulted(page_id)
        verdict = verifier.invoke(
            [
                (
                    "system",
                    "You check whether a claim is directly supported by the page "
                    "text. Return supported=true ONLY if the page explicitly backs "
                    "the claim, and give the exact supporting sentence as the quote.",
                ),
                (
                    "human",
                    f"PAGE {page_id}:\n{page.raw_text[:_VERIFY_CHAR_LIMIT]}\n\n"
                    f"CLAIM: {claim}",
                ),
            ]
        )
        assert isinstance(verdict, _VerifyVerdict)  # noqa: S101 - structured output contract
        if verdict.supported and verdict.quote.strip():
            evidence.add(page_id=page_id, quote=verdict.quote, why=claim)
        return {"supported": verdict.supported, "quote": verdict.quote}

    return [search, read, verify]


__all__ = ["Evidence", "EvidenceStore", "build_tools"]
