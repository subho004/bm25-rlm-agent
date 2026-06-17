"""In-memory corpus index — the SQLite/FTS5 replacement.

Loads the markdown corpus once at startup, builds a pure-Python BM25 index
(`rank-bm25`), and exposes read-only `search` / `get_page` access. The store is
immutable after construction, so it is safe to share read-only across concurrent
requests without locking.

This plays the "repository" role for the research feature (data access only — no
business logic, no HTTP types); it lives under `services/` because the project has
no database for it to sit in `repositories/`.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from pathlib import Path

from rank_bm25 import BM25Okapi

from app.core.exceptions import NotFoundError
from app.core.logging import get_logger
from utils.markdown_clean import clean_for_index, tokenize

logger = get_logger(__name__)

# Filenames look like ``DRHP_AFSL_page_42.md`` — capture the page number.
_PAGE_NUM_RE = re.compile(r"_page_(\d+)\.md$", re.IGNORECASE)

# Half-width (chars) of the snippet window returned by `search`.
_SNIPPET_RADIUS = 150


@dataclass(frozen=True)
class Page:
    """A single corpus page. ``raw_text`` is served to readers verbatim."""

    page_id: int
    filename: str
    raw_text: str
    clean_text: str


@dataclass(frozen=True)
class SearchHit:
    """A BM25 match: the page, its relevance score, and a context snippet."""

    page_id: int
    score: float
    snippet: str


def _page_id_from_filename(filename: str) -> int | None:
    match = _PAGE_NUM_RE.search(filename)
    return int(match.group(1)) if match else None


def _snippet(clean_text: str, query_tokens: list[str]) -> str:
    """Return a ~300-char window of ``clean_text`` around the first query hit."""

    lowered = clean_text.lower()
    best = -1
    for token in query_tokens:
        pos = lowered.find(token)
        if pos != -1 and (best == -1 or pos < best):
            best = pos
    if best == -1:
        return clean_text[: _SNIPPET_RADIUS * 2].strip()
    start = max(0, best - _SNIPPET_RADIUS)
    end = min(len(clean_text), best + _SNIPPET_RADIUS)
    prefix = "…" if start > 0 else ""
    suffix = "…" if end < len(clean_text) else ""
    return f"{prefix}{clean_text[start:end].strip()}{suffix}"


class CorpusStore:
    """Immutable in-memory corpus with a BM25 keyword index."""

    def __init__(self, pages: list[Page], bm25: BM25Okapi) -> None:
        self._pages = pages
        self._bm25 = bm25
        self._by_id: dict[int, Page] = {p.page_id: p for p in pages}

    @classmethod
    def from_dir(cls, corpus_dir: str | Path) -> "CorpusStore":
        """Load every ``*.md`` page under ``corpus_dir`` and build the index."""

        start = time.perf_counter()
        directory = Path(corpus_dir)
        if not directory.is_dir():
            raise NotFoundError(f"Corpus directory not found: {directory}")

        pages: list[Page] = []
        tokenized: list[list[str]] = []
        for path in sorted(directory.glob("*.md")):
            page_id = _page_id_from_filename(path.name)
            if page_id is None:
                logger.warning("Skipping unparseable corpus file: %s", path.name)
                continue
            raw = path.read_text(encoding="utf-8")
            clean = clean_for_index(raw)
            pages.append(
                Page(
                    page_id=page_id,
                    filename=path.name,
                    raw_text=raw,
                    clean_text=clean,
                )
            )
            tokenized.append(tokenize(clean))

        if not pages:
            raise NotFoundError(f"No markdown pages found in: {directory}")

        bm25 = BM25Okapi(tokenized)
        logger.info(
            "Corpus loaded: %d pages in %.3fs", len(pages), time.perf_counter() - start
        )
        return cls(pages, bm25)

    def search(self, query: str, top_k: int) -> list[SearchHit]:
        """Return the ``top_k`` highest-scoring pages for ``query`` (desc)."""

        query_tokens = tokenize(query)
        if not query_tokens:
            return []
        scores = self._bm25.get_scores(query_tokens)
        ranked = sorted(
            range(len(self._pages)), key=lambda i: scores[i], reverse=True
        )
        hits: list[SearchHit] = []
        for idx in ranked[:top_k]:
            if scores[idx] <= 0:
                break
            page = self._pages[idx]
            hits.append(
                SearchHit(
                    page_id=page.page_id,
                    score=float(scores[idx]),
                    snippet=_snippet(page.clean_text, query_tokens),
                )
            )
        return hits

    def get_page(self, page_id: int) -> Page:
        """Return the page with ``page_id`` or raise ``NotFoundError``."""

        page = self._by_id.get(page_id)
        if page is None:
            raise NotFoundError(f"Page {page_id} not found in corpus")
        return page

    def __len__(self) -> int:
        return len(self._pages)


__all__ = ["Page", "SearchHit", "CorpusStore"]
