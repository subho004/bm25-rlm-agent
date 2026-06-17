"""Unit tests for the in-memory corpus store."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.core.exceptions import NotFoundError
from app.services.corpus_store import CorpusStore


def _make_corpus(tmp_path: Path) -> CorpusStore:
    d = tmp_path / "c"
    d.mkdir()
    (d / "DOC_page_0.md").write_text("Acme Microfinance overview.", encoding="utf-8")
    (d / "DOC_page_1.md").write_text(
        "Gross NPA was 2.45% and AUM was 18,500 million.", encoding="utf-8"
    )
    (d / "DOC_page_2.md").write_text("Risk factors and RBI regulation.", encoding="utf-8")
    return CorpusStore.from_dir(d)


def test_from_dir_loads_all_pages(tmp_path: Path) -> None:
    corpus = _make_corpus(tmp_path)
    assert len(corpus) == 3
    assert corpus.get_page(1).filename == "DOC_page_1.md"


def test_search_ranks_relevant_page_first(tmp_path: Path) -> None:
    corpus = _make_corpus(tmp_path)
    hits = corpus.search("gross NPA", top_k=3)
    assert hits
    assert hits[0].page_id == 1
    assert "NPA" in hits[0].snippet


def test_search_empty_query_returns_nothing(tmp_path: Path) -> None:
    corpus = _make_corpus(tmp_path)
    assert corpus.search("   ", top_k=3) == []


def test_search_respects_top_k(tmp_path: Path) -> None:
    corpus = _make_corpus(tmp_path)
    hits = corpus.search("Acme NPA RBI", top_k=1)
    assert len(hits) <= 1


def test_get_page_missing_raises(tmp_path: Path) -> None:
    corpus = _make_corpus(tmp_path)
    with pytest.raises(NotFoundError):
        corpus.get_page(999)


def test_from_dir_missing_directory_raises(tmp_path: Path) -> None:
    with pytest.raises(NotFoundError):
        CorpusStore.from_dir(tmp_path / "does-not-exist")


def test_from_dir_empty_directory_raises(tmp_path: Path) -> None:
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(NotFoundError):
        CorpusStore.from_dir(empty)
