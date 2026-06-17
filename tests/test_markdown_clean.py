"""Unit tests for the pure markdown helpers."""

from __future__ import annotations

from utils.markdown_clean import clean_for_index, tokenize


def test_clean_strips_anchors() -> None:
    raw = "<a id='abc-123'></a>\nHello world"
    assert clean_for_index(raw) == "Hello world"


def test_clean_unwraps_annotations_keeping_inner_text() -> None:
    raw = "Before <::logo: Acme stylized A::> after"
    cleaned = clean_for_index(raw)
    assert "logo: Acme stylized A" in cleaned
    assert "<::" not in cleaned and "::>" not in cleaned


def test_clean_strips_html_tags_but_keeps_cell_text() -> None:
    raw = "<table id='0-1'><tr><td>Gross NPA</td><td>2.45%</td></tr></table>"
    cleaned = clean_for_index(raw)
    assert "Gross NPA" in cleaned
    assert "2.45%" in cleaned
    assert "<table" not in cleaned


def test_clean_collapses_whitespace() -> None:
    assert clean_for_index("a\n\n\t  b   c") == "a b c"


def test_tokenize_lowercases_and_splits() -> None:
    assert tokenize("Gross NPA 2.45%") == ["gross", "npa", "2", "45"]


def test_tokenize_empty() -> None:
    assert tokenize("   ") == []
