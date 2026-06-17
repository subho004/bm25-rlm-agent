"""Pure, stateless helpers for cleaning and tokenizing corpus markdown.

The DRHP pages carry two kinds of non-prose markup that hurt keyword search:

- block anchors:        ``<a id='<uuid>'></a>``
- annotation wrappers:  ``<::logo: Aarohan ... ::>`` (images, QR codes, logos)

`clean_for_index` strips the *wrappers* (keeping any human-readable text inside
annotations) so the BM25 index sees clean prose; `tokenize` produces the token
stream BM25 consumes. Neither function does I/O — both are trivially testable.
"""

from __future__ import annotations

import re

# ``<a id='...'></a>`` block anchors — dropped entirely (no searchable content).
_ANCHOR_RE = re.compile(r"<a\s+id=(['\"]).*?\1\s*>\s*</a>", re.IGNORECASE | re.DOTALL)

# ``<:: ... ::>`` annotation wrappers — keep the inner text, drop the markers.
_ANNOTATION_RE = re.compile(r"<::(.*?)::>", re.DOTALL)

# Remaining HTML tags (e.g. table markup) — keep the cell text, drop the tags.
_HTML_TAG_RE = re.compile(r"<[^>]+>")

# Collapse any run of whitespace (incl. newlines) to a single space.
_WS_RE = re.compile(r"\s+")

# A token is a run of word characters; we lowercase before splitting.
_TOKEN_RE = re.compile(r"[a-z0-9]+")


def clean_for_index(raw: str) -> str:
    """Return a cleaned, single-spaced version of ``raw`` markdown for indexing.

    Anchors are removed, annotation wrappers are unwrapped (inner text kept),
    residual HTML tags are stripped, and whitespace is collapsed.
    """

    text = _ANCHOR_RE.sub(" ", raw)
    text = _ANNOTATION_RE.sub(lambda m: f" {m.group(1)} ", text)
    text = _HTML_TAG_RE.sub(" ", text)
    return _WS_RE.sub(" ", text).strip()


def tokenize(text: str) -> list[str]:
    """Lowercase ``text`` and split into alphanumeric tokens for BM25."""

    return _TOKEN_RE.findall(text.lower())


__all__ = ["clean_for_index", "tokenize"]
