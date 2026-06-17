"""Application lifespan: build the in-memory corpus once at startup.

The `CorpusStore` is expensive to build (read + tokenize + index every page) but
cheap to share, so it is constructed once here and stashed on `app.state`. The
DI provider in `app.api.v1.dependencies` hands it to request handlers read-only.
"""

from __future__ import annotations

from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.core.config import settings
from app.core.logging import get_logger
from app.services.corpus_store import CorpusStore

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None]:
    """Load the corpus on startup; nothing to release on shutdown."""

    logger.info("Loading corpus from %s", settings.corpus_dir)
    app.state.corpus = CorpusStore.from_dir(settings.corpus_dir)
    logger.info("Corpus ready: %d pages", len(app.state.corpus))
    yield


__all__ = ["lifespan"]
