"""Research routes.

Exposes the deep-research endpoint: validate input → run the agent service in a
worker thread (the graph does blocking LLM I/O) → wrap in the standard response.
No auth — demo/local use.
"""

from __future__ import annotations

from fastapi import APIRouter, Depends
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool

from app.api.v1.dependencies import get_research_service
from app.schemas.research import ResearchRequest
from app.services.research_service import ResearchService
from utils.response import success_response

router = APIRouter(prefix="/research", tags=["research"])


@router.post("/query")
async def research_query(
    payload: ResearchRequest,
    service: ResearchService = Depends(get_research_service),
) -> JSONResponse:
    """Research the corpus for `payload.query` and return a structured JSON answer."""

    result = await run_in_threadpool(service.run, payload)
    return success_response(data=result, message="Research complete")


__all__ = ["router"]
