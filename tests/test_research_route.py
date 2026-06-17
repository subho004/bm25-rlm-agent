"""API tests for /research/query with the service dependency overridden."""

from __future__ import annotations

from collections.abc import Iterator

import pytest
from httpx import AsyncClient

from app.api.v1.dependencies import get_research_service
from app.schemas.research import Citation, ResearchResponse
from main import app


class _StubService:
    def run(self, payload: object) -> ResearchResponse:
        return ResearchResponse(
            answer={"summary": "stub answer"},
            citations=[Citation(page_id=1, quote="q", why="w")],
            pages_consulted=[1],
            research_rounds=1,
            iterations_used=2,
            schema_used="default",
        )


@pytest.fixture
def override_service() -> Iterator[None]:
    app.dependency_overrides[get_research_service] = lambda: _StubService()
    yield
    app.dependency_overrides.pop(get_research_service, None)


@pytest.mark.asyncio
async def test_research_query_returns_wrapped_result(
    client: AsyncClient, override_service: None
) -> None:
    resp = await client.post("/research/query", json={"query": "What was the gross NPA?"})

    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "success"
    assert body["message"] == "Research complete"
    assert body["data"]["answer"] == {"summary": "stub answer"}
    assert body["data"]["citations"][0]["page_id"] == 1
    assert body["data"]["research_rounds"] == 1
    assert "time_taken_seconds" in body["data"]


@pytest.mark.asyncio
async def test_research_query_rejects_too_short_query(
    client: AsyncClient, override_service: None
) -> None:
    resp = await client.post("/research/query", json={"query": "x"})

    assert resp.status_code == 422
    assert resp.json()["status"] == "error"
