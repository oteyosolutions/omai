import httpx

from backend.agents.pipeline import build_pipeline
from backend.llm.mock_provider import MockLLMProvider
from backend.llm.retry import RetryTransport
from backend.search import TavilySearch

SOURCE = {"title": "T", "url": "https://example.com", "content": "C"}


class FakeSearch:
    async def search(self, query):
        return [SOURCE]


async def test_research_runs_first_and_lists_sources():
    pipeline = build_pipeline(MockLLMProvider(), "m", FakeSearch())
    state = await pipeline.run("Study X")

    assert state.results[0].agent == "research"
    assert "https://example.com" in state.results[0].content
    assert len(state.results) == 5


async def test_tavily_keyless_search():
    def handler(request):
        assert request.headers["X-Tavily-Access-Mode"] == "keyless"
        return httpx.Response(200, json={"results": [SOURCE]})

    search = TavilySearch(transport=httpx.MockTransport(handler))

    assert await search.search("x") == [SOURCE]


async def test_retry_after_429():
    replies = iter([
        httpx.Response(429, headers={"retry-after": "0"}),
        httpx.Response(200),
    ])
    transport = RetryTransport(httpx.MockTransport(lambda r: next(replies)))

    async with httpx.AsyncClient(transport=transport) as client:
        response = await client.get("http://test")

    assert response.status_code == 200