import json

import httpx

from backend.config import Settings
from backend.llm.mock_provider import MockLLMProvider
from backend.main import create_app


async def test_stream_sends_one_line_per_agent():
    app = create_app(settings=Settings(), provider=MockLLMProvider())

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://test",
    ) as client:
        response = await client.post("/tasks/stream", json={"task": "Study X"})

    lines = [json.loads(line) for line in response.text.splitlines()]

    assert [line["agent"] for line in lines] == [
        "analysis", "critic", "analysis", "report"
    ]