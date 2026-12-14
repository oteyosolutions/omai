import httpx

from backend.agents.pipeline import build_pipeline
from backend.config import Settings
from backend.llm.mock_provider import MockLLMProvider
from backend.main import create_app


class RecordingProvider(MockLLMProvider):

    def __init__(self):
        self.requests = []

    async def generate(self, request):
        self.requests.append(request)
        response = await super().generate(request)
        response.content = f"output-{len(self.requests)}"
        return response


def make_client():
    app = create_app(settings=Settings(), provider=MockLLMProvider())
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://test",
    )


async def test_agents_share_results_in_order():
    provider = RecordingProvider()
    state = await build_pipeline(provider, "test-model").run("Study X")

    assert [r.agent for r in state.results] == [
        "analysis", "critic", "analysis", "report"
    ]
    assert "output-1" in provider.requests[1].prompt
    assert "output-2" in provider.requests[2].prompt
    assert state.final_output == "output-4"


async def test_tasks_endpoint():
    async with make_client() as client:
        response = await client.post("/tasks", json={"task": "Study X"})

    assert response.status_code == 200
    assert len(response.json()["results"]) == 4


async def test_empty_task_is_rejected():
    async with make_client() as client:
        response = await client.post("/tasks", json={"task": ""})

    assert response.status_code == 422