import httpx

from backend.config import Settings
from backend.llm.mock_provider import MockLLMProvider
from backend.main import create_app


def make_client():
    settings = Settings(omai_api_key="secret")
    app = create_app(settings=settings, provider=MockLLMProvider())
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://test",
    )


async def test_missing_key_is_rejected():
    async with make_client() as client:
        response = await client.post("/chat", json={"prompt": "Hi"})

    assert response.status_code == 401


async def test_wrong_key_is_rejected():
    async with make_client() as client:
        response = await client.post(
            "/tasks",
            json={"task": "Hi"},
            headers={"X-API-Key": "wrong"},
        )

    assert response.status_code == 401


async def test_correct_key_is_accepted_and_health_is_open():
    async with make_client() as client:
        ok = await client.post(
            "/chat",
            json={"prompt": "Hi"},
            headers={"X-API-Key": "secret"},
        )
        health = await client.get("/health")

    assert ok.status_code == 200
    assert health.status_code == 200