import httpx
import pytest

from backend.config import Settings
from backend.llm.factory import create_provider
from backend.llm.mock_provider import MockLLMProvider
from backend.llm.openai_compatible import OpenAICompatibleProvider
from backend.main import create_app


def make_client(provider):
    app = create_app(settings=Settings(), provider=provider)
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://test",
    )


async def test_health():
    async with make_client(MockLLMProvider()) as client:
        response = await client.get("/health")

    assert response.json() == {"status": "ok", "provider": "mock"}


async def test_chat_returns_response():
    async with make_client(MockLLMProvider()) as client:
        response = await client.post("/chat", json={"prompt": "Habari"})

    assert response.status_code == 200
    assert "Habari" in response.json()["content"]
    assert response.json()["model"] == "mock-model"


async def test_chat_rejects_empty_prompt():
    async with make_client(MockLLMProvider()) as client:
        response = await client.post("/chat", json={"prompt": ""})

    assert response.status_code == 422


async def test_chat_handles_provider_failure():
    provider = OpenAICompatibleProvider(
        api_key="test",
        base_url="http://llm.test/v1",
        model="test-model",
        transport=httpx.MockTransport(lambda request: httpx.Response(500)),
    )

    async with make_client(provider) as client:
        response = await client.post("/chat", json={"prompt": "Hi"})

    assert response.status_code == 502


def test_factory_creates_mock():
    assert isinstance(create_provider(Settings()), MockLLMProvider)


def test_factory_requires_credentials():
    with pytest.raises(ValueError):
        create_provider(Settings(provider="openai_compatible"))


def test_factory_rejects_unknown_provider():
    with pytest.raises(ValueError):
        create_provider(Settings(provider="nope"))