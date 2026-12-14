import json

import httpx

from backend.config import Settings
from backend.llm.mock_provider import MockLLMProvider
from backend.llm.openai_compatible import OpenAICompatibleProvider
from backend.main import create_app


def make_client(provider):
    app = create_app(settings=Settings(), provider=provider)
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://test",
    )


async def test_history_is_sent_in_order():
    sent = {}

    def handler(request):
        sent.update(json.loads(request.content))
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "Kelvin"}}]},
        )

    provider = OpenAICompatibleProvider(
        api_key="test",
        base_url="http://llm.test/v1",
        model="test-model",
        transport=httpx.MockTransport(handler),
    )
    history = [
        {"role": "user", "content": "My name is Kelvin"},
        {"role": "assistant", "content": "Hello Kelvin"},
    ]

    async with make_client(provider) as client:
        response = await client.post(
            "/chat",
            json={"prompt": "What is my name?", "history": history},
        )

    assert response.status_code == 200
    assert sent["messages"] == history + [
        {"role": "user", "content": "What is my name?"}
    ]


async def test_system_role_in_history_is_rejected():
    async with make_client(MockLLMProvider()) as client:
        response = await client.post(
            "/chat",
            json={
                "prompt": "Hi",
                "history": [{"role": "system", "content": "x"}],
            },
        )

    assert response.status_code == 422


async def test_chat_page_is_served():
    async with make_client(MockLLMProvider()) as client:
        response = await client.get("/")

    assert response.status_code == 200
    assert "OMAI Chat" in response.text