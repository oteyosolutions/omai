
import httpx
import pytest

from backend.llm import (
    GenerationRequest,
    OpenAICompatibleProvider,
)


@pytest.mark.asyncio
async def test_provider_handles_successful_response():

    def handler(request):
        assert request.url.path == "/v1/chat/completions"
        assert request.headers["Authorization"] == "Bearer test-key"

        return httpx.Response(
            200,
            json={
                "model": "test-model",
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "Hello from the test model",
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 6,
                },
            },
        )

    transport = httpx.MockTransport(handler)

    provider = OpenAICompatibleProvider(
        api_key="test-key",
        base_url="https://example.com/v1",
        model="test-model",
        transport=transport,
    )

    request = GenerationRequest(
        prompt="Say hello",
        system_prompt="You are a helpful assistant.",
    )

    result = await provider.generate(request)

    assert result.content == "Hello from the test model"
    assert result.model == "test-model"
    assert result.provider == "openai_compatible"
    assert result.usage.prompt_tokens == 10
    assert result.usage.completion_tokens == 6
    assert result.usage.total_tokens == 16
    assert result.latency_ms >= 0


@pytest.mark.asyncio
async def test_provider_sends_system_and_user_messages():

    def handler(request):
        import json

        body = json.loads(request.content)

        assert body["model"] == "test-model"
        assert body["messages"][0]["role"] == "system"
        assert body["messages"][0]["content"] == "Be concise."
        assert body["messages"][1]["role"] == "user"
        assert body["messages"][1]["content"] == "Explain AI."

        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": "AI is artificial intelligence."
                        },
                        "finish_reason": "stop",
                    }
                ]
            },
        )

    provider = OpenAICompatibleProvider(
        api_key="test-key",
        base_url="https://example.com/v1",
        model="test-model",
        transport=httpx.MockTransport(handler),
    )

    request = GenerationRequest(
        prompt="Explain AI.",
        system_prompt="Be concise.",
    )

    result = await provider.generate(request)

    assert result.content == "AI is artificial intelligence."
    assert result.usage.total_tokens == 0


@pytest.mark.asyncio
async def test_provider_raises_error_for_unauthorized_request():

    def handler(request):
        return httpx.Response(
            401,
            json={"error": "Invalid API key"},
        )

    provider = OpenAICompatibleProvider(
        api_key="wrong-key",
        base_url="https://example.com/v1",
        model="test-model",
        transport=httpx.MockTransport(handler),
    )

    request = GenerationRequest(prompt="Test request")

    with pytest.raises(httpx.HTTPStatusError):
        await provider.generate(request)
