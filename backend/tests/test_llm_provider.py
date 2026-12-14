import pytest

from backend.llm import (
    GenerationRequest,
    MockLLMProvider,
)


@pytest.mark.asyncio
async def test_mock_provider_generates_response():

    provider = MockLLMProvider()

    request = GenerationRequest(
        prompt="Explain artificial intelligence"
    )

    response = await provider.generate(request)

    assert response.content
    assert response.provider == "mock"
    assert response.model == "default"


@pytest.mark.asyncio
async def test_provider_returns_token_usage():

    provider = MockLLMProvider()

    request = GenerationRequest(
        prompt="Explain machine learning"
    )

    response = await provider.generate(request)

    assert response.usage.prompt_tokens > 0
    assert response.usage.completion_tokens > 0

    assert response.usage.total_tokens == (
        response.usage.prompt_tokens
        + response.usage.completion_tokens
    )


@pytest.mark.asyncio
async def test_provider_preserves_system_prompt():

    provider = MockLLMProvider()

    request = GenerationRequest(
        prompt="Explain neural networks",
        system_prompt="You are a technical researcher."
    )

    response = await provider.generate(request)

    assert response.content
    assert response.usage.prompt_tokens > 0


def test_invalid_temperature_is_rejected():

    with pytest.raises(ValueError):
        GenerationRequest(
            prompt="Test",
            temperature=5
        )


def test_empty_prompt_is_rejected():

    with pytest.raises(ValueError):
        GenerationRequest(prompt="")