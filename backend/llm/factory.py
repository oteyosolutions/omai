from backend.config import Settings
from backend.llm.base import BaseLLMProvider
from backend.llm.mock_provider import MockLLMProvider
from backend.llm.openai_compatible import OpenAICompatibleProvider
from backend.llm.retry import RetryTransport


def create_provider(settings: Settings) -> BaseLLMProvider:
    if settings.provider == "mock":
        return MockLLMProvider()

    if settings.provider == "openai_compatible":
        if not (settings.api_key and settings.base_url and settings.model):
            raise ValueError(
                "Set LLM_API_KEY, LLM_BASE_URL and LLM_MODEL in .env"
            )

        return OpenAICompatibleProvider(
            api_key=settings.api_key,
            base_url=settings.base_url,
            model=settings.model,
            timeout=settings.timeout,
            transport=RetryTransport(),
        )

    raise ValueError(f"Unknown LLM_PROVIDER: {settings.provider}")