from backend.llm.base import BaseLLMProvider
from backend.llm.schemas import (
    GenerationRequest,
    GenerationResponse,
    TokenUsage,
)


class MockLLMProvider(BaseLLMProvider):

    @property
    def provider_name(self) -> str:
        return "mock"

    async def generate(
        self,
        request: GenerationRequest,
    ) -> GenerationResponse:

        content = (
            "This is a simulated LLM response. "
            f"Your prompt was: {request.prompt}"
        )

        prompt_text = (
            (request.system_prompt or "")
            + " "
            + request.prompt
        )

        # Approximate token counts for testing only.
        prompt_tokens = len(prompt_text.split())
        completion_tokens = len(content.split())

        return GenerationResponse(
            content=content,
            model=request.model,
            provider=self.provider_name,
            usage=TokenUsage(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
            ),
            finish_reason="stop",
            latency_ms=0,
        )