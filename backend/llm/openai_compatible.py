import time

import httpx

from backend.llm.base import BaseLLMProvider
from backend.llm.schemas import (
    GenerationRequest,
    GenerationResponse,
    TokenUsage,
)


class OpenAICompatibleProvider(BaseLLMProvider):

    def __init__(
        self,
        api_key: str,
        base_url: str,
        model: str,
        timeout: float = 60.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ):
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.transport = transport

    @property
    def provider_name(self) -> str:
        return "openai_compatible"

    async def generate(
        self,
        request: GenerationRequest,
    ) -> GenerationResponse:

        messages = []

        if request.system_prompt:
            messages.append({
                "role": "system",
                "content": request.system_prompt,
            })

        messages.extend(m.model_dump() for m in request.history)

        messages.append({
            "role": "user",
            "content": request.prompt,
        })

        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": request.temperature,
            "max_tokens": request.max_tokens,
        }

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        start_time = time.perf_counter()

        async with httpx.AsyncClient(
            timeout=self.timeout,
            transport=self.transport,
        ) as client:

            response = await client.post(
                f"{self.base_url}/chat/completions",
                json=payload,
                headers=headers,
            )

            response.raise_for_status()
            data = response.json()

        latency = (time.perf_counter() - start_time) * 1000

        choice = data["choices"][0]
        usage_data = data.get("usage", {})

        return GenerationResponse(
            content=choice["message"]["content"] or "",
            model=data.get("model", self.model),
            provider=self.provider_name,
            usage=TokenUsage(
                prompt_tokens=usage_data.get("prompt_tokens", 0),
                completion_tokens=usage_data.get("completion_tokens", 0),
            ),
            finish_reason=choice.get("finish_reason") or "stop",
            latency_ms=latency,
        )