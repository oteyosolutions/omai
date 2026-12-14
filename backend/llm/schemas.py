from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, Field


class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=20000)


class GenerationRequest(BaseModel):
    prompt: str = Field(min_length=1)
    system_prompt: str | None = None
    history: list[Message] = Field(default_factory=list)

    model: str = "default"
    temperature: float = Field(default=0.7, ge=0, le=2)
    max_tokens: int = Field(default=512, ge=1)

    metadata: dict[str, Any] = Field(default_factory=dict)


class TokenUsage(BaseModel):
    prompt_tokens: int = Field(ge=0)
    completion_tokens: int = Field(ge=0)

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


class GenerationResponse(BaseModel):
    request_id: str = Field(default_factory=lambda: str(uuid4()))

    content: str
    model: str
    provider: str

    usage: TokenUsage
    finish_reason: str = "stop"
    latency_ms: float = Field(ge=0)