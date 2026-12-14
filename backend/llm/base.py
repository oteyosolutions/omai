from abc import ABC, abstractmethod

from backend.llm.schemas import (
    GenerationRequest,
    GenerationResponse,
)


class BaseLLMProvider(ABC):

    @abstractmethod
    async def generate(
        self,
        request: GenerationRequest,
    ) -> GenerationResponse:
        """
        Generate a response from an LLM.

        Every provider must implement this method.
        """
        raise NotImplementedError

    @property
    @abstractmethod
    def provider_name(self) -> str:
        """Return the provider identifier."""
        raise NotImplementedError