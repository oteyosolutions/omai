from backend.agents.state import AgentResult, TaskState
from backend.llm.base import BaseLLMProvider
from backend.llm.schemas import GenerationRequest


class Agent:

    def __init__(
        self,
        name: str,
        instructions: str,
        provider: BaseLLMProvider,
        model: str,
        max_tokens: int = 1024,
    ):
        self.name = name
        self.instructions = instructions
        self.provider = provider
        self.model = model
        self.max_tokens = max_tokens

    def build_prompt(self, state: TaskState) -> str:
        parts = [f"TASK:\n{state.task}"]

        for result in state.results:
            parts.append(
                f"NOTES FROM {result.agent.upper()}:\n{result.content}"
            )

        return "\n\n".join(parts)

    async def run(self, state: TaskState) -> AgentResult:
        response = await self.provider.generate(
            GenerationRequest(
                prompt=self.build_prompt(state),
                system_prompt=self.instructions,
                model=self.model,
                max_tokens=self.max_tokens,
            )
        )

        return AgentResult(
            agent=self.name,
            content=response.content,
            usage=response.usage,
            finish_reason=response.finish_reason,
        )