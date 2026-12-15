from backend.agents.pipeline import build_pipeline
from backend.llm.mock_provider import MockLLMProvider


class CodeRouteProvider(MockLLMProvider):

    async def generate(self, request):
        response = await super().generate(request)

        if "Orchestrator" in request.system_prompt:
            response.content = "CODE"

        return response


async def test_code_task_uses_coding_team():
    pipeline = build_pipeline(CodeRouteProvider(), "m")
    state = await pipeline.run("Write a function that adds two numbers")

    assert [r.agent for r in state.results] == ["coding", "critic", "coding"]