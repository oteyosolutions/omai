from backend.agents.base import Agent
from backend.agents.state import AgentResult, TaskState


class ResearchAgent(Agent):

    def __init__(self, searcher, **kwargs):
        super().__init__(**kwargs)
        self.searcher = searcher

    async def run(self, state: TaskState) -> AgentResult:
        sources = await self.searcher.search(state.task)
        numbered = list(enumerate(sources, start=1))

        found = "\n\n".join(
            f"[{i}] {s['title']}\n{s['content'][:800]}" for i, s in numbered
        )
        brief = state.model_copy(
            update={"task": f"{state.task}\n\nSEARCH RESULTS:\n{found}"}
        )
        result = await super().run(brief)

        links = "\n".join(f"- [{i}] {s['url']}" for i, s in numbered)
        result.content += f"\n\nSources:\n{links}"
        return result