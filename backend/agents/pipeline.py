from backend.agents.base import Agent
from backend.agents.state import TaskState
from backend.llm.base import BaseLLMProvider

ANALYSIS = (
    "You are the Analysis Agent. Analyse the task and give clear, "
    "reasoned findings. If there is a critic review in the notes, "
    "write an improved analysis that addresses it. You have no web "
    "access, so do not invent facts or sources."
)

CRITIC = (
    "You are the Critic Agent. Review the latest analysis. List errors, "
    "gaps and unsupported claims, and say how to fix each one."
)

REPORT = (
    "You are the Report Agent. Using the latest analysis and the critic "
    "review, write a structured final report. State any remaining "
    "uncertainty."
)


class Pipeline:

    def __init__(self, analysis: Agent, critic: Agent, report: Agent):
        self.steps = [analysis, critic, analysis, report]

    async def run(self, task: str) -> TaskState:
        state = TaskState(task=task)

        for agent in self.steps:
            state.results.append(await agent.run(state))

        state.final_output = state.results[-1].content
        return state


def build_pipeline(provider: BaseLLMProvider, model: str) -> Pipeline:
    return Pipeline(
        analysis=Agent("analysis", ANALYSIS, provider, model),
        critic=Agent("critic", CRITIC, provider, model, max_tokens=512),
        report=Agent("report", REPORT, provider, model, max_tokens=2048),
    )