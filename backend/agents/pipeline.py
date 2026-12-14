from backend.agents.base import Agent
from backend.agents.state import TaskState
from backend.llm.base import BaseLLMProvider

ORCHESTRATOR = (
    "You are the Orchestrator. Classify the task. Reply with one word only: "
    "SIMPLE for greetings, small talk or short factual questions, or "
    "COMPLEX for anything needing analysis, planning or a report."
)

ASSISTANT = "You are OMAI. Answer briefly and directly."

ANALYSIS = (
    "You are the Analysis Agent. Analyse the task and give clear, "
    "reasoned findings in under 250 words. If there is a critic review "
    "in the notes, write an improved analysis that addresses it. You "
    "have no web access, so do not invent facts or sources."
)

CRITIC = (
    "You are the Critic Agent. Review the latest analysis. In under 150 "
    "words, list errors, gaps and unsupported claims, and how to fix them."
)

REPORT = (
    "You are the Report Agent. Using the latest analysis and the critic "
    "review, write a structured final report in under 400 words. State "
    "any remaining uncertainty."
)


class Pipeline:

    def __init__(
        self,
        orchestrator: Agent,
        assistant: Agent,
        analysis: Agent,
        critic: Agent,
        report: Agent,
    ):
        self.orchestrator = orchestrator
        self.assistant = assistant
        self.team = [analysis, critic, analysis, report]

    async def run(self, task: str) -> TaskState:
        state = TaskState(task=task)

        route = await self.orchestrator.run(state)
        simple = route.content.strip().upper().startswith("SIMPLE")
        steps = [self.assistant] if simple else self.team

        for agent in steps:
            state.results.append(await agent.run(state))

        state.final_output = state.results[-1].content
        return state


def build_pipeline(provider: BaseLLMProvider, model: str) -> Pipeline:
    def agent(name, instructions, max_tokens):
        return Agent(name, instructions, provider, model, max_tokens)

    return Pipeline(
        orchestrator=agent("orchestrator", ORCHESTRATOR, 256),
        assistant=agent("assistant", ASSISTANT, 1024),
        analysis=agent("analysis", ANALYSIS, 1024),
        critic=agent("critic", CRITIC, 768),
        report=agent("report", REPORT, 2048),
    )