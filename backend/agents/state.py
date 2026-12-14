from uuid import uuid4

from pydantic import BaseModel, Field

from backend.llm.schemas import TokenUsage


class AgentResult(BaseModel):
    agent: str
    content: str
    usage: TokenUsage
    finish_reason: str


class TaskState(BaseModel):
    task_id: str = Field(default_factory=lambda: str(uuid4()))
    task: str = Field(min_length=1)
    results: list[AgentResult] = Field(default_factory=list)
    final_output: str = ""