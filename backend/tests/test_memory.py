from backend.agents.memory import MemoryAgent
from backend.agents.pipeline import build_pipeline
from backend.agents.state import TaskState
from backend.config import Settings
from backend.llm.mock_provider import MockLLMProvider
from backend.main import create_app


def test_recall_finds_only_related_tasks(tmp_path):
    memory = MemoryAgent(tmp_path / "m.db")
    memory.save(TaskState(task="AI for small shops in Kenya", final_output="Done"))

    assert "Done" in memory.recall("Marketing for small shops in Kenya").content
    assert memory.recall("Bake a chocolate cake") is None


async def test_pipeline_reuses_memory(tmp_path):
    memory = MemoryAgent(tmp_path / "m.db")
    pipeline = build_pipeline(MockLLMProvider(), "m", memory=memory)

    first = await pipeline.run("Study small shops in Kenya")
    second = await pipeline.run("Study small shops in Kenya")

    assert first.results[0].agent == "analysis"
    assert second.results[0].agent == "memory"


def test_app_turns_memory_on(tmp_path):
    path = tmp_path / "app.db"
    create_app(Settings(memory_path=str(path)), MockLLMProvider())

    assert path.exists()