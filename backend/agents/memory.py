import re
import sqlite3
from contextlib import closing

from backend.agents.state import AgentResult, TaskState
from backend.llm.schemas import TokenUsage

STOPWORDS = {
    "about", "current", "from", "have", "into", "plan", "report",
    "research", "that", "their", "this", "what", "with", "could", "should",
}


def keywords(text: str) -> set[str]:
    words = re.findall(r"\w+", text.lower())
    return {w for w in words if len(w) > 3} - STOPWORDS


class MemoryAgent:

    def __init__(self, path):
        self.path = path
        self._execute(
            "CREATE TABLE IF NOT EXISTS memory "
            "(id INTEGER PRIMARY KEY, task TEXT, answer TEXT)"
        )

    def _execute(self, sql, values=()):
        with closing(sqlite3.connect(self.path)) as db, db:
            return db.execute(sql, values).fetchall()

    def save(self, state: TaskState) -> None:
        self._execute(
            "INSERT INTO memory (task, answer) VALUES (?, ?)",
            (state.task, state.final_output),
        )

    def recall(self, task: str) -> AgentResult | None:
        wanted = keywords(task)
        rows = self._execute(
            "SELECT task, answer FROM memory ORDER BY id DESC LIMIT 200"
        )

        scored = [(len(wanted & keywords(old)), old, answer) for old, answer in rows]
        matches = [m for m in scored if m[0] >= 2]

        if not matches:
            return None

        _, old, answer = max(matches, key=lambda m: m[0])

        return AgentResult(
            agent="memory",
            content=(
                "From an earlier task (may be outdated or wrong):\n\n"
                f"{old[:200]}\n\n{answer[:600]}"
            ),
            usage=TokenUsage(prompt_tokens=0, completion_tokens=0),
            finish_reason="stop",
        )