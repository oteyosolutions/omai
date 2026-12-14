import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ENV_FILE = Path(__file__).resolve().parent.parent / ".env"


@dataclass(frozen=True)
class Settings:
    provider: str = "mock"
    api_key: str = ""
    base_url: str = ""
    model: str = "mock-model"
    timeout: float = 60.0
    search_provider: str = "none"
    tavily_api_key: str = ""


def load_settings() -> Settings:
    load_dotenv(ENV_FILE)

    return Settings(
        provider=os.getenv("LLM_PROVIDER") or "mock",
        api_key=os.getenv("LLM_API_KEY") or "",
        base_url=os.getenv("LLM_BASE_URL") or "",
        model=os.getenv("LLM_MODEL") or "mock-model",
        timeout=float(os.getenv("LLM_TIMEOUT") or 60),
        search_provider=os.getenv("SEARCH_PROVIDER") or "none",
        tavily_api_key=os.getenv("TAVILY_API_KEY") or "",
    )