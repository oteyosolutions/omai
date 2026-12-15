import json
import logging
import secrets
from pathlib import Path

import httpx
from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from backend.agents.memory import MemoryAgent
from backend.agents.pipeline import build_pipeline
from backend.agents.state import TaskState
from backend.config import Settings, load_settings
from backend.llm.base import BaseLLMProvider
from backend.llm.factory import create_provider
from backend.llm.schemas import GenerationRequest, GenerationResponse, Message
from backend.search import TavilySearch

logger = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).resolve().parent / "static"

PROVIDER_ERRORS = (httpx.HTTPError, KeyError, IndexError, ValueError)


class ChatRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=8000)
    system_prompt: str | None = Field(default=None, max_length=4000)
    history: list[Message] = Field(default_factory=list, max_length=20)
    temperature: float = Field(default=0.7, ge=0, le=2)
    max_tokens: int = Field(default=512, ge=1, le=2048)


class TaskRequest(BaseModel):
    task: str = Field(min_length=1, max_length=8000)


def provider_failure() -> HTTPException:
    logger.exception("External request failed")
    return HTTPException(status_code=502, detail="An external request failed.")


def create_app(
    settings: Settings | None = None,
    provider: BaseLLMProvider | None = None,
) -> FastAPI:
    settings = settings or load_settings()
    provider = provider or create_provider(settings)

    searcher = None
    if settings.search_provider == "tavily":
        searcher = TavilySearch(settings.tavily_api_key)

    memory = None
    if settings.memory_path:
        memory = MemoryAgent(settings.memory_path)

    pipeline = build_pipeline(provider, settings.model, searcher, memory)

    async def require_key(x_api_key: str = Header(default="")):
        expected = settings.omai_api_key

        if expected and not secrets.compare_digest(
            x_api_key.encode(), expected.encode()
        ):
            raise HTTPException(
                status_code=401,
                detail="Invalid or missing API key.",
            )

    protected = [Depends(require_key)]

    app = FastAPI(title="OMAI")

    @app.get("/", include_in_schema=False)
    async def chat_page():
        return FileResponse(STATIC_DIR / "chat.html")

    @app.get("/dashboard", include_in_schema=False)
    async def dashboard_page():
        return FileResponse(STATIC_DIR / "dashboard.html")

    @app.get("/health")
    async def health():
        return {"status": "ok", "provider": provider.provider_name}

    @app.post("/chat", response_model=GenerationResponse, dependencies=protected)
    async def chat(body: ChatRequest):
        request = GenerationRequest(**body.model_dump(), model=settings.model)

        try:
            return await provider.generate(request)
        except PROVIDER_ERRORS:
            raise provider_failure()

    @app.post("/tasks", response_model=TaskState, dependencies=protected)
    async def run_task(body: TaskRequest):
        try:
            return await pipeline.run(body.task)
        except PROVIDER_ERRORS:
            raise provider_failure()

    @app.post("/tasks/stream", dependencies=protected)
    async def stream_task(body: TaskRequest):
        async def lines():
            state = TaskState(task=body.task)

            try:
                async for result in pipeline.stream(state):
                    yield result.model_dump_json() + "\n"
            except PROVIDER_ERRORS:
                logger.exception("External request failed")
                yield json.dumps({"error": "An external request failed."}) + "\n"

        return StreamingResponse(lines(), media_type="application/x-ndjson")

    return app