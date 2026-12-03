"""Wiring: builds the agent with its tools from settings (used by the CLI, service and eval)."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from paperfinder.agent import AgentDeps, build_graph
from paperfinder.cache import Cache
from paperfinder.config import Settings, get_settings
from paperfinder.llm import LLM
from paperfinder.sources import Sources


@asynccontextmanager
async def open_agent(settings: Settings | None = None) -> AsyncIterator[tuple[Any, AgentDeps]]:
    settings = settings or get_settings()
    if not settings.gemini_api_key:
        raise RuntimeError("GEMINI_API_KEY is not set (see .env.example)")
    cache = Cache(settings.cache_dir / "cache.sqlite")
    sources = Sources(settings, cache)
    deps = AgentDeps(
        sources=sources, llm=LLM(settings.gemini_api_key, settings.gemini_model, cache)
    )
    try:
        yield build_graph(deps), deps
    finally:
        await sources.aclose()
