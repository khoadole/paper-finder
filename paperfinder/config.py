"""Typed settings, read from environment variables or the repo-root `.env`."""

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[1]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ROOT / ".env", extra="ignore")

    gemini_api_key: str | None = None
    gemini_model: str = "gemini-3.5-flash-lite"
    # Semantic Scholar: without a key, search endpoints share a public pool that is often
    # exhausted (HTTP 429); a free key gives a dedicated rate limit.
    s2_api_key: str | None = None
    openalex_api_key: str | None = None
    # API and LLM responses are cached here, so evaluation re-runs are free and repeatable.
    cache_dir: Path = ROOT / ".cache"
    data_dir: Path = ROOT / "data"


@lru_cache
def get_settings() -> Settings:
    return Settings()
