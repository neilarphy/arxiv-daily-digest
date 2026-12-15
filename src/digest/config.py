from __future__ import annotations

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict

from digest.llm import ChatClient
from digest.model import FastEmbedder
from digest.prompts import PROMPT_VERSION


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = "postgresql+psycopg://digest@localhost:5433/digest"
    telegram_token: str = ""
    api_url: str = "http://localhost:8000"
    public_url: str = "http://localhost:8000"
    admin_token: str = ""
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_cache: str | None = None
    embedding_threads: int | None = None
    categories: tuple[str, ...] = ("cs.LG", "cs.AI")
    favorite_weight: float = 0.25
    percentile: float = 0.95
    floor: float = 0.3871
    digest_size: int = 5
    explore_depth: int = 50
    beta: float = 0.5
    gamma: float = 0.1
    config_version: str = "mvp-2"
    bothub_api_key: str = ""
    llm_base_url: str = "https://bothub.chat/api/v2/openai/v1"
    llm_model: str = "claude-haiku-5.5"
    llm_caps_per_input: float = 0.07
    llm_caps_per_output: float = 0.34
    llm_reasoning_effort: str | None = "none"
    daily_caps_limit: float = 250_000
    fulltext_cache: str = "data/raw/fulltext"
    reason_min_similarity: float = 0.6
    rub_per_caps: float = 1500 / 8_500_000
    admin_chat_id: int | None = None
    pilot_unblind: bool = False


def make_embedder(settings: Settings) -> FastEmbedder:
    return FastEmbedder(
        settings.embedding_model,
        cache_dir=settings.embedding_cache,
        threads=settings.embedding_threads,
    )


def make_llm(settings: Settings) -> ChatClient:
    return ChatClient(
        settings.llm_base_url,
        settings.bothub_api_key,
        settings.llm_model,
        PROMPT_VERSION,
        settings.llm_caps_per_input,
        settings.llm_caps_per_output,
        reasoning_effort=settings.llm_reasoning_effort,
    )


@lru_cache
def get_settings() -> Settings:
    return Settings()
