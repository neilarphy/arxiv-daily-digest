from __future__ import annotations

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict

from digest.model import FastEmbedder


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = "postgresql+psycopg://digest@localhost:5433/digest"
    telegram_token: str = ""
    api_url: str = "http://localhost:8000"
    public_url: str = "http://localhost:8000"
    admin_token: str = ""
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_cache: str | None = None
    embedding_threads: int | None = None
    categories: tuple[str, ...] = ("cs.LG", "cs.AI")
    favorite_weight: float = 0.25
    percentile: float = 0.95
    floor: float = 0.7123
    digest_size: int = 5
    explore_depth: int = 50
    beta: float = 0.5
    gamma: float = 0.1
    config_version: str = "mvp-1"


def make_embedder(settings: Settings) -> FastEmbedder:
    return FastEmbedder(
        settings.embedding_model,
        cache_dir=settings.embedding_cache,
        threads=settings.embedding_threads,
    )


@lru_cache
def get_settings() -> Settings:
    return Settings()
