"""Application configuration.

Exposes a typed `Settings` object loaded from environment variables
(and an optional `.env` file) via `pydantic-settings`.
"""

from __future__ import annotations

from typing import Annotated

from pydantic import field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict


class Settings(BaseSettings):
    """Typed application settings.

    Values are read from the environment (case-insensitive) and from a
    `.env` file if present. Unknown keys in `.env` are ignored.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    app_name: str = "RLM Research Agent"
    env: str = "development"
    debug: bool = False
    host: str = "127.0.0.1"
    port: int = 8000
    cors_origins: Annotated[list[str], NoDecode] = ["*"]
    database_url: str = ""

    # --- Research agent (OpenAI + corpus) ---
    openai_api_key: str = ""
    openai_model: str = "gpt-5.4-mini"
    corpus_dir: str = "20260519_062909/output"
    default_top_k: int = 6
    max_agent_iterations: int = 15  # tool calls inside one act node
    max_research_rounds: int = 5  # reflect<->act deep-research loops
    max_query_chars: int = 16000
    large_query_threshold_chars: int = 1200  # above this -> planner decomposes harder

    @field_validator("cors_origins", mode="before")
    @classmethod
    def _split_cors_origins(cls, value: object) -> object:
        """Allow a comma-separated string for `CORS_ORIGINS` env vars."""

        if isinstance(value, str):
            return [origin.strip() for origin in value.split(",") if origin.strip()]
        return value


# Single settings instance used across the app
settings = Settings()


__all__ = ["Settings", "settings"]
