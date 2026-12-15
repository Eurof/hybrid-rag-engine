"""Application configuration and logging setup."""

from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables and optional `.env` file."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Application
    app_name: str = "Hybrid RAG Engine"
    app_version: str = "0.1.0"
    log_level: str = "INFO"

    # Storage paths
    data_dir: Path = Field(default=Path("data"))
    index_dir: Path = Field(default=Path("data/index"))

    # Chunking
    chunk_size: int = Field(default=512, ge=64, le=8192)
    chunk_overlap: int = Field(default=64, ge=0, le=2048)

    # Models
    embedding_model_name: str = "intfloat/multilingual-e5-small"
    embedding_device: str = "cpu"
    reranker_model_name: str = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
    reranker_device: str = "cpu"
    warmup_on_startup: bool = True
    warmup_reranker: bool = True

    # Retrieval
    rrf_k: int = Field(default=60, ge=1)
    retrieval_candidate_multiplier: int = Field(default=3, ge=1, le=20)
    default_top_k: int = Field(default=5, ge=1, le=50)

    # LLM Generation
    llm_base_url: str = "https://api.openai.com/v1"
    llm_api_key: str | None = None
    llm_model: str = "gpt-4o-mini"
    llm_temperature: float = Field(default=0.1, ge=0.0, le=2.0)
    llm_max_tokens: int = Field(default=1024, ge=64, le=16384)
    llm_timeout_seconds: float = Field(default=60.0, gt=0.0)

    # API / UI
    api_host: str = "0.0.0.0"
    api_port: int = Field(default=8000, ge=1, le=65535)
    api_base_url: str = "http://localhost:8000"

    @field_validator("data_dir", "index_dir", mode="before")
    @classmethod
    def _resolve_relative_path(cls, value: str | Path) -> Path:
        path = Path(value)
        if not path.is_absolute():
            return (PROJECT_ROOT / path).resolve()
        return path

    @field_validator("llm_api_key", mode="before")
    @classmethod
    def _empty_key_to_none(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = value.strip()
        return stripped if stripped else None

    @field_validator("chunk_overlap")
    @classmethod
    def _validate_overlap(cls, value: int, info) -> int:
        chunk_size = info.data.get("chunk_size", 512)
        if value >= chunk_size:
            raise ValueError("chunk_overlap must be strictly smaller than chunk_size")
        return value


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings()


def configure_logging(level: str = "INFO") -> None:
    """Configure standardized application logging."""
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    logging.basicConfig(
        level=numeric_level,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        force=True,
    )
