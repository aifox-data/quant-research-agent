"""Centralized configuration. Reads from environment + .env file."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    anthropic_api_key: str = Field(default="", validation_alias="ANTHROPIC_API_KEY")
    anthropic_model_primary: str = Field(
        default="claude-opus-4-7", validation_alias="ANTHROPIC_MODEL_PRIMARY"
    )
    anthropic_model_fast: str = Field(
        default="claude-sonnet-4-6", validation_alias="ANTHROPIC_MODEL_FAST"
    )

    qdrant_url: str = Field(default="http://localhost:6333", validation_alias="QDRANT_URL")
    qdrant_collection: str = Field(
        default="quant_papers", validation_alias="QDRANT_COLLECTION"
    )

    embedding_model: str = Field(default="BAAI/bge-m3", validation_alias="EMBEDDING_MODEL")
    reranker_model: str = Field(
        default="BAAI/bge-reranker-v2-m3", validation_alias="RERANKER_MODEL"
    )

    dense_top_k: int = Field(default=50, validation_alias="DENSE_TOP_K")
    bm25_top_k: int = Field(default=50, validation_alias="BM25_TOP_K")
    rrf_k: int = Field(default=60, validation_alias="RRF_K")
    rerank_top_k: int = Field(default=10, validation_alias="RERANK_TOP_K")

    fred_api_key: str = Field(default="", validation_alias="FRED_API_KEY")

    langfuse_public_key: str = Field(default="", validation_alias="LANGFUSE_PUBLIC_KEY")
    langfuse_secret_key: str = Field(default="", validation_alias="LANGFUSE_SECRET_KEY")
    langfuse_host: str = Field(default="http://localhost:3000", validation_alias="LANGFUSE_HOST")

    log_level: str = Field(default="INFO", validation_alias="LOG_LEVEL")

    @property
    def langfuse_enabled(self) -> bool:
        return bool(self.langfuse_public_key and self.langfuse_secret_key)

    @property
    def project_root(self) -> Path:
        return PROJECT_ROOT

    @property
    def data_dir(self) -> Path:
        d = PROJECT_ROOT / "data"
        d.mkdir(parents=True, exist_ok=True)
        return d


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
