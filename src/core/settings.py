"""
Application settings.

Loading order (later wins):
  1. Defaults hardcoded here
  2. config.yaml values (non-sensitive structural config)
  3. Environment variables / .env file (credentials and env-specific overrides)
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


# ── Config section models (populated from config.yaml) ────────────────────────

class AppConfig(BaseModel):
    name: str = "Advanced RAG"
    environment: Literal["development", "production", "testing"] = "development"


class EmbeddingConfig(BaseModel):
    model: str = "sentence-transformers/all-MiniLM-L6-v2"
    device: str = "cpu"
    batch_size: int = 32
    normalize: bool = True


class ChunkingConfig(BaseModel):
    strategy: Literal["fixed", "recursive", "semantic"] = "recursive"
    chunk_size_tokens: int = 200
    overlap_tokens: int = 30
    semantic_breakpoint_percentile: int = 95


class VectorDatabaseConfig(BaseModel):
    provider: str = "chromadb"
    persist_directory: str = "./data/chroma"
    distance_metric: Literal["cosine", "l2", "ip"] = "cosine"


class RetrievalConfig(BaseModel):
    strategy: Literal["dense", "sparse", "hybrid"] = "hybrid"
    dense_top_k: int = 20
    sparse_top_k: int = 20
    rrf_k: int = 60


class RerankingConfig(BaseModel):
    enabled: bool = True
    model: str = "cross-encoder/ms-marco-MiniLM-L6-v2"
    top_k: int = 5
    batch_size: int = 16


class LLMConfig(BaseModel):
    provider: str = "deepseek"
    temperature: float = 0.1
    max_output_tokens: int = 2048
    timeout_seconds: int = 60
    max_retries: int = 2


class QueryRewritingConfig(BaseModel):
    enabled: bool = True


class CacheConfig(BaseModel):
    enabled: bool = True
    exact_enabled: bool = True
    semantic_enabled: bool = True
    semantic_threshold: float = 0.95
    ttl_seconds: int = 3600
    max_semantic_entries: int = 1000


class MemoryConfig(BaseModel):
    enabled: bool = True
    max_messages: int = 10
    ttl_seconds: int = 86400


class SecurityConfig(BaseModel):
    max_upload_size_mb: int = 25
    # Rate limiting
    rate_limit_enabled: bool = True
    rate_limit_per_minute: int = 100       # global default per IP
    chat_rate_limit_per_minute: int = 30   # stricter limit for /api/v1/chat
    upload_rate_limit_per_minute: int = 10 # limit for document uploads
    # API key auth (disabled by default; set api_key_enabled=true in config)
    api_key_enabled: bool = False
    api_key: str = ""


class LogConfig(BaseModel):
    level: str = "INFO"


# ── Main settings class (env-sourced credentials + nested YAML config) ────────

class Settings(BaseSettings):
    """
    Single source of truth for all application configuration.

    Credentials and environment-specific values come from .env / environment
    variables. Structural config (chunking sizes, model names, etc.) comes from
    config.yaml and is exposed as nested Pydantic models.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ── Provider selection (top-level env override) ────────────────────────────
    llm_provider: str = "deepseek"

    # ── Credentials (env-only; never in config.yaml) ──────────────────────────
    deepseek_api_key: str = ""
    deepseek_base_url: str = "https://api.deepseek.com"
    deepseek_model: str = "deepseek-chat"

    openai_api_key: str = ""
    google_api_key: str = ""
    anthropic_api_key: str = ""
    ollama_base_url: str = "http://localhost:11434"

    # ── Infrastructure ─────────────────────────────────────────────────────────
    redis_url: str = "redis://localhost:6379/0"
    database_url: str = "sqlite:///./data/rag.db"

    # ── Observability ──────────────────────────────────────────────────────────
    langsmith_tracing: bool = False
    langsmith_api_key: str = ""

    # ── Structural config sections (populated from YAML in load_settings) ──────
    app: AppConfig = Field(default_factory=AppConfig)
    embedding: EmbeddingConfig = Field(default_factory=EmbeddingConfig)
    chunking: ChunkingConfig = Field(default_factory=ChunkingConfig)
    vector_database: VectorDatabaseConfig = Field(default_factory=VectorDatabaseConfig)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    reranking: RerankingConfig = Field(default_factory=RerankingConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    query_rewriting: QueryRewritingConfig = Field(default_factory=QueryRewritingConfig)
    cache: CacheConfig = Field(default_factory=CacheConfig)
    memory: MemoryConfig = Field(default_factory=MemoryConfig)
    security: SecurityConfig = Field(default_factory=SecurityConfig)
    # Named log_config to avoid shadowing the stdlib `logging` name in imports
    log_config: LogConfig = Field(default_factory=LogConfig)


# ── Loader ────────────────────────────────────────────────────────────────────

def _find_config_yaml() -> Path:
    """Locate config.yaml relative to this file (project root), with CWD fallback."""
    # settings.py lives at: src/core/settings.py → ../../ = project root
    candidate = Path(__file__).parent.parent.parent / "config.yaml"
    if candidate.exists():
        return candidate
    return Path("config.yaml")


def load_settings(config_path: Path | None = None) -> Settings:
    """
    Load settings by merging config.yaml values with environment variables.
    Environment variables always win over YAML values.
    """
    path = config_path or _find_config_yaml()
    yaml_data: dict = {}

    if path.exists():
        with path.open(encoding="utf-8") as fh:
            yaml_data = yaml.safe_load(fh) or {}

    # config.yaml uses key "logging"; rename to match the Settings field "log_config"
    if "logging" in yaml_data:
        yaml_data["log_config"] = yaml_data.pop("logging")

    return Settings(**yaml_data)


# ── Singleton ─────────────────────────────────────────────────────────────────

_settings: Settings | None = None


def get_settings() -> Settings:
    """Return the application-wide Settings singleton."""
    global _settings
    if _settings is None:
        _settings = load_settings()
    return _settings
