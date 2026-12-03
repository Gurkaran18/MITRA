"""Centralised, environment-driven configuration.

Values come from environment variables (prefix ``MITRA_``) or a local ``.env``
file. Secrets are ``SecretStr`` so they never appear in ``repr`` or logs.
Production requires every external credential; development and test do not,
so the test suite runs with no keys and no network.
"""

from __future__ import annotations

from enum import StrEnum
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Environment(StrEnum):
    DEVELOPMENT = "development"
    TEST = "test"
    PRODUCTION = "production"


LogLevel = Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]

_PRODUCTION_REQUIRED = (
    "openai_api_key",
    "pinecone_api_key",
    "master_encryption_key",
)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="MITRA_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        frozen=True,
    )

    environment: Environment = Environment.DEVELOPMENT
    log_level: LogLevel = "INFO"
    log_json: bool = True

    openai_api_key: SecretStr | None = None
    pinecone_api_key: SecretStr | None = None
    mongodb_uri: SecretStr = SecretStr("mongodb://localhost:27017")
    mongodb_db: str = Field(default="mitra", min_length=1, pattern=r"^[A-Za-z0-9_-]+$")
    master_encryption_key: SecretStr | None = None

    # Retrieval engine and API (Phase 2). Defaults run offline with no model downloads.
    # Dense vector store: "memory" (default, offline) or "pinecone" (needs MITRA_PINECONE_API_KEY
    # and an existing index of the embedder's dimension). Real and synthetic demo data always use
    # different namespaces (rag.pinecone_store.check_namespace).
    vector_store: Literal["memory", "pinecone"] = "memory"
    pinecone_index: str = Field(default="mitra", pattern=r"^[a-z0-9-]+$")
    pinecone_namespace: str = Field(default="mitra-real", pattern=r"^[a-z0-9-]+$")
    pinecone_demo_namespace: str = Field(default="mitra-synthetic-demo", pattern=r"^[a-z0-9-]+$")
    pinecone_timeout_s: float = Field(default=10.0, gt=0, le=60)
    # Startup wait until Pinecone returns a probe chunk (read-only); after it, status "degraded".
    pinecone_ready_timeout_s: float = Field(default=30.0, ge=0, le=300)
    # Synthetic demo mode: serves the clearly labelled synthetic corpus (in-memory synthetic
    # reviews) instead of the real approval-gated corpus. Refused in production.
    demo_mode: bool = False
    # Conversation storage: "none", "memory" (process-local) or "mongodb" (MITRA_MONGODB_URI).
    storage_backend: Literal["none", "memory", "mongodb"] = "memory"
    mongodb_timeout_ms: int = Field(default=2000, ge=100, le=30_000)
    # OpenAI adapter (llm_provider="openai"); no default model: it must be set explicitly.
    openai_model: str | None = None
    rag_embedder: Literal["hashing", "semantic"] = "hashing"
    rag_reranker: Literal["lexical", "cross_encoder"] = "lexical"
    rag_models_offline: bool = False  # True = only use already-downloaded model files
    repo_root: Path = Path()
    api_max_body_bytes: int = Field(default=16_384, ge=1_024, le=1_048_576)
    api_search_timeout_s: float = Field(default=10.0, gt=0, le=60)
    # Whole-turn budget for /mitra/respond (all agents, including LLM calls and retries).
    api_respond_timeout_s: float = Field(default=60.0, gt=0, le=180)
    # /health shows only coarse status by default; operator detail (model, tokens, cost,
    # failure types) only when explicitly enabled on a non-public deployment.
    api_health_details: bool = False
    # Safety profile for the agent graph (safety/gate.py). "strict" requires lexicon +
    # crisis classifier + moderation and is mandatory in production. "local" (lexicon +
    # classifier) and "development" (lexicon only, offline tests) are refused in production.
    safety_mode: Literal["strict", "local", "development"] = "strict"
    # LLM-backed agents (optional; "none" keeps the deterministic agents). Credentials are read
    # by the provider SDK from its own environment (e.g. ANTHROPIC_API_KEY), never stored here.
    llm_provider: Literal["none", "anthropic", "openai"] = "none"
    llm_model: str = Field(default="claude-opus-5-5", min_length=1)
    llm_max_output_tokens: int = Field(default=2048, ge=64, le=16_000)
    llm_effort: Literal["low", "medium", "high", "xhigh", "max"] | None = None
    llm_timeout_s: float = Field(default=20.0, gt=0, le=60)
    llm_max_retries: int = Field(default=1, ge=0, le=3)
    llm_input_usd_per_mtok: float = Field(default=4.0, ge=0)
    llm_output_usd_per_mtok: float = Field(default=20.0, ge=0)

    @field_validator("openai_api_key", "pinecone_api_key", "master_encryption_key", mode="before")
    @classmethod
    def _blank_secret_is_unset(cls, value: object) -> object:
        """``MITRA_X_API_KEY=`` (empty or whitespace) in .env means "not set", not a key."""
        if value is None:
            return None
        raw = value.get_secret_value() if isinstance(value, SecretStr) else value
        if isinstance(raw, str) and not raw.strip():
            return None
        return value

    @model_validator(mode="after")
    def _require_secrets_in_production(self) -> Settings:
        if self.llm_provider != "none" and self.llm_timeout_s >= self.api_respond_timeout_s:
            raise ValueError("MITRA_LLM_TIMEOUT_S must be below MITRA_API_RESPOND_TIMEOUT_S")
        if self.environment is Environment.PRODUCTION and self.demo_mode:
            raise ValueError("MITRA_DEMO_MODE (synthetic corpus) is not allowed in production")
        if self.environment is Environment.PRODUCTION and self.safety_mode != "strict":
            raise ValueError("MITRA_SAFETY_MODE must be 'strict' in production")
        if self.environment is Environment.PRODUCTION:
            missing = [name for name in _PRODUCTION_REQUIRED if not _has_value(getattr(self, name))]
            if missing:
                env_names = ", ".join(f"MITRA_{n.upper()}" for n in missing)
                raise ValueError(f"Missing required settings for production: {env_names}")
            key = self.master_encryption_key
            if key is not None and len(key.get_secret_value()) < 32:
                raise ValueError("MITRA_MASTER_ENCRYPTION_KEY must be at least 32 characters")
        return self


def _has_value(secret: SecretStr | None) -> bool:
    return secret is not None and secret.get_secret_value().strip() != ""


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Process-wide settings. Call ``get_settings.cache_clear()`` in tests."""
    return Settings()
