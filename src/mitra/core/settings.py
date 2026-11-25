"""Centralised, environment-driven configuration.

Values come from environment variables (prefix ``MITRA_``) or a local ``.env``
file. Secrets are ``SecretStr`` so they never appear in ``repr`` or logs.
Production requires every external credential; development and test do not,
so the test suite runs with no keys and no network.
"""

from __future__ import annotations

from enum import StrEnum
from functools import lru_cache
from typing import Literal

from pydantic import Field, SecretStr, model_validator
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

    @model_validator(mode="after")
    def _require_secrets_in_production(self) -> Settings:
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
