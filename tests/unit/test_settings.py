from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from mitra.core.settings import Environment, Settings, get_settings

STRONG_KEY = "k" * 40


def _set_production(monkeypatch: pytest.MonkeyPatch, **overrides: str) -> None:
    values = {
        "MITRA_ENVIRONMENT": "production",
        "MITRA_OPENAI_API_KEY": "sk-test",
        "MITRA_PINECONE_API_KEY": "pc-test",
        "MITRA_MASTER_ENCRYPTION_KEY": STRONG_KEY,
    } | overrides
    for key, value in values.items():
        monkeypatch.setenv(key, value)


def test_defaults_need_no_secrets() -> None:
    settings = Settings()
    assert settings.environment is Environment.DEVELOPMENT
    assert settings.openai_api_key is None
    assert settings.log_json is True


def test_reads_prefixed_environment_variables(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MITRA_LOG_LEVEL", "DEBUG")
    monkeypatch.setenv("MITRA_MONGODB_DB", "mitra_test")
    settings = Settings()
    assert settings.log_level == "DEBUG"
    assert settings.mongodb_db == "mitra_test"


def test_reads_dotenv_file(tmp_path: Path) -> None:
    (tmp_path / ".env").write_text("MITRA_ENVIRONMENT=test\n")
    assert Settings().environment is Environment.TEST


def test_production_requires_all_secrets(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MITRA_ENVIRONMENT", "production")
    with pytest.raises(ValidationError) as err:
        Settings()
    msg = str(err.value)
    for name in ("MITRA_OPENAI_API_KEY", "MITRA_PINECONE_API_KEY", "MITRA_MASTER_ENCRYPTION_KEY"):
        assert name in msg


def test_production_rejects_blank_secret(monkeypatch: pytest.MonkeyPatch) -> None:
    _set_production(monkeypatch, MITRA_OPENAI_API_KEY="   ")
    with pytest.raises(ValidationError, match="MITRA_OPENAI_API_KEY"):
        Settings()


def test_production_rejects_short_master_key(monkeypatch: pytest.MonkeyPatch) -> None:
    _set_production(monkeypatch, MITRA_MASTER_ENCRYPTION_KEY="short")
    with pytest.raises(ValidationError, match="at least 32"):
        Settings()


def test_valid_production_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    _set_production(monkeypatch)
    assert Settings().environment is Environment.PRODUCTION


def test_secrets_are_hidden_from_repr(monkeypatch: pytest.MonkeyPatch) -> None:
    _set_production(monkeypatch, MITRA_OPENAI_API_KEY="sk-very-secret-value")
    settings = Settings()
    assert "sk-very-secret-value" not in repr(settings)
    assert "sk-very-secret-value" not in str(settings.model_dump())
    assert settings.openai_api_key is not None
    assert settings.openai_api_key.get_secret_value() == "sk-very-secret-value"


@pytest.mark.parametrize(
    ("var", "value"),
    [
        ("MITRA_ENVIRONMENT", "staging"),
        ("MITRA_LOG_LEVEL", "LOUD"),
        ("MITRA_MONGODB_DB", "bad name!"),
    ],
)
def test_invalid_values_rejected(monkeypatch: pytest.MonkeyPatch, var: str, value: str) -> None:
    monkeypatch.setenv(var, value)
    with pytest.raises(ValidationError):
        Settings()


def test_settings_are_immutable() -> None:
    with pytest.raises(ValidationError):
        Settings().log_level = "DEBUG"  # type: ignore[misc]


def test_get_settings_is_cached() -> None:
    assert get_settings() is get_settings()
