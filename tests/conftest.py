"""Shared fixtures. Tests never read the developer's real .env or call external APIs."""

from __future__ import annotations

import os
from collections.abc import Iterator

import pytest

from mitra.core.settings import get_settings


@pytest.fixture(autouse=True)
def isolated_env(monkeypatch: pytest.MonkeyPatch, tmp_path: os.PathLike[str]) -> Iterator[None]:
    """Remove MITRA_* variables and run from an empty dir so no .env file is picked up."""
    for key in list(os.environ):
        if key.startswith("MITRA_"):
            monkeypatch.delenv(key, raising=False)
    monkeypatch.chdir(tmp_path)
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()
