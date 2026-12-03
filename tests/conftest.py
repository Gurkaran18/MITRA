"""Shared fixtures. Tests never read the developer's real .env or call external services.

Zero-cost / offline guarantees (enforced for every test, not just documented):

* Hugging Face libraries run offline: models load only from the local cache, never download.
* Provider credentials (Anthropic, OpenAI) are removed from the environment.
* Hosted SDK clients cannot be constructed: ``anthropic.Anthropic``, ``openai.OpenAI`` and
  ``pinecone.Pinecone`` are replaced by a guard
  that raises ``HostedProviderBlockedError`` unless a test deliberately patches it with a fake.
* Outbound network connections are blocked: any socket connection to a non-loopback address
  raises ``NetworkBlockedError``. In-process HTTP (FastAPI ``TestClient``, ``httpx`` mock
  transports) never opens a socket and is unaffected.
"""

from __future__ import annotations

import os

# Must be set before transformers / huggingface_hub / sentence-transformers are imported.
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"

import ipaddress
import socket
from collections.abc import Iterator
from typing import Any

import pytest

from mitra.core.settings import get_settings

CREDENTIAL_VARS = (
    "ANTHROPIC_API_KEY",
    "ANTHROPIC_AUTH_TOKEN",
    "OPENAI_API_KEY",
    "PINECONE_API_KEY",
    "MITRA_OPENAI_API_KEY",
    "MITRA_PINECONE_API_KEY",
)


class HostedProviderBlockedError(RuntimeError):
    """A test tried to build a real hosted-LLM client."""


def _blocked_client(*_a: Any, **_k: Any) -> Any:
    raise HostedProviderBlockedError("hosted LLM clients are blocked in tests; inject a fake")


class NetworkBlockedError(RuntimeError):
    """A test tried to open an outbound network connection."""


def _is_loopback(address: Any) -> bool:
    if not isinstance(address, tuple) or not address:
        return True  # AF_UNIX paths and the like are local
    host = str(address[0])
    if host in ("localhost", ""):
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False  # a hostname other than localhost would need DNS + network


_real_connect = socket.socket.connect
_real_connect_ex = socket.socket.connect_ex
_real_getaddrinfo = socket.getaddrinfo


def _guarded_connect(self: socket.socket, address: Any) -> Any:
    if not _is_loopback(address):
        raise NetworkBlockedError(f"outbound connection blocked in tests ({self.family.name})")
    return _real_connect(self, address)


def _guarded_connect_ex(self: socket.socket, address: Any) -> Any:
    if not _is_loopback(address):
        raise NetworkBlockedError(f"outbound connection blocked in tests ({self.family.name})")
    return _real_connect_ex(self, address)


def _guarded_getaddrinfo(host: Any, *args: Any, **kwargs: Any) -> Any:
    if host not in (None, "localhost") and not _is_loopback((host,)):
        raise NetworkBlockedError("DNS lookup blocked in tests")
    return _real_getaddrinfo(host, *args, **kwargs)


@pytest.fixture(autouse=True)
def block_network(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(socket.socket, "connect", _guarded_connect)
    monkeypatch.setattr(socket.socket, "connect_ex", _guarded_connect_ex)
    monkeypatch.setattr(socket, "getaddrinfo", _guarded_getaddrinfo)
    for var in CREDENTIAL_VARS:
        monkeypatch.delenv(var, raising=False)
    try:
        import anthropic

        monkeypatch.setattr(anthropic, "Anthropic", _blocked_client)
    except ImportError:
        pass
    try:
        import openai
    except ImportError:
        return
    monkeypatch.setattr(openai, "OpenAI", _blocked_client)
    try:
        import pinecone

        monkeypatch.setattr(pinecone, "Pinecone", _blocked_client)
    except ImportError:
        pass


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
