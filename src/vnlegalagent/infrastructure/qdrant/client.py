"""Qdrant client configuration (member A)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ..env_file import load_env

DEFAULT_URL = "http://127.0.0.1:6333"
DEFAULT_COLLECTION = "document_chunks"


@dataclass(frozen=True, slots=True)
class QdrantSettings:
    """Connection settings for the vector store."""

    url: str = DEFAULT_URL
    collection_name: str = DEFAULT_COLLECTION
    api_key: str | None = None
    timeout: float = 30.0
    prefer_grpc: bool = False

    @classmethod
    def from_env(cls, env: dict[str, str] | None = None) -> "QdrantSettings":
        # Same reason as PostgresSettings: .env is a docker-compose file and
        # is not present in a shell-launched process's environment.
        source = load_env(env)
        url = source.get("QDRANT_URL")
        if not url:
            host = source.get("QDRANT_HOST", "127.0.0.1")
            port = source.get("QDRANT_HTTP_PORT", "6333")
            url = f"http://{host}:{port}"
        return cls(
            url=url,
            collection_name=source.get("QDRANT_COLLECTION", DEFAULT_COLLECTION),
            api_key=source.get("QDRANT_API_KEY") or None,
            timeout=float(source.get("QDRANT_TIMEOUT", "30")),
            prefer_grpc=source.get("QDRANT_PREFER_GRPC", "").lower()
            in {"1", "true", "yes"},
        )


def create_qdrant_client(settings: QdrantSettings) -> Any:
    """Create an ``AsyncQdrantClient`` from the settings."""
    from qdrant_client import AsyncQdrantClient

    return AsyncQdrantClient(
        url=settings.url,
        api_key=settings.api_key,
        timeout=settings.timeout,
        prefer_grpc=settings.prefer_grpc,
    )


__all__ = [
    "DEFAULT_COLLECTION",
    "DEFAULT_URL",
    "QdrantSettings",
    "create_qdrant_client",
]
