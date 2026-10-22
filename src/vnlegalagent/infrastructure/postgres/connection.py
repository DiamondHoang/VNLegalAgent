"""PostgreSQL connection lifecycle and pool configuration (member A).

``asyncpg`` is imported lazily inside the factory so that importing this
module — which unit tests do, to reach :class:`PostgresSettings` — never
requires the driver to be installed. Only :func:`create_connection_pool`
needs it.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any
from urllib.parse import quote

from ..env_file import load_env

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 5432
DEFAULT_DATABASE = "vnlegal"


@dataclass(frozen=True, slots=True)
class PostgresSettings:
    """Connection settings for the document store."""

    dsn: str
    min_pool_size: int = 1
    max_pool_size: int = 10
    command_timeout: float = 30.0

    @classmethod
    def from_env(cls, env: dict[str, str] | None = None) -> "PostgresSettings":
        """Build settings from the environment.

        Accepts a ready-made ``POSTGRES_DSN``; otherwise assembles one from the
        same ``POSTGRES_*`` variables that ``docker-compose.yml`` already
        defines, so a developer who can start the stack can also run the
        integration tests without inventing new configuration.

        Those variables live in the repository's ``.env``, which only
        docker-compose reads. A process started from a shell would otherwise
        see none of them and fall back to connecting as ``postgres``, so the
        file is loaded here; real environment variables still take precedence.
        """
        source = load_env(env)
        dsn = source.get("POSTGRES_DSN")
        if not dsn:
            # The checked-in .env uses passwords containing '@', which would
            # otherwise split the DSN authority in the wrong place.
            user = quote(source.get("POSTGRES_USER", "postgres"), safe="")
            password = quote(source.get("POSTGRES_PASSWORD", ""), safe="")
            host = source.get("POSTGRES_HOST", DEFAULT_HOST)
            port = source.get("POSTGRES_PORT", str(DEFAULT_PORT))
            database = quote(source.get("POSTGRES_DB", DEFAULT_DATABASE), safe="")
            credentials = f"{user}:{password}@" if password else f"{user}@"
            dsn = f"postgresql://{credentials}{host}:{port}/{database}"
        return cls(
            dsn=dsn,
            min_pool_size=int(source.get("POSTGRES_MIN_POOL_SIZE", "1")),
            max_pool_size=int(source.get("POSTGRES_MAX_POOL_SIZE", "10")),
            command_timeout=float(source.get("POSTGRES_COMMAND_TIMEOUT", "30")),
        )


async def _register_jsonb_codec(connection: Any) -> None:
    """Return ``jsonb`` columns as Python dicts rather than strings.

    Without this every ``hierarchy_path`` arrives as text and the mapper has
    to parse it per row. The mapper still tolerates strings so that a pool
    configured elsewhere does not break it.
    """
    await connection.set_type_codec(
        "jsonb",
        encoder=json.dumps,
        decoder=json.loads,
        schema="pg_catalog",
        format="text",
    )


async def create_connection_pool(settings: PostgresSettings) -> Any:
    """Create an ``asyncpg`` pool with the jsonb codec registered."""
    import asyncpg  # imported here so unit tests need no driver

    return await asyncpg.create_pool(
        dsn=settings.dsn,
        min_size=settings.min_pool_size,
        max_size=settings.max_pool_size,
        command_timeout=settings.command_timeout,
        init=_register_jsonb_codec,
    )


__all__ = [
    "DEFAULT_DATABASE",
    "DEFAULT_HOST",
    "DEFAULT_PORT",
    "PostgresSettings",
    "create_connection_pool",
]
