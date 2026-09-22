"""PostgreSQL connection lifecycle and pool configuration (member A)."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class PostgresSettings:
    dsn: str
    min_pool_size: int = 1
    max_pool_size: int = 10


async def create_connection_pool(settings: PostgresSettings) -> object:
    raise NotImplementedError("Member A: create the PostgreSQL connection pool")
