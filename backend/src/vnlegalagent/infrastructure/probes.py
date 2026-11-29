"""Thăm dò mức TCP: thành phần "ok" khi cổng nhận kết nối."""

from __future__ import annotations

import asyncio
from urllib.parse import urlparse

from vnlegalagent.config import Settings


class TcpProbe:
    def __init__(self, host: str, port: int) -> None:
        self.host, self.port = host, port

    async def ping(self) -> None:
        _, writer = await asyncio.open_connection(self.host, self.port)
        writer.close()
        await writer.wait_closed()


def _from_url(url: str, default_port: int) -> TcpProbe:
    parsed = urlparse(url)
    return TcpProbe(parsed.hostname or "localhost", parsed.port or default_port)


def build_probes(settings: Settings) -> dict[str, TcpProbe]:
    return {
        "postgres": TcpProbe(settings.postgres_host, settings.postgres_port),
        "qdrant": _from_url(settings.qdrant_url, 6333),
        "neo4j": _from_url(settings.neo4j_uri, 7687),
    }
