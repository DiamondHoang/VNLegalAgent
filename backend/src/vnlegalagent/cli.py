"""Lệnh `vnla`: `health` (kiểm tra Postgres, Qdrant, Neo4j) và `corpus check` (kiểm tra nhất quán ba kho).

Nạp dữ liệu: `python scripts/load_all.py` (hoặc service `loader` trong docker-compose).
Test từng agent: `python scripts/agents/test_<tên_agent>.py` (xem scripts/agents/README.md).
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from typing import Any

from vnlegalagent.config import Settings
from vnlegalagent.health import check_health


def _cmd_health(_: argparse.Namespace) -> int:
    from vnlegalagent.infrastructure.probes import build_probes

    report = asyncio.run(check_health(build_probes(Settings())))
    print(report.model_dump_json(indent=2))
    return 0 if report.status == "ok" else 1


async def _open_stores(settings: Settings) -> tuple[Any, Any, Any, tuple[Any, Any]]:
    from neo4j import AsyncGraphDatabase
    from qdrant_client import AsyncQdrantClient

    from vnlegalagent.infrastructure.neo4j import Neo4jStore
    from vnlegalagent.infrastructure.postgres import PostgresStore, create_pool, migrate
    from vnlegalagent.infrastructure.qdrant import QdrantStore

    pool = await create_pool(settings.postgres_dsn)
    await migrate(pool)
    driver = AsyncGraphDatabase.driver(
        settings.neo4j_uri,
        auth=(settings.neo4j_user, settings.neo4j_password.get_secret_value()),
    )
    qdrant = QdrantStore(
        AsyncQdrantClient(url=settings.qdrant_url, check_compatibility=False),
        collection=settings.qdrant_collection,
    )
    await qdrant.ensure_collection()
    graph = Neo4jStore(driver)
    await graph.ensure_schema()
    return PostgresStore(pool), qdrant, graph, (pool, driver)


async def _close(handles: tuple[Any, Any]) -> None:
    pool, driver = handles
    await pool.close()
    await driver.close()


async def _corpus_check() -> int:
    from vnlegalagent.datasets.corpus import check_corpus, snapshot_from_stores

    pg, qdrant, graph, handles = await _open_stores(Settings())
    try:
        snap = await snapshot_from_stores(pg, qdrant, graph)
    finally:
        await _close(handles)
    report = check_corpus(snap)
    print(
        f"documents={len(snap.document_ids)} chunks={len(snap.chunks)} "
        f"vectors={len(snap.vector_chunk_ids)} edges={len(snap.edges)}"
    )
    for issue in report.issues:
        print(f"[{issue.code}] {issue.detail}: {len(issue.ids)} (vd: {issue.ids[:3]})")
    print("OK" if report.ok else "LỆCH")
    return 0 if report.ok else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="vnla")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("health", help="kiểm tra Postgres, Qdrant, Neo4j").set_defaults(func=_cmd_health)
    corpus = sub.add_parser("corpus", help="kiểm tra kho dữ liệu").add_subparsers(
        dest="corpus_command", required=True
    )
    corpus.add_parser("check", help="kiểm tra nhất quán ba kho").set_defaults(
        func=lambda _: asyncio.run(_corpus_check())
    )
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
