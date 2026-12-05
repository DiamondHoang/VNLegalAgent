"""Nạp TOÀN BỘ dữ liệu đã xử lý vào cả ba kho, gồm cả hai bản embedding V1 và V2. Chạy được lại (idempotent).

Nguồn:  data/cleaned/{metadata,relationships}.parquet, data/processed/document_chunk_embeddings.{V1,V2}.jsonl
Đích:   PostgreSQL  văn bản + đoạn (DB theo POSTGRES_DB)
        Qdrant      document_chunks_full (embedding V1) và document_chunks_full_v2 (embedding V2),
                    mỗi điểm có vector dày + vector thưa BM25 (tên collection là hằng số QDRANT_COLLECTIONS trong code)
        Neo4j       toàn bộ văn bản + cạnh quan hệ có đủ hai đầu
        data/bm25   chỉ mục BM25 cục bộ cho Hybrid Retrieval (dựng từ PostgreSQL)

Cấu hình lấy hoàn toàn từ .env (POSTGRES_*, QDRANT_URL, NEO4J_*); service `loader` của docker-compose ghi đè tên host
sang tên service trong mạng compose.

Chạy tay:  cd backend && ../.venv/Scripts/python.exe scripts/load_all.py
Mặc định:  `docker compose up` tự chạy service `loader` một lần (bỏ qua phần đã nạp đủ).
Bước đã đủ dữ liệu thì tự bỏ qua; nạp dở thì chạy lại sẽ làm tiếp (upsert theo khóa, không nhân đôi).
"""

from __future__ import annotations

import asyncio
import sys
import time
from pathlib import Path

import pyarrow.parquet as pq
from neo4j import AsyncGraphDatabase
from qdrant_client import AsyncQdrantClient

for _stream in (
    sys.stdout,
    sys.stderr,
):  # Windows: console mặc định cp1252 không in được tiếng Việt
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, str(Path(__file__).resolve().parent))

from vnlegalagent.config import QDRANT_COLLECTIONS, Settings  # noqa: E402
from vnlegalagent.datasets.corpus import load_corpus  # noqa: E402
from vnlegalagent.datasets.source import parse_metadata_row, parse_relationship_rows, stream_chunks  # noqa: E402
from vnlegalagent.infrastructure.neo4j import Neo4jStore  # noqa: E402
from vnlegalagent.infrastructure.postgres import PostgresStore, create_pool, migrate  # noqa: E402
from vnlegalagent.infrastructure.qdrant import QdrantStore  # noqa: E402

BATCH_LOG = 20_000


def say(msg: str) -> None:
    print(f"[load_all {time.strftime('%H:%M:%S')}] {msg}", flush=True)


async def wait_for_services(st: Settings, attempts: int = 60) -> None:
    """Compose khởi động dịch vụ song song: đợi tới khi cả ba nhận kết nối."""
    for i in range(attempts):
        try:
            pool = await create_pool(st.postgres_dsn)
            await pool.close()
            client = AsyncQdrantClient(url=st.qdrant_url, check_compatibility=False)
            await client.get_collections()
            await client.close()
            driver = AsyncGraphDatabase.driver(
                st.neo4j_uri, auth=(st.neo4j_user, st.neo4j_password.get_secret_value())
            )
            await driver.verify_connectivity()
            await driver.close()
            return
        except Exception as exc:
            if i == attempts - 1:
                raise
            say(f"đợi dịch vụ ({type(exc).__name__}) {i + 1}/{attempts}")
            await asyncio.sleep(5)


class _SkipPostgres:
    """Lượt V2: văn bản và đoạn đã nằm ở PostgreSQL từ lượt V1, chỉ ghi Qdrant."""

    async def upsert_documents(self, docs) -> None: ...
    async def upsert_chunks(self, chunks) -> None: ...


class _NoGraph:
    async def upsert_documents(self, docs) -> None: ...
    async def upsert_edges(self, edges) -> None: ...


class _Progress:
    """Bọc Qdrant: thử lại khi quá tải lúc tối ưu chỉ mục, in tiến độ."""

    def __init__(self, inner: QdrantStore, label: str) -> None:
        self._inner, self._label, self._n, self._t0 = inner, label, 0, time.time()

    async def upsert(self, items) -> None:
        for attempt in range(6):
            try:
                await self._inner.upsert(items)
                break
            except Exception:
                if attempt == 5:
                    raise
                await asyncio.sleep(5 * (attempt + 1))
        self._n += len(items)
        if self._n % BATCH_LOG < len(items):
            say(f"{self._label}: {self._n:,} chunk, {time.time() - self._t0:.0f}s")


async def main() -> None:
    st = Settings()
    cleaned, processed = st.data_dir / "cleaned", st.data_dir / "processed"
    await wait_for_services(st)

    docs = [parse_metadata_row(r) for r in pq.read_table(cleaned / "metadata.parquet").to_pylist()]
    ids = {d.id for d in docs}
    edges, _ = parse_relationship_rows(pq.read_table(cleaned / "relationships.parquet").to_pylist())
    inside = [e for e in edges if e[0] in ids and e[2] in ids]
    # load_corpus được gọi với edges=[] nên phải tự đặt has_relationship ở đây (nếu không mọi văn bản đều False).
    linked = {x for s_, _, t_ in inside for x in (s_, t_)}
    docs = [d.model_copy(update={"has_relationship": d.id in linked}) for d in docs]
    say(f"{len(docs):,} văn bản, {len(inside):,} cạnh quan hệ; DB={st.postgres_db}")

    pool = await create_pool(st.postgres_dsn)
    await migrate(pool)
    pg = PostgresStore(pool)
    driver = AsyncGraphDatabase.driver(
        st.neo4j_uri, auth=(st.neo4j_user, st.neo4j_password.get_secret_value())
    )
    graph = Neo4jStore(driver)
    await graph.ensure_schema()
    client = AsyncQdrantClient(url=st.qdrant_url, check_compatibility=False, timeout=300)

    try:
        # --- Neo4j: toàn bộ văn bản + cạnh
        if len(await graph.all_edges()) >= len(inside) > 0:
            say("Neo4j đã đủ cạnh, bỏ qua")
        else:
            for i in range(0, len(docs), 2000):
                await graph.upsert_documents(docs[i : i + 2000])
            for i in range(0, len(inside), 2000):
                await graph.upsert_edges(inside[i : i + 2000])
            say(f"Neo4j: nạp {len(docs):,} văn bản, {len(inside):,} cạnh")

        # --- PostgreSQL + Qdrant V1, rồi Qdrant V2
        n_chunks = await pool.fetchval("select count(*) from document_chunks")
        for variant, version in (("V1", "v1"), ("V2", "v2")):
            collection = QDRANT_COLLECTIONS[version]
            store = QdrantStore(client, collection=collection)
            await store.ensure_collection()
            have = (await client.get_collection(collection)).points_count or 0
            path = processed / f"document_chunk_embeddings.{variant}.jsonl"
            first = variant == "V1"
            if have and have >= (n_chunks or 0) > 0 and not first:
                say(f"Qdrant {collection}: đã có {have:,} điểm, bỏ qua")
                continue
            if first and have and n_chunks and have >= n_chunks and (n_chunks > 0):
                say(f"Qdrant {collection} và PostgreSQL đã đủ ({have:,}), bỏ qua")
                continue
            say(f"nạp {path.name} -> {collection} (đang có {have:,} điểm)")
            report = await load_corpus(
                docs=docs,
                edges=[],
                chunks=stream_chunks(path, ids),
                pg=pg if first else _SkipPostgres(),
                qdrant=_Progress(store, collection),
                graph=_NoGraph(),
            )
            say(f"{collection}: {report.chunks:,} chunk")
            if first:
                n_chunks = await pool.fetchval("select count(*) from document_chunks")
    finally:
        await pool.close()
        await driver.close()
        await client.close()

    # --- BM25 cục bộ (đọc từ PostgreSQL)
    bm25_dir = Path(st.bm25_index_dir or st.data_dir / "bm25")
    bm25_dir = bm25_dir if bm25_dir.is_absolute() else st.data_dir.parent / bm25_dir
    if (bm25_dir / "bm25_title.npz").exists():
        say(f"BM25 cục bộ đã có ở {bm25_dir}, bỏ qua")
    else:
        say(f"dựng chỉ mục BM25 cục bộ -> {bm25_dir}")
        from build_bm25_index import build

        await build(str(bm25_dir), "bm25_title")
    say("XONG")


if __name__ == "__main__":
    asyncio.run(main())
