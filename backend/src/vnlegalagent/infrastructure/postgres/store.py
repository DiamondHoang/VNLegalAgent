from __future__ import annotations

import json
import re
from datetime import date
from pathlib import Path
from typing import Any
from uuid import UUID

import asyncpg  # type: ignore[import-untyped]
from pydantic import TypeAdapter

from vnlegalagent.contracts.agents import DocumentChunk, DocumentMetadata, GroundedLegalAnswer
from vnlegalagent.contracts.runs import Diagnostic, RunDetail, RunSummary
from vnlegalagent.contracts.trace import TraceEvent

_SCHEMA = Path(__file__).with_name("schema.sql")
_EVENT: TypeAdapter[Any] = TypeAdapter(TraceEvent)  # type: ignore[arg-type]

_DOC_COLS = list(DocumentMetadata.model_fields)
# Allow-list lọc bằng so khớp bằng; không gồm các trường ngày (design.tex).
_FILTERABLE = {
    "title", "so_ky_hieu", "loai_van_ban", "nganh", "linh_vuc", "co_quan_ban_hanh",
    "chuc_danh", "nguoi_ky", "pham_vi", "tinh_trang_hieu_luc", "has_relationship",
}  # fmt: skip
_CHUNK_SELECT = (
    "id, qdrant_id::text AS qdrant_id, chunk_id, doc_id, chunk_type, hierarchy_path, content_text"
)
# Số hiệu văn bản: 12/2020/NĐ-CP, 25/2025/TT-BNV, 337/2025/NĐ-CP, 68/2025/NQ-HĐND...
_SO_HIEU = re.compile(r"\d+(?:/\d{4})?/[A-Za-zĐđ0-9\-]+(?:/[A-Za-zĐđ0-9\-]+)?")
_RUN_COLS = "run_id, query, as_of_date, date_source, status, created_at, finished_at, duration_ms"


async def _init_conn(conn: asyncpg.Connection) -> None:
    await conn.set_type_codec("jsonb", encoder=json.dumps, decoder=json.loads, schema="pg_catalog")


async def create_pool(dsn: str) -> asyncpg.Pool:
    return await asyncpg.create_pool(dsn, init=_init_conn, min_size=1, max_size=5)


_MIGRATE_LOCK_ID = (
    7_283_159  # khóa tư vấn: nhiều process (vd. hai terminal chạy e2e song song) khởi động cùng lúc
)


async def migrate(pool: asyncpg.Pool) -> None:
    """Áp schema. Khóa tư vấn theo transaction làm các process cùng lúc xếp hàng, tránh deadlock khi cùng chạy DDL."""
    async with pool.acquire() as conn, conn.transaction():
        await conn.execute("SELECT pg_advisory_xact_lock($1)", _MIGRATE_LOCK_ID)
        await conn.execute(_SCHEMA.read_text(encoding="utf-8"))


def _doc(row: asyncpg.Record) -> DocumentMetadata:
    return DocumentMetadata(**{c: row[c] for c in _DOC_COLS})


def _chunk(row: asyncpg.Record) -> DocumentChunk:
    return DocumentChunk(**dict(row))


class PostgresStore:
    """Cài `DocumentStore` và `RunStore` trên cùng một pool."""

    def __init__(self, pool: asyncpg.Pool) -> None:
        self._pool = pool

    # ------------------------------------------------------------ nạp dữ liệu
    async def upsert_documents(self, docs: list[DocumentMetadata]) -> None:
        cols = ", ".join(_DOC_COLS)
        marks = ", ".join(f"${i + 1}" for i in range(len(_DOC_COLS)))
        sets = ", ".join(f"{c}=EXCLUDED.{c}" for c in _DOC_COLS[1:])
        sql = (
            f"INSERT INTO documents ({cols}) VALUES ({marks}) ON CONFLICT (id) DO UPDATE SET {sets}"
        )
        async with self._pool.acquire() as conn:
            await conn.executemany(sql, [[getattr(d, c) for c in _DOC_COLS] for d in docs])

    async def upsert_chunks(self, chunks: list[DocumentChunk]) -> None:
        sql = (
            "INSERT INTO document_chunks (qdrant_id, chunk_id, doc_id, chunk_type, hierarchy_path,"
            " content_text) VALUES ($1::uuid, $2, $3, $4, $5, $6) ON CONFLICT (chunk_id) DO UPDATE"
            " SET doc_id=EXCLUDED.doc_id, chunk_type=EXCLUDED.chunk_type,"
            " hierarchy_path=EXCLUDED.hierarchy_path, content_text=EXCLUDED.content_text"
        )
        rows = [
            [c.qdrant_id, c.chunk_id, c.doc_id, c.chunk_type, c.hierarchy_path, c.content_text]
            for c in chunks
        ]
        async with self._pool.acquire() as conn:
            await conn.executemany(sql, rows)

    # ------------------------------------------------------------ DocumentStore
    async def find_documents(
        self,
        *,
        so_ky_hieu: str | None = None,
        title: str | None = None,
        metadata_filters: dict[str, Any] | None = None,
        limit: int | None = None,
    ) -> list[DocumentMetadata]:
        where: list[str] = []
        args: list[Any] = []
        if so_ky_hieu is not None:
            args.append(so_ky_hieu)
            where.append(f"so_ky_hieu = ${len(args)}")
        if title is not None:
            args.append(f"%{_like_escape(title)}%")
            where.append(f"title ILIKE ${len(args)}")
        for field, value in (metadata_filters or {}).items():
            if field not in _FILTERABLE:
                from vnlegalagent.ports.errors import UnknownMetadataField

                raise UnknownMetadataField(field, frozenset(_FILTERABLE))
            args.append(value)
            where.append(f"{field} = ${len(args)}")
        sql = "SELECT * FROM documents"
        if where:
            sql += " WHERE " + " AND ".join(where)
        if limit is not None:  # thang nấc tiêu đề: mới nhất trước, có trần
            sql += f" ORDER BY ngay_ban_hanh DESC NULLS LAST, id LIMIT {int(limit)}"
        else:
            sql += " ORDER BY id"
        async with self._pool.acquire() as conn:
            return [_doc(r) for r in await conn.fetch(sql, *args)]

    async def _fetch_title(self, sql: str, *args: Any) -> list[DocumentMetadata]:
        from vnlegalagent.ports.title_search import TitleSearchUnavailable

        try:
            async with self._pool.acquire() as conn:
                return [_doc(r) for r in await conn.fetch(sql, *args)]
        except Exception as exc:
            if getattr(exc, "sqlstate", None) in {"42883", "42704"}:
                raise TitleSearchUnavailable(str(exc)) from exc
            raise

    async def find_documents_by_folded_title(
        self, title: str, *, limit: int | None = None
    ) -> list[DocumentMetadata]:
        """Nấc 2: khớp chuỗi con trên tiêu đề đã bỏ dấu (cần migration 001_title_search.sql)."""
        return await self._fetch_title(_FOLDED_TITLE_SQL, title, int(limit or 50))

    async def find_documents_by_title_similarity(
        self, title: str, *, min_similarity: float | None = None, limit: int | None = None
    ) -> list[DocumentMetadata]:
        """Nấc 3: trigram word_similarity, xếp theo độ khớp (cần migration)."""
        from vnlegalagent.ports.title_search import clamp_similarity

        return await self._fetch_title(
            _SIMILAR_TITLE_SQL, title, clamp_similarity(min_similarity), int(limit or 50)
        )

    async def get_documents_by_ids(self, document_ids: list[str]) -> list[DocumentMetadata]:
        sql = (
            "SELECT * FROM documents WHERE id = ANY($1::text[]) "
            "ORDER BY array_position($1::text[], id)"
        )
        async with self._pool.acquire() as conn:
            return [_doc(r) for r in await conn.fetch(sql, document_ids)]

    async def get_chunks_by_document(
        self, document_id: str, hierarchy_path: dict[str, Any] | None = None
    ) -> list[DocumentChunk]:
        sql = f"SELECT {_CHUNK_SELECT} FROM document_chunks WHERE doc_id = $1"
        args: list[Any] = [document_id]
        if hierarchy_path:
            sql += " AND hierarchy_path @> $2::jsonb"
            args.append(hierarchy_path)
        async with self._pool.acquire() as conn:
            return [_chunk(r) for r in await conn.fetch(sql + " ORDER BY id", *args)]

    async def get_chunks_by_ids(self, chunk_ids: list[str]) -> list[DocumentChunk]:
        sql = (
            f"SELECT {_CHUNK_SELECT} FROM document_chunks WHERE chunk_id = ANY($1::text[]) "
            "ORDER BY array_position($1::text[], chunk_id)"
        )
        async with self._pool.acquire() as conn:
            return [_chunk(r) for r in await conn.fetch(sql, chunk_ids)]

    async def get_first_clauses_of_dieu(
        self, keys: list[tuple[str, str]], *, limit: int
    ) -> list[list[tuple[str, str]]]:
        """Vài khoản đầu của từng Điều `(doc_id, nhãn)`, song song với `keys` (ngữ cảnh điều cha cho reranker)."""
        if not keys:
            return []
        paths = [
            '$.** ? (@."nhãn" == "' + label.replace("\\", "\\\\").replace('"', '\\"') + '")'
            for _, label in keys
        ]
        async with self._pool.acquire() as conn:
            rows = await conn.fetch(_FIRST_CLAUSES, [d for d, _ in keys], paths, int(limit))
        buckets: list[list[tuple[str, str]]] = [[] for _ in keys]
        for r in rows:
            buckets[int(r["ord"]) - 1].append((str(r["chunk_id"]), str(r["content_text"] or "")))
        return buckets

    async def get_chunks_page(
        self, document_ids: list[str], *, hierarchy: Any, limit: int = 50, offset: int = 0
    ) -> list[DocumentChunk]:
        """Trang chunk của nhiều văn bản, lọc theo vị từ phân cấp (jsonpath, khớp ở mọi độ sâu)."""
        sql = f"SELECT {_CHUNK_SELECT} FROM document_chunks WHERE doc_id = ANY($1::text[])"
        args: list[Any] = [document_ids]
        if hierarchy is not None and not hierarchy.is_empty():
            frag, params, nxt = hierarchy.render(2)
            sql += f" AND {frag}"
            args += params
        else:
            nxt = 2
        sql += f" ORDER BY doc_id, id LIMIT ${nxt} OFFSET ${nxt + 1}"
        args += [int(limit), int(offset)]
        async with self._pool.acquire() as conn:
            return [_chunk(r) for r in await conn.fetch(sql, *args)]

    async def search_chunks_in_documents(
        self, document_ids: list[str], *, keyword: str, limit: int = 20
    ) -> list[DocumentChunk]:
        """Chunk trong các văn bản đã cho có chứa từ khoá (bỏ dấu nháy đầu số hiệu của bản export)."""
        from vnlegalagent.ports.keyword import keyword_variants, to_like_patterns

        patterns = to_like_patterns(keyword_variants(keyword))
        if not patterns:
            return []
        sql = (
            f"SELECT {_CHUNK_SELECT} FROM document_chunks "
            "WHERE doc_id = ANY($1::text[]) AND EXISTS ("
            "SELECT 1 FROM unnest($2::text[]) AS pattern WHERE content_text ILIKE pattern ESCAPE '\\') "
            "ORDER BY doc_id, id LIMIT $3"
        )
        async with self._pool.acquire() as conn:
            return [_chunk(r) for r in await conn.fetch(sql, document_ids, patterns, int(limit))]

    async def search_chunks_by_keyword(self, document_id: str, keyword: str) -> list[DocumentChunk]:
        sql = (
            f"SELECT {_CHUNK_SELECT} FROM document_chunks "
            "WHERE doc_id = $1 AND content_text ILIKE $2 ORDER BY id"
        )
        async with self._pool.acquire() as conn:
            rows = await conn.fetch(sql, document_id, f"%{_like_escape(keyword)}%")
        return [_chunk(r) for r in rows]

    # ------------------------------------------------------------ RunStore
    async def save_run(self, run: RunSummary) -> None:
        sql = (
            "INSERT INTO query_runs (run_id, query, as_of_date, date_source, status, created_at,"
            " finished_at, duration_ms) VALUES ($1,$2,$3,$4,$5,$6,$7,$8) ON CONFLICT (run_id) DO"
            " UPDATE SET status=EXCLUDED.status, finished_at=EXCLUDED.finished_at,"
            " duration_ms=EXCLUDED.duration_ms"
        )
        async with self._pool.acquire() as conn:
            await conn.execute(
                sql,
                run.run_id,
                run.query,
                run.as_of_date,
                run.date_source,
                run.status,
                run.created_at,
                run.finished_at,
                run.duration_ms,
            )

    async def get_run(self, run_id: UUID) -> RunSummary | None:
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(f"SELECT {_RUN_COLS} FROM query_runs WHERE run_id=$1", run_id)
        return RunSummary(**dict(row)) if row else None

    async def list_runs(self, *, limit: int, before: UUID | None = None) -> list[RunSummary]:
        args: list[Any] = [limit]
        cond = ""
        if before is not None:
            args.append(before)
            cond = (
                "WHERE (created_at, run_id) < (SELECT created_at, run_id FROM query_runs"
                " WHERE run_id=$2)"
            )
        sql = (
            f"SELECT {_RUN_COLS} FROM query_runs {cond} "
            "ORDER BY created_at DESC, run_id DESC LIMIT $1"
        )
        async with self._pool.acquire() as conn:
            return [RunSummary(**dict(r)) for r in await conn.fetch(sql, *args)]

    async def append_event(self, event: TraceEvent) -> None:
        payload = _EVENT.dump_python(event, mode="json")
        async with self._pool.acquire() as conn:
            await conn.execute(
                "INSERT INTO trace_events (run_id, seq, event) VALUES ($1,$2,$3)",
                event.run_id,
                event.seq,
                payload,
            )

    async def list_events(self, run_id: UUID, *, after_seq: int = 0) -> list[TraceEvent]:
        async with self._pool.acquire() as conn:
            rows = await conn.fetch(
                "SELECT event FROM trace_events WHERE run_id=$1 AND seq>$2 ORDER BY seq",
                run_id,
                after_seq,
            )
        return [_EVENT.validate_python(r["event"]) for r in rows]

    async def save_detail(self, detail: RunDetail) -> None:
        sql = (
            "INSERT INTO query_runs (run_id, query, as_of_date, date_source, status, created_at,"
            " finished_at, duration_ms, limits, answer, diagnostics, corpus_snapshot, confidence)"
            " VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13)"
            " ON CONFLICT (run_id) DO UPDATE SET status=EXCLUDED.status,"
            " finished_at=EXCLUDED.finished_at, duration_ms=EXCLUDED.duration_ms,"
            " limits=EXCLUDED.limits, answer=EXCLUDED.answer, diagnostics=EXCLUDED.diagnostics,"
            " corpus_snapshot=EXCLUDED.corpus_snapshot, confidence=EXCLUDED.confidence"
        )
        answer = detail.answer.model_dump(mode="json") if detail.answer else None
        async with self._pool.acquire() as conn:
            await conn.execute(
                sql,
                detail.run_id,
                detail.query,
                detail.as_of_date,
                detail.date_source,
                detail.status,
                detail.created_at,
                detail.finished_at,
                detail.duration_ms,
                detail.limits,
                answer,
                [d.model_dump(mode="json") for d in detail.diagnostics],
                detail.corpus_snapshot,
                detail.confidence,
            )

    async def get_detail(self, run_id: UUID) -> RunDetail | None:
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow("SELECT * FROM query_runs WHERE run_id=$1", run_id)
        if row is None:
            return None
        data = dict(row)
        return RunDetail(
            **{k: data[k] for k in RunSummary.model_fields},
            limits=data["limits"] or {},
            corpus_snapshot=data["corpus_snapshot"],
            answer=GroundedLegalAnswer.model_validate(data["answer"]) if data["answer"] else None,
            confidence=data["confidence"],
            diagnostics=[Diagnostic(**d) for d in data["diagnostics"]],
        )

    async def save_tool_payload(self, run_id: UUID, call_id: str, payload: dict[str, Any]) -> None:
        async with self._pool.acquire() as conn:
            await conn.execute(
                "INSERT INTO tool_payloads (run_id, call_id, payload) VALUES ($1,$2,$3)"
                " ON CONFLICT (run_id, call_id) DO UPDATE SET payload=EXCLUDED.payload",
                run_id,
                call_id,
                json.loads(json.dumps(payload, default=str)),
            )

    async def get_tool_payload(self, run_id: UUID, call_id: str) -> dict[str, Any] | None:
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(
                "SELECT payload FROM tool_payloads WHERE run_id=$1 AND call_id=$2", run_id, call_id
            )
        return None if row is None else dict(row["payload"])

    # ------------------------------------------------------------ kiểm tra nhất quán
    async def all_document_ids(self) -> set[str]:
        async with self._pool.acquire() as conn:
            return {r["id"] for r in await conn.fetch("SELECT id FROM documents")}

    async def resolve_citations(
        self, document_ids: list[str], as_of: date | None = None
    ) -> dict[str, list[str]]:
        """Số hiệu xuất hiện trong nội dung gốc -> id văn bản trong kho (bỏ chính nó, trùng số hiệu khác cơ quan,
        và văn bản chưa có hiệu lực tại `as_of`)."""
        out: dict[str, list[str]] = {}
        async with self._pool.acquire() as conn:
            for rid in document_ids:
                root = await conn.fetchrow(
                    "SELECT so_ky_hieu, co_quan_ban_hanh FROM documents WHERE id=$1", rid
                )
                if root is None:
                    continue
                me = re.sub(r"\s+", "", root["so_ky_hieu"] or "")
                rows = await conn.fetch(
                    "SELECT content_text FROM document_chunks WHERE doc_id=$1", rid
                )
                keys = {
                    re.sub(r"\s+", "", k)
                    for r in rows
                    for k in _SO_HIEU.findall(r["content_text"] or "")
                }
                keys.discard(me)
                if not keys:
                    out[rid] = []
                    continue
                cands = await conn.fetch(
                    "SELECT id, so_ky_hieu, co_quan_ban_hanh, ngay_co_hieu_luc FROM documents "
                    "WHERE regexp_replace(so_ky_hieu, '[[:space:]]+', '', 'g') = ANY($1::text[]) AND id <> $2",
                    sorted(keys),
                    rid,
                )
                by_key: dict[str, list[Any]] = {}
                for c in cands:
                    by_key.setdefault(re.sub(r"\s+", "", c["so_ky_hieu"]), []).append(c)
                found: list[str] = []
                for group in by_key.values():
                    for c in group:
                        if as_of and not (c["ngay_co_hieu_luc"] and c["ngay_co_hieu_luc"] <= as_of):
                            continue
                        if len(group) == 1 or c["co_quan_ban_hanh"] == root["co_quan_ban_hanh"]:
                            found.append(c["id"])
                out[rid] = sorted(set(found))
        return out

    async def chunk_doc_map(self) -> dict[str, str]:
        async with self._pool.acquire() as conn:
            rows = await conn.fetch("SELECT chunk_id, doc_id FROM document_chunks")
        return {r["chunk_id"]: r["doc_id"] for r in rows}


_FOLDED_TITLE_SQL = """
SELECT * FROM documents
WHERE vnlegal_fold(title) LIKE '%' || vnlegal_fold($1) || '%'
ORDER BY ngay_ban_hanh DESC NULLS LAST, id
LIMIT $2
"""

_SIMILAR_TITLE_SQL = """
SELECT *, word_similarity(vnlegal_fold($1), vnlegal_fold(title)) AS title_score
FROM documents
WHERE title IS NOT NULL AND word_similarity(vnlegal_fold($1), vnlegal_fold(title)) >= $2
ORDER BY title_score DESC, ngay_ban_hanh DESC NULLS LAST, id
LIMIT $3
"""

_FIRST_CLAUSES = """
SELECT v.ord AS ord, c.chunk_id AS chunk_id, c.content_text AS content_text
FROM unnest($1::text[], $2::text[]) WITH ORDINALITY AS v(doc_id, path, ord)
CROSS JOIN LATERAL (
    SELECT chunk_id, content_text FROM document_chunks
    WHERE doc_id = v.doc_id AND hierarchy_path @? v.path::jsonpath
    ORDER BY id LIMIT $3::int
) AS c
ORDER BY v.ord
"""


def _like_escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
