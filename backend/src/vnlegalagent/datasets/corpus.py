"""Nạp và kiểm tra nhất quán tập nguồn giữa ba kho (PostgreSQL, Qdrant, Neo4j)."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Protocol

from pydantic import BaseModel

from vnlegalagent.contracts.agents import DocumentChunk, DocumentMetadata, RelationshipType


@dataclass
class CorpusSnapshot:
    """Ảnh chụp định danh của ba kho, đủ để kiểm nhất quán mà không cần dịch vụ thật."""

    document_ids: set[str]  # PostgreSQL documents.id
    chunks: dict[str, str]  # PostgreSQL chunk_id -> doc_id
    vector_chunk_ids: set[str]  # Qdrant payload chunk_id
    graph_document_ids: set[str]  # Neo4j Document.id
    edges: list[tuple[str, str, str]] = field(default_factory=list)  # (nguồn, loại, đích)


class CorpusIssue(BaseModel):
    code: str
    detail: str
    ids: list[str]


class CorpusReport(BaseModel):
    issues: list[CorpusIssue]

    @property
    def ok(self) -> bool:
        return not self.issues


def check_corpus(snap: CorpusSnapshot) -> CorpusReport:
    issues: list[CorpusIssue] = []

    def add(code: str, detail: str, ids: set[str] | list[str]) -> None:
        if ids:
            issues.append(CorpusIssue(code=code, detail=detail, ids=sorted(set(ids))))

    add(
        "orphan_chunk",
        "chunk trỏ tới văn bản không có trong PostgreSQL",
        [c for c, d in snap.chunks.items() if d not in snap.document_ids],
    )
    missing_docs = [x for s, _, t in snap.edges for x in (s, t) if x not in snap.document_ids]
    add("dangling_edge", "cạnh quan hệ trỏ tới văn bản không có", missing_docs)
    pg_chunks = set(snap.chunks)
    add(
        "missing_vector",
        "chunk có ở PostgreSQL nhưng thiếu ở Qdrant",
        pg_chunks - snap.vector_chunk_ids,
    )
    add(
        "extra_vector",
        "điểm vector ở Qdrant không có chunk ở PostgreSQL",
        snap.vector_chunk_ids - pg_chunks,
    )
    add(
        "missing_graph_node",
        "văn bản có ở PostgreSQL nhưng thiếu node ở Neo4j",
        snap.document_ids - snap.graph_document_ids,
    )
    add(
        "extra_graph_node",
        "node Neo4j không có văn bản ở PostgreSQL",
        snap.graph_document_ids - snap.document_ids,
    )
    return CorpusReport(issues=issues)


# ---------------------------------------------------------------- nạp ba kho
class _PgLoader(Protocol):
    async def upsert_documents(self, docs: list[DocumentMetadata]) -> None: ...
    async def upsert_chunks(self, chunks: list[DocumentChunk]) -> None: ...


class _QdrantLoader(Protocol):
    async def upsert(self, items: list[tuple[str, str, list[float], str]]) -> None: ...


class _GraphLoader(Protocol):
    async def upsert_documents(self, docs: list[DocumentMetadata]) -> None: ...
    async def upsert_edges(self, edges: list[tuple[str, RelationshipType, str]]) -> None: ...


class LoadReport(BaseModel):
    documents: int = 0
    chunks: int = 0
    edges: int = 0
    skipped_chunks: int = 0  # chunk của văn bản không được chọn
    skipped_edges: int = 0  # cạnh có đầu mút ngoài tập đã chọn


async def load_corpus(
    *,
    docs: list[DocumentMetadata],
    edges: list[tuple[str, RelationshipType, str]],
    chunks: Iterator[tuple[DocumentChunk, list[float]]],
    pg: _PgLoader,
    qdrant: _QdrantLoader,
    graph: _GraphLoader,
    batch_size: int = 256,
) -> LoadReport:
    """Ghi cùng một tập ID vào ba kho. `has_relationship` = xuất hiện ở một đầu cạnh."""
    report = LoadReport()
    selected = {d.id for d in docs}
    kept = [e for e in edges if e[0] in selected and e[2] in selected]
    report.skipped_edges = len(edges) - len(kept)
    in_edge = {x for s, _, t in kept for x in (s, t)}
    if edges:  # edges rỗng (nạp chỉ chunk) thì giữ nguyên cờ có sẵn, không ghi đè về False
        docs = [d.model_copy(update={"has_relationship": d.id in in_edge}) for d in docs]

    await pg.upsert_documents(docs)
    await graph.upsert_documents(docs)
    await graph.upsert_edges(kept)
    report.documents, report.edges = len(docs), len(kept)

    batch: list[tuple[DocumentChunk, list[float]]] = []

    async def flush() -> None:
        if not batch:
            return
        await pg.upsert_chunks([c for c, _ in batch])
        await qdrant.upsert([(c.chunk_id, c.doc_id, v, c.content_text) for c, v in batch])
        report.chunks += len(batch)
        batch.clear()

    for chunk, vector in chunks:
        if chunk.doc_id not in selected:
            report.skipped_chunks += 1
            continue
        batch.append((chunk, vector))
        if len(batch) >= batch_size:
            await flush()
    await flush()
    return report


class _PgReader(Protocol):
    async def all_document_ids(self) -> set[str]: ...
    async def chunk_doc_map(self) -> dict[str, str]: ...


class _QdrantReader(Protocol):
    async def all_chunk_ids(self) -> set[str]: ...


class _GraphReader(Protocol):
    async def all_document_ids(self) -> set[str]: ...
    async def all_edges(self) -> list[tuple[str, str, str]]: ...


async def snapshot_from_stores(
    pg: _PgReader, qdrant: _QdrantReader, graph: _GraphReader
) -> CorpusSnapshot:
    return CorpusSnapshot(
        document_ids=await pg.all_document_ids(),
        chunks=await pg.chunk_doc_map(),
        vector_chunk_ids=await qdrant.all_chunk_ids(),
        graph_document_ids=await graph.all_document_ids(),
        edges=await graph.all_edges(),
    )
