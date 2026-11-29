"""Kho, embedding, reranker và LLM giả dùng chung cho test đơn vị/tích hợp (không mạng, không ngày hệ thống)."""

from __future__ import annotations

from collections.abc import Callable
from datetime import date
from typing import Any
from uuid import UUID

from pydantic import BaseModel

from vnlegalagent.contracts.agents import (
    DocumentChunk,
    DocumentMetadata,
    RelationshipTree,
    RelationshipType,
    SemanticCandidate,
)
from vnlegalagent.contracts.budget import BudgetSnapshot
from vnlegalagent.contracts.ids import qdrant_id_for
from vnlegalagent.contracts.runs import RunDetail, RunSummary
from vnlegalagent.contracts.trace import TraceEvent


def make_doc(
    doc_id: str, so: str | None = None, agency: str | None = None, **kw: Any
) -> DocumentMetadata:
    base: dict[str, Any] = {
        "id": doc_id, "title": f"Văn bản {doc_id}", "so_ky_hieu": so, "ngay_ban_hanh": date(2020, 1, 1),
        "loai_van_ban": "Nghị định", "ngay_co_hieu_luc": date(2020, 2, 1), "ngay_het_hieu_luc": None,
        "nganh": None, "linh_vuc": "Lao động", "co_quan_ban_hanh": agency, "chuc_danh": None,
        "nguoi_ky": None, "pham_vi": "Trung ương", "tinh_trang_hieu_luc": "Còn hiệu lực",
        "has_relationship": False,
    }  # fmt: skip
    return DocumentMetadata(**(base | kw))


def make_chunk(
    chunk_id: str, doc_id: str, text: str, path: dict[str, Any] | None = None
) -> DocumentChunk:
    return DocumentChunk(
        id=0, qdrant_id=qdrant_id_for(chunk_id), chunk_id=chunk_id, doc_id=doc_id,
        chunk_type="điều", hierarchy_path=path or {}, content_text=text,
    )  # fmt: skip


def cand(chunk_id: str, doc_id: str, rank: int, score: float) -> SemanticCandidate:
    return SemanticCandidate(
        rank=rank, qdrant_id=qdrant_id_for(chunk_id), chunk_id=chunk_id, doc_id=doc_id, score=score
    )


class FakeDocumentStore:
    def __init__(self, docs: list[DocumentMetadata], chunks: list[DocumentChunk]) -> None:
        self.docs = {d.id: d for d in docs}
        self.chunks = {c.chunk_id: c for c in chunks}
        self.calls: list[tuple[str, Any]] = []

    async def find_documents(
        self, *, so_ky_hieu: str | None = None, title: str | None = None,
        metadata_filters: dict[str, Any] | None = None, limit: int | None = None,
    ) -> list[DocumentMetadata]:  # fmt: skip
        self.calls.append(("find_documents", {"so_ky_hieu": so_ky_hieu, "title": title}))
        out = []
        for d in self.docs.values():
            if so_ky_hieu is not None and d.so_ky_hieu != so_ky_hieu:
                continue
            if title is not None and title.lower() not in (d.title or "").lower():
                continue
            if any(getattr(d, k) != v for k, v in (metadata_filters or {}).items()):
                continue
            out.append(d)
        return out

    async def get_documents_by_ids(self, document_ids: list[str]) -> list[DocumentMetadata]:
        self.calls.append(("get_documents_by_ids", list(document_ids)))
        return [self.docs[i] for i in document_ids if i in self.docs]

    async def get_chunks_by_document(
        self, document_id: str, hierarchy_path: dict[str, Any] | None = None
    ) -> list[DocumentChunk]:
        self.calls.append(("get_chunks_by_document", document_id))
        return [c for c in self.chunks.values() if c.doc_id == document_id]

    async def get_chunks_by_ids(self, chunk_ids: list[str]) -> list[DocumentChunk]:
        self.calls.append(("get_chunks_by_ids", list(chunk_ids)))
        return [self.chunks[i] for i in chunk_ids if i in self.chunks]

    async def search_chunks_by_keyword(self, document_id: str, keyword: str) -> list[DocumentChunk]:
        self.calls.append(("search_chunks_by_keyword", (document_id, keyword)))
        return [
            c for c in self.chunks.values()
            if c.doc_id == document_id and keyword.lower() in c.content_text.lower()
        ]  # fmt: skip

    async def get_chunks_page(
        self, document_ids: list[str], *, hierarchy: Any, limit: int = 50, offset: int = 0
    ) -> list[DocumentChunk]:
        self.calls.append(("get_chunks_page", list(document_ids)))
        rows = [c for c in self.chunks.values() if c.doc_id in document_ids]
        return rows[offset : offset + limit]

    async def search_chunks_in_documents(
        self, document_ids: list[str], *, keyword: str, limit: int = 20
    ) -> list[DocumentChunk]:
        self.calls.append(("search_chunks_in_documents", (list(document_ids), keyword)))
        return [
            c for c in self.chunks.values()
            if c.doc_id in document_ids and keyword.lower() in c.content_text.lower()
        ][:limit]  # fmt: skip


class FakeEmbedder:
    def __init__(self) -> None:
        self.calls = 0

    async def embed(self, texts: list[str]) -> list[list[float]]:
        self.calls += 1
        return [[1.0, 0.0] for _ in texts]


class FakeSemanticStore:
    def __init__(self, dense: list[SemanticCandidate], sparse: list[SemanticCandidate]) -> None:
        self._dense, self._sparse = dense, sparse
        self.limits: list[int] = []

    def _filter(
        self, items: list[SemanticCandidate], doc_ids: list[str] | None, limit: int
    ) -> list[SemanticCandidate]:
        self.limits.append(limit)
        rows = [c for c in items if doc_ids is None or c.doc_id in doc_ids]
        return rows[:limit]

    async def dense_search(
        self, vector: list[float], *, doc_ids: list[str] | None, limit: int
    ) -> list[SemanticCandidate]:
        return self._filter(self._dense, doc_ids, limit)

    async def sparse_search(
        self, query: str, *, doc_ids: list[str] | None, limit: int
    ) -> list[SemanticCandidate]:
        return self._filter(self._sparse, doc_ids, limit)


class FakeReranker:
    def __init__(self, scorer: Callable[[str], float]) -> None:
        self.scorer = scorer
        self.calls = 0

    async def rerank(self, query: str, passages: list[str]) -> list[float]:
        self.calls += 1
        return [self.scorer(p) for p in passages]


class FakeRelationshipStore:
    def __init__(self, trees: dict[str, RelationshipTree]) -> None:
        self.trees = trees
        self.calls: list[tuple[list[str], list[RelationshipType], int]] = []

    async def get_relationship_trees(
        self,
        document_ids: list[str],
        relationship_types: list[RelationshipType],
        max_depth: int,
        *,
        include_outgoing: bool = False,
        full_traversal: bool = False,
    ) -> list[RelationshipTree]:
        self.calls.append((list(document_ids), list(relationship_types), max_depth))
        return [
            self.trees.get(i, RelationshipTree(document_id=i, affected_by=[])) for i in document_ids
        ]


class ScriptedLlm:
    """LLM giả: trả lần lượt các đối tượng đã định sẵn (hoặc hàm theo prompt); ghi lại prompt."""

    def __init__(self, *responses: BaseModel | Callable[[str], BaseModel]) -> None:
        self.responses = list(responses)
        self.prompts: list[str] = []
        self.schemas: list[type[BaseModel]] = []

    async def generate_structured(self, prompt: str, schema: type[Any]) -> Any:
        self.prompts.append(prompt)
        self.schemas.append(schema)
        if not self.responses:
            raise AssertionError("LLM giả hết phản hồi định sẵn")
        item = self.responses.pop(0)
        out = item(prompt) if callable(item) else item
        assert isinstance(out, schema), f"{type(out).__name__} không phải {schema.__name__}"
        return out

    def usage(self) -> BudgetSnapshot:
        return BudgetSnapshot(requests_made=len(self.prompts))


class FixedClock:
    def __init__(self, today: date) -> None:
        self._today = today

    def today(self) -> date:
        return self._today


class MemoryRunStore:
    def __init__(self) -> None:
        self.runs: dict[UUID, RunSummary] = {}
        self.events: list[TraceEvent] = []
        self.details: dict[UUID, RunDetail] = {}
        self.payloads: dict[tuple[UUID, str], dict[str, Any]] = {}

    async def save_run(self, run: RunSummary) -> None:
        self.runs[run.run_id] = run

    async def get_run(self, run_id: UUID) -> RunSummary | None:
        return self.runs.get(run_id)

    async def list_runs(self, *, limit: int, before: UUID | None = None) -> list[RunSummary]:
        return list(self.runs.values())[:limit]

    async def append_event(self, event: TraceEvent) -> None:
        self.events.append(event)

    async def list_events(self, run_id: UUID, *, after_seq: int = 0) -> list[TraceEvent]:
        return [e for e in self.events if e.run_id == run_id and e.seq > after_seq]

    async def save_detail(self, detail: RunDetail) -> None:
        self.details[detail.run_id] = detail
        self.runs[detail.run_id] = RunSummary(
            **detail.model_dump(include=set(RunSummary.model_fields))
        )

    async def get_detail(self, run_id: UUID) -> RunDetail | None:
        return self.details.get(run_id)

    async def save_tool_payload(self, run_id: UUID, call_id: str, payload: dict[str, Any]) -> None:
        self.payloads[(run_id, call_id)] = payload

    async def get_tool_payload(self, run_id: UUID, call_id: str) -> dict[str, Any] | None:
        return self.payloads.get((run_id, call_id))


def build_deps(llm: Any, runs: Any, **over: Any) -> Any:
    """Deps hoàn chỉnh bằng kho giả: một văn bản D1 có đoạn c1 về thời gian thử việc."""
    from datetime import UTC, datetime

    from vnlegalagent.agents.hybrid_retrieval import HybridConfig
    from vnlegalagent.config import Limits
    from vnlegalagent.orchestration.deps import Deps

    text = (
        "Thời gian thử việc tối đa là 60 ngày đối với công việc có chức danh cần trình độ cao đẳng."
    )
    world: dict[str, Any] = {
        "documents": FakeDocumentStore(
            [make_doc("D1", "145/2020/NĐ-CP")], [make_chunk("c1", "D1", text)]
        ),
        "semantic": FakeSemanticStore([cand("c1", "D1", 1, 0.9)], [cand("c1", "D1", 1, 5.0)]),
        "relationships": FakeRelationshipStore({}),
    } | over
    return Deps(
        documents=world["documents"], semantic=world["semantic"], relationships=world["relationships"],
        embedder=FakeEmbedder(), reranker=None, llm=llm, runs=runs, limits=Limits(),
        hybrid=HybridConfig(use_rerank=False), clock=FixedClock(date(2026, 11, 18)),
        now=lambda: datetime.now(UTC),
    )  # fmt: skip
