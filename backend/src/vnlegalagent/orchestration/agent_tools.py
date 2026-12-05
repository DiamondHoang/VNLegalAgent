"""Bọc các hàm retrieval thuần thành tool: có trace, có ngân sách, và dạng LangChain (T029a).

Tên tool theo allow-list trong thiết kế; tham số bị từ chối (ValueError) được ghi `rejected`.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any, TypeVar

from langchain_core.tools import StructuredTool

from vnlegalagent.agents.hybrid_retrieval import HybridResult, hybrid_search
from vnlegalagent.agents.legal_document_retrieval import DocumentRetrievalResult, retrieve_documents
from vnlegalagent.agents.legal_relationship_retrieval import (
    RelationshipResult,
    retrieve_relationships,
)
from vnlegalagent.agents.legal_relationship_retrieval.service import STRONG_RELATIONSHIPS
from vnlegalagent.agents.temporal_validity_engine import canonical_path, run_temporal_rule_engine
from vnlegalagent.contracts.agents import (
    DocumentRetrievalAction,
    DocumentRetrievalRequest,
    RelationshipRetrievalRequest,
    SemanticRetrievalRequest,
    TemporalValidityRequest,
    ValidityDecision,
)
from vnlegalagent.orchestration.budget import ToolBudget
from vnlegalagent.orchestration.deps import Deps
from vnlegalagent.orchestration.trace import StepRecorder

T = TypeVar("T")

DOCUMENT_TOOL_NAMES: dict[DocumentRetrievalAction, str] = {
    DocumentRetrievalAction.FIND_DOCUMENTS: "find_documents",
    DocumentRetrievalAction.GET_DOCUMENTS_BY_IDS: "get_documents_by_ids",
    DocumentRetrievalAction.GET_CHUNKS_BY_DOCUMENT: "get_chunks_by_document",
    DocumentRetrievalAction.GET_CHUNKS_BY_IDS: "get_chunks_by_ids",
    DocumentRetrievalAction.SEARCH_CHUNKS_BY_DOCUMENT_KEYWORD: "search_chunks_by_document_keyword",
}
SEMANTIC_TOOL = "semantic_search"
RELATIONSHIP_TOOL = "get_incoming_legal_relationships"
TEMPORAL_TOOL = "run_temporal_rule_engine"


class Toolbox:
    """Các lần gọi tool của một lượt chạy, dùng chung một ngân sách số lần gọi."""

    def __init__(self, deps: Deps) -> None:
        self._deps = deps
        self.budget = ToolBudget(deps.limits.max_tool_calls)

    async def _call(
        self,
        step: StepRecorder,
        name: str,
        args: dict[str, Any],
        run: Callable[[], Awaitable[T]],
        summarize: Callable[[T], tuple[dict[str, Any], list[str]]],
    ) -> T:
        rejected: ValueError | None = None
        result: T | None = None
        async with step.tool(name, args) as call:
            self.budget.use()
            try:
                result = await run()
            except ValueError as exc:  # tham số sai: khác kết quả rỗng và khác sự cố hạ tầng
                call.reject(str(exc))
                rejected = exc
            else:
                summary, source_ids = summarize(result)
                call.finish(summary, source_ids=source_ids)
        if rejected is not None:
            raise rejected
        assert result is not None
        return result

    async def documents(
        self, step: StepRecorder, request: DocumentRetrievalRequest
    ) -> DocumentRetrievalResult:
        def summarize(r: DocumentRetrievalResult) -> tuple[dict[str, Any], list[str]]:
            ev = r.evidence
            summary = {
                "documents": len(ev.documents),
                "chunks": len(ev.document_chunks),
                "missing": len(r.missing_ids),
                "ambiguous": r.ambiguous,
            }
            return summary, [d.id for d in ev.documents] + [c.chunk_id for c in ev.document_chunks]

        return await self._call(
            step,
            DOCUMENT_TOOL_NAMES[request.action],
            request.model_dump(mode="json", exclude_defaults=True),
            lambda: retrieve_documents(request, self._deps.documents),
            summarize,
        )

    async def semantic(self, step: StepRecorder, request: SemanticRetrievalRequest) -> HybridResult:
        d = self._deps

        def summarize(r: HybridResult) -> tuple[dict[str, Any], list[str]]:
            matches = r.candidates.matches
            return (
                {"candidates": len(matches), "missing_pointers": len(r.missing_chunk_ids)},
                [m.chunk_id for m in matches],
            )

        return await self._call(
            step,
            SEMANTIC_TOOL,
            request.model_dump(mode="json", exclude_defaults=True),
            lambda: hybrid_search(
                request,
                embedder=d.embedder,
                store=d.semantic,
                documents=d.documents,
                reranker=d.reranker,
                config=d.hybrid,
                lexical=d.lexical,
            ),
            summarize,
        )

    async def relationships(
        self, step: StepRecorder, request: RelationshipRetrievalRequest
    ) -> RelationshipResult:
        d = self._deps

        def summarize(r: RelationshipResult) -> tuple[dict[str, Any], list[str]]:
            def count(nodes: list[Any]) -> int:
                return sum(1 + count(n.affected_by) for n in nodes)

            roots = r.relationships.documents
            return (
                {
                    "roots": len(roots),
                    "related_documents": sum(count(t.affected_by) for t in roots),
                    "truncated": r.truncated,
                },
                [t.document_id for t in roots],
            )

        return await self._call(
            step,
            RELATIONSHIP_TOOL,
            request.model_dump(mode="json", exclude_defaults=True),
            lambda: retrieve_relationships(
                request,
                d.relationships,
                max_depth_limit=d.limits.max_relationship_depth,
                full_traversal=True,
            ),
            summarize,
        )

    async def temporal(
        self, step: StepRecorder, request: TemporalValidityRequest
    ) -> ValidityDecision:
        async def run() -> ValidityDecision:
            return run_temporal_rule_engine(request)

        def summarize(r: ValidityDecision) -> tuple[dict[str, Any], list[str]]:
            hierarchy = [
                {
                    "doc_id": h.doc_id,
                    "path": " / ".join(canonical_path(h.hierarchy_path)),
                    "status": h.status.value,
                    "effective_text": h.effective_text,
                    "valid_from": h.valid_from.isoformat() if h.valid_from else None,
                    "valid_to": h.valid_to.isoformat() if h.valid_to else None,
                }
                for h in r.hierarchy_results
            ]
            summary = {
                "documents": {d.doc_id: d.status.value for d in r.document_results},
                "hierarchy": hierarchy,
                "conflicts": len(r.conflicts),
                "missing_effective_dates": len(r.missing_effective_dates),
            }
            ids = [c for h in r.hierarchy_results for c in h.applied_source_chunk_ids]
            return summary, list(dict.fromkeys(ids))

        return await self._call(
            step, TEMPORAL_TOOL, {"as_of_date": request.as_of_date.isoformat()}, run, summarize
        )


def langchain_tools(deps: Deps) -> list[StructuredTool]:
    """Dạng LangChain của các tool để agent LLM chọn (không dùng ngoài allow-list)."""

    async def find_documents(
        so_ky_hieu: str | None = None,
        title: str | None = None,
        metadata_filters: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        req = DocumentRetrievalRequest(
            action=DocumentRetrievalAction.FIND_DOCUMENTS,
            so_ky_hieu=so_ky_hieu,
            title=title,
            metadata_filters=metadata_filters or {},
        )
        return (await retrieve_documents(req, deps.documents)).model_dump(mode="json")

    async def get_chunks_by_ids(chunk_ids: list[str]) -> dict[str, Any]:
        req = DocumentRetrievalRequest(
            action=DocumentRetrievalAction.GET_CHUNKS_BY_IDS, chunk_ids=chunk_ids
        )
        return (await retrieve_documents(req, deps.documents)).model_dump(mode="json")

    async def semantic_search(
        query: str, doc_ids: list[str] | None = None, top_k: int = 20
    ) -> dict[str, Any]:
        req = SemanticRetrievalRequest(query=query, doc_ids=doc_ids, top_k=top_k)
        result = await hybrid_search(
            req,
            embedder=deps.embedder,
            store=deps.semantic,
            documents=deps.documents,
            reranker=deps.reranker,
            config=deps.hybrid,
            lexical=deps.lexical,
        )
        return result.model_dump(mode="json")

    async def get_incoming_legal_relationships(
        document_ids: list[str], max_depth: int = 3
    ) -> dict[str, Any]:
        # Cấu hình thắng ở test 240 câu: hai chiều, độ sâu 3, chỉ loại cạnh mạnh (F1 hỗn hợp 0,999; 2,2 văn bản/câu so với 11).
        req = RelationshipRetrievalRequest(
            document_ids=document_ids,
            relationship_types=sorted(STRONG_RELATIONSHIPS, key=str),
            max_depth=max_depth,
            include_outgoing=True,
        )
        result = await retrieve_relationships(
            req,
            deps.relationships,
            max_depth_limit=deps.limits.max_relationship_depth,
            full_traversal=True,
        )
        return result.model_dump(mode="json")

    funcs: list[tuple[str, str, Callable[..., Awaitable[dict[str, Any]]]]] = [
        ("find_documents", "Tìm văn bản theo số hiệu, tiêu đề hoặc metadata.", find_documents),
        ("get_chunks_by_ids", "Lấy nội dung đoạn chính thức theo chunk_id.", get_chunks_by_ids),
        (
            SEMANTIC_TOOL,
            "Tìm ứng viên đoạn văn theo nội dung (không phải bằng chứng).",
            semantic_search,
        ),
        (
            RELATIONSHIP_TOOL,
            "Lấy cây văn bản tác động tới các văn bản cho trước.",
            get_incoming_legal_relationships,
        ),
    ]
    return [StructuredTool.from_function(coroutine=fn, name=n, description=d) for n, d, fn in funcs]
