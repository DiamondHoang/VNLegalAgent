from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from vnlegalagent.contracts.agents import (
    DocumentChunk,
    DocumentMetadata,
    EvidenceFusionRequest,
    RelationshipNode,
    RelationshipTree,
    RetrievalContext,
    ScoredDocumentChunk,
)
from vnlegalagent.contracts.runs import Diagnostic

_STAGE = "evidence_fusion"
FusionOrder = Literal[
    "as_is", "reading", "score"
]  # thứ tự đoạn trong ngữ cảnh gộp; ngữ cảnh bị cắt theo ngân sách nên thứ tự quyết định đoạn nào còn lại


def _chunk_no(chunk_id: str) -> int:
    try:
        return int(chunk_id.split("_")[1])
    except (IndexError, ValueError):
        return 0


def _order_chunks(
    chunks: list[ScoredDocumentChunk], order: FusionOrder
) -> list[ScoredDocumentChunk]:
    if order == "as_is":
        return chunks
    first_seen = {d: i for i, d in enumerate(dict.fromkeys(c.doc_id for c in chunks))}

    def reading(c: ScoredDocumentChunk) -> tuple[int, int]:
        return (first_seen[c.doc_id], _chunk_no(c.chunk_id))

    if order == "reading":
        return sorted(chunks, key=reading)
    # "score": đoạn có điểm ngữ nghĩa lên trước (điểm cao trước), đoạn không có điểm theo thứ tự đọc
    return sorted(
        chunks, key=lambda c: (c.semantic_score is None, -(c.semantic_score or 0.0), *reading(c))
    )


class FusionResult(BaseModel):
    context: RetrievalContext
    diagnostics: list[Diagnostic] = Field(default_factory=list)


def _diag(code: str, detail: str, ids: list[str]) -> Diagnostic:
    return Diagnostic(code=code, stage=_STAGE, source_ids=ids, detail=detail, blocking=False)


def _chunk_key(chunk: DocumentChunk) -> dict[str, object]:
    return chunk.model_dump(exclude={"id"})  # `id` là định danh cục bộ của PostgreSQL


def _merge_children(into: list[RelationshipNode], more: list[RelationshipNode]) -> None:
    existing = {n.model_dump_json() for n in into}
    for node in more:
        if node.model_dump_json() not in existing:
            into.append(node)
            existing.add(node.model_dump_json())


def fuse_evidence(request: EvidenceFusionRequest, *, order: FusionOrder = "score") -> FusionResult:
    diagnostics: list[Diagnostic] = []

    documents: dict[str, DocumentMetadata] = {}
    chunks: dict[str, DocumentChunk] = {}
    for evidence in request.document_evidence:
        for doc in evidence.documents:
            kept = documents.setdefault(doc.id, doc)
            if kept is not doc and kept != doc:
                diagnostics.append(
                    _diag(
                        "metadata_conflict",
                        "cùng ID văn bản nhưng metadata khác nhau; giữ bản gặp đầu",
                        [doc.id],
                    )
                )
        for chunk in evidence.document_chunks:
            kept_chunk = chunks.setdefault(chunk.chunk_id, chunk)
            if kept_chunk is not chunk and _chunk_key(kept_chunk) != _chunk_key(chunk):
                diagnostics.append(
                    _diag(
                        "content_conflict",
                        "cùng chunk_id nhưng nội dung khác nhau; giữ bản gặp đầu",
                        [chunk.chunk_id],
                    )
                )

    scores: dict[str, float] = {}
    for group in request.semantic_candidates:
        for match in group.matches:
            scores[match.chunk_id] = max(match.score, scores.get(match.chunk_id, match.score))

    for chunk_id in dict.fromkeys(c for c in scores if c not in chunks):
        diagnostics.append(
            _diag(
                "missing_pointer",
                "ứng viên ngữ nghĩa không có đoạn chính thức tương ứng",
                [chunk_id],
            )
        )
    for doc_id in dict.fromkeys(c.doc_id for c in chunks.values() if c.doc_id not in documents):
        diagnostics.append(
            _diag("missing_document", "đoạn thuộc văn bản không có metadata", [doc_id])
        )

    trees: dict[str, RelationshipTree] = {}
    for group_ in request.legal_relationships:
        for tree in group_.documents:
            if tree.document_id not in trees:
                trees[tree.document_id] = tree.model_copy(deep=True)
            else:
                merged = trees[tree.document_id]
                if merged.metadata is None:
                    merged.metadata = tree.metadata
                _merge_children(merged.affected_by, tree.affected_by)

    context = RetrievalContext(
        documents=list(documents.values()),
        document_chunks=_order_chunks(
            [
                ScoredDocumentChunk(**c.model_dump(), semantic_score=scores.get(c.chunk_id))
                for c in chunks.values()
            ],
            order,
        ),
        relationship_trees=list(trees.values()),
    )
    return FusionResult(context=context, diagnostics=diagnostics)
