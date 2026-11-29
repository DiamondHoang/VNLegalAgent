from __future__ import annotations

import re

from pydantic import BaseModel, Field

from vnlegalagent.contracts.agents import (
    DocumentChunk,
    DocumentEvidence,
    DocumentMetadata,
    DocumentRetrievalAction,
    DocumentRetrievalRequest,
)
from vnlegalagent.ports.document_store import DocumentStore

_A = DocumentRetrievalAction
_QUOTES = "'" + chr(0x2018) + chr(0x2019)  # nháy đơn đầu chuỗi do export


class DocumentRetrievalResult(BaseModel):
    evidence: DocumentEvidence
    missing_ids: list[str] = Field(default_factory=list)
    ambiguous: bool = False  # số hiệu trùng giữa nhiều văn bản: không chọn bừa (FR-009a)
    candidates: list[DocumentMetadata] = Field(default_factory=list)


# Trường lọc hợp lệ (khớp `_FILTERABLE` của kho Postgres; có test kiểm hai danh sách bằng nhau)
FILTERABLE_FIELDS = frozenset({
    "title", "so_ky_hieu", "loai_van_ban", "nganh", "linh_vuc", "co_quan_ban_hanh",
    "chuc_danh", "nguoi_ky", "pham_vi", "tinh_trang_hieu_luc", "has_relationship",
})  # fmt: skip


def sanitize_metadata_filters(filters: dict[str, object] | None) -> dict[str, object]:
    """Bỏ bộ lọc LLM bịa (trường lạ như `document_type`, giá trị danh sách/dict) thay vì làm hỏng cả lượt."""
    return {
        k: v
        for k, v in (filters or {}).items()
        if k in FILTERABLE_FIELDS and isinstance(v, str | bool) and v != ""
    }


def normalize_so_ky_hieu(value: str) -> str:
    """Chuẩn hóa khoảng trắng và dấu nháy đầu chuỗi do export; không sửa số hiệu hiển thị gốc."""
    return re.sub(r"\s+", " ", value).strip().lstrip(_QUOTES).strip()


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)  # tham số sai, khác với kết quả rỗng hợp lệ


def _unique(items: list[str]) -> list[str]:
    return list(dict.fromkeys(items))


async def _hydrate_documents(
    store: DocumentStore, chunks: list[DocumentChunk]
) -> list[DocumentMetadata]:
    ids = _unique([c.doc_id for c in chunks])
    return await store.get_documents_by_ids(ids) if ids else []


async def retrieve_documents(
    request: DocumentRetrievalRequest, store: DocumentStore
) -> DocumentRetrievalResult:
    action = request.action

    if action == _A.FIND_DOCUMENTS:
        so = normalize_so_ky_hieu(request.so_ky_hieu) if request.so_ky_hieu else None
        title = request.title.strip() if request.title else None
        _require(
            bool(so or title or request.metadata_filters),
            "FIND_DOCUMENTS cần số hiệu, tiêu đề hoặc bộ lọc",
        )
        found = await store.find_documents(
            so_ky_hieu=so,
            title=title,
            metadata_filters=sanitize_metadata_filters(request.metadata_filters) or None,
        )
        ambiguous = so is not None and len(found) > 1
        return DocumentRetrievalResult(
            evidence=DocumentEvidence(documents=found, document_chunks=[]),
            ambiguous=ambiguous,
            candidates=found if ambiguous else [],
        )

    if action == _A.GET_DOCUMENTS_BY_IDS:
        _require(bool(request.document_ids), "GET_DOCUMENTS_BY_IDS cần document_ids không rỗng")
        docs = await store.get_documents_by_ids(request.document_ids)
        got = {d.id for d in docs}
        return DocumentRetrievalResult(
            evidence=DocumentEvidence(documents=docs, document_chunks=[]),
            missing_ids=[i for i in request.document_ids if i not in got],
        )

    if action == _A.GET_CHUNKS_BY_IDS:
        _require(bool(request.chunk_ids), "GET_CHUNKS_BY_IDS cần chunk_ids không rỗng")
        chunks = await store.get_chunks_by_ids(request.chunk_ids)
        got_chunks = {c.chunk_id for c in chunks}
        return DocumentRetrievalResult(
            evidence=DocumentEvidence(
                documents=await _hydrate_documents(store, chunks), document_chunks=chunks
            ),
            missing_ids=[i for i in request.chunk_ids if i not in got_chunks],
        )

    if action == _A.GET_CHUNKS_BY_DOCUMENT:
        _require(bool(request.document_ids), "GET_CHUNKS_BY_DOCUMENT cần document_ids không rỗng")
        chunks = []
        for doc_id in request.document_ids:
            chunks += await store.get_chunks_by_document(doc_id, request.hierarchy_path)
        docs = await store.get_documents_by_ids(request.document_ids)
        got = {d.id for d in docs}
        return DocumentRetrievalResult(
            evidence=DocumentEvidence(documents=docs, document_chunks=chunks),
            missing_ids=[i for i in request.document_ids if i not in got],
        )

    if action == _A.SEARCH_CHUNKS_BY_DOCUMENT_KEYWORD:
        _require(bool(request.document_ids), "tìm từ khóa cần danh sách văn bản tác động")
        _require(bool(request.affected_document_id), "tìm từ khóa cần ID văn bản bị tác động")
        _require(bool(request.keyword and request.keyword.strip()), "tìm từ khóa cần keyword")
        assert request.keyword is not None
        chunks = []
        for doc_id in request.document_ids:  # chỉ tìm trong nguồn tác động
            chunks += await store.search_chunks_by_keyword(doc_id, request.keyword.strip())
        return DocumentRetrievalResult(
            evidence=DocumentEvidence(
                documents=await _hydrate_documents(store, chunks), document_chunks=chunks
            )
        )

    raise ValueError(f"action không hỗ trợ: {action}")  # pragma: no cover
