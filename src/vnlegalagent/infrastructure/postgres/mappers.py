"""Map database rows onto the shared Pydantic contracts (member A).

The contracts use ``extra="forbid"``, so a row carrying an unexpected column
fails loudly rather than silently widening the evidence shape. These mappers
therefore select explicitly rather than splatting the whole record.

Null handling is not an edge case in this dataset: 10.479 of 11.337 documents
have no ``ngay_het_hieu_luc``, 2.902 have no ``nganh``, and 62.982 chunks have
an empty ``hierarchy_path`` together with a ``NULL`` ``chunk_type``.
"""

from __future__ import annotations

import json
from datetime import date, datetime
from typing import Any, Mapping

from vnlegalagent.contracts import DocumentChunk, DocumentMetadata

DOCUMENT_FIELDS: tuple[str, ...] = (
    "id",
    "title",
    "so_ky_hieu",
    "ngay_ban_hanh",
    "loai_van_ban",
    "ngay_co_hieu_luc",
    "ngay_het_hieu_luc",
    "nganh",
    "linh_vuc",
    "co_quan_ban_hanh",
    "chuc_danh",
    "nguoi_ky",
    "pham_vi",
    "tinh_trang_hieu_luc",
    "has_relationship",
)

CHUNK_FIELDS: tuple[str, ...] = (
    "id",
    "qdrant_id",
    "chunk_id",
    "doc_id",
    "chunk_type",
    "hierarchy_path",
    "content_text",
)


def _as_date(value: Any) -> date | None:
    if value is None or isinstance(value, date) and not isinstance(value, datetime):
        return value
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, str):
        return date.fromisoformat(value)
    raise TypeError(f"Cannot interpret {value!r} as a date")


def _as_hierarchy(value: Any) -> dict[str, Any]:
    """Return ``hierarchy_path`` as a dict.

    asyncpg hands back ``jsonb`` as ``str`` unless a codec is registered, so
    this tolerates both. ``NULL`` becomes ``{}`` because the contract declares
    the field non-optional and the column defaults to ``'{}'::jsonb``.
    """
    if value is None:
        return {}
    if isinstance(value, dict):
        return value
    if isinstance(value, (str, bytes, bytearray)):
        decoded = json.loads(value)
        return decoded if isinstance(decoded, dict) else {}
    raise TypeError(f"Cannot interpret {value!r} as hierarchy_path")


def to_document_metadata(row: Mapping[str, Any]) -> DocumentMetadata:
    """Map one ``documents`` row onto :class:`DocumentMetadata`."""
    return DocumentMetadata(
        id=str(row["id"]),
        title=row["title"],
        so_ky_hieu=row["so_ky_hieu"],
        ngay_ban_hanh=_as_date(row["ngay_ban_hanh"]),
        loai_van_ban=row["loai_van_ban"],
        ngay_co_hieu_luc=_as_date(row["ngay_co_hieu_luc"]),
        ngay_het_hieu_luc=_as_date(row["ngay_het_hieu_luc"]),
        nganh=row["nganh"],
        linh_vuc=row["linh_vuc"],
        co_quan_ban_hanh=row["co_quan_ban_hanh"],
        chuc_danh=row["chuc_danh"],
        nguoi_ky=row["nguoi_ky"],
        pham_vi=row["pham_vi"],
        tinh_trang_hieu_luc=row["tinh_trang_hieu_luc"],
        has_relationship=bool(row["has_relationship"]),
    )


def to_document_chunk(row: Mapping[str, Any]) -> DocumentChunk:
    """Map one ``document_chunks`` row onto :class:`DocumentChunk`."""
    return DocumentChunk(
        id=int(row["id"]),
        qdrant_id=str(row["qdrant_id"]),
        chunk_id=str(row["chunk_id"]),
        doc_id=str(row["doc_id"]),
        chunk_type=row["chunk_type"],
        hierarchy_path=_as_hierarchy(row["hierarchy_path"]),
        content_text=row["content_text"],
    )


def to_document_metadata_list(rows) -> list[DocumentMetadata]:
    return [to_document_metadata(row) for row in rows]


def to_document_chunk_list(rows) -> list[DocumentChunk]:
    return [to_document_chunk(row) for row in rows]


__all__ = [
    "CHUNK_FIELDS",
    "DOCUMENT_FIELDS",
    "to_document_chunk",
    "to_document_chunk_list",
    "to_document_metadata",
    "to_document_metadata_list",
]
