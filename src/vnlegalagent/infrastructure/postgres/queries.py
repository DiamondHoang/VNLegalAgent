"""Parameterised SQL for document and chunk retrieval (member A).

Every statement here is a constant. User- and LLM-supplied values reach
PostgreSQL exclusively through ``$n`` bind parameters; the only strings ever
concatenated into a statement are column names drawn from
:data:`ALLOWED_METADATA_COLUMNS`, which is a closed frozenset defined in this
file. There is no code path that lets a model emit SQL.
"""

from __future__ import annotations

from typing import Any

from .errors import UnknownMetadataField

#: Columns of ``documents`` that may be used as equality filters.
#:
#: Deliberately excludes the date columns: they need range semantics rather
#: than equality, and temporal reasoning belongs to a different agent.
ALLOWED_METADATA_COLUMNS: frozenset[str] = frozenset(
    {
        "loai_van_ban",
        "tinh_trang_hieu_luc",
        "pham_vi",
        "nganh",
        "linh_vuc",
        "co_quan_ban_hanh",
        "chuc_danh",
        "nguoi_ky",
    }
)

#: Small, closed value domains measured on the dataset. Exposed so the tool
#: layer can advertise them to the model instead of letting it invent strings.
SMALL_DOMAIN_COLUMNS: frozenset[str] = frozenset(
    {"loai_van_ban", "tinh_trang_hieu_luc", "pham_vi"}
)

DOCUMENT_COLUMNS = """
    id, title, so_ky_hieu, ngay_ban_hanh, loai_van_ban,
    ngay_co_hieu_luc, ngay_het_hieu_luc, nganh, linh_vuc,
    co_quan_ban_hanh, chuc_danh, nguoi_ky, pham_vi,
    tinh_trang_hieu_luc, has_relationship
"""

CHUNK_COLUMNS = """
    id, qdrant_id, chunk_id, doc_id, chunk_type, hierarchy_path, content_text
"""

#: ``documents`` holds 11.337 rows, so a sequential scan is sub-millisecond and
#: no extra index is warranted. ``ORDER BY ngay_ban_hanh DESC NULLS LAST`` puts
#: the newest of a duplicated ``so_ky_hieu`` first — 842 values are shared by
#: more than one document, one by as many as 35.
FIND_DOCUMENTS_BASE = f"""
SELECT {DOCUMENT_COLUMNS}
FROM documents
WHERE ($1::text IS NULL OR so_ky_hieu = $1)
  AND ($2::text IS NULL OR title ILIKE '%' || $2 || '%')
"""

FIND_DOCUMENTS_TAIL = """
ORDER BY ngay_ban_hanh DESC NULLS LAST, id
LIMIT {limit_placeholder}
"""

#: ``array_position`` preserves the caller's ordering. For the semantic lane
#: that ordering *is* the ranking, so losing it loses the search result.
GET_DOCUMENTS_BY_IDS = f"""
SELECT {DOCUMENT_COLUMNS}
FROM documents
WHERE id = ANY($1::text[])
ORDER BY array_position($1::text[], id)
"""

GET_CHUNKS_BY_IDS = f"""
SELECT {CHUNK_COLUMNS}
FROM document_chunks
WHERE chunk_id = ANY($1::text[])
ORDER BY array_position($1::text[], chunk_id)
"""

#: A single document can hold up to 1.884 chunks, so LIMIT/OFFSET is mandatory.
GET_CHUNKS_BY_DOCUMENT_BASE = f"""
SELECT {CHUNK_COLUMNS}
FROM document_chunks
WHERE doc_id = ANY($1::text[])
"""

GET_CHUNKS_BY_DOCUMENT_TAIL = """
ORDER BY doc_id, id
LIMIT {limit_placeholder} OFFSET {offset_placeholder}
"""

#: ``doc_id`` first: ``document_chunks_doc_id_idx`` narrows 672.614 rows to at
#: most 1.884 before the pattern match runs, which is why no trigram index is
#: needed. The ``doc_id`` predicate is also a correctness requirement — a
#: keyword search that is not scoped to the affecting document would return
#: chunks from unrelated documents that happen to cite the same number.
SEARCH_CHUNKS_BY_DOCUMENT_KEYWORD = f"""
SELECT {CHUNK_COLUMNS}
FROM document_chunks
WHERE doc_id = ANY($1::text[])
  AND content_text ILIKE ANY($2::text[]) ESCAPE '\\'
ORDER BY doc_id, id
LIMIT $3
"""

COUNT_DOCUMENTS = "SELECT count(*) FROM documents"
COUNT_CHUNKS = "SELECT count(*) FROM document_chunks"
COUNT_DOCUMENTS_WITH_RELATIONSHIP = (
    "SELECT count(*) FROM documents WHERE has_relationship"
)


def build_metadata_filters(
    metadata_filters: dict[str, Any] | None,
    first_index: int,
) -> tuple[str, list[Any], int]:
    """Turn a filter mapping into ``AND col = $n`` fragments.

    Raises :class:`UnknownMetadataField` for any key outside the allow-list.
    Column names are substituted from the allow-list itself — never from the
    caller's string — and values always travel as bind parameters.
    """
    if not metadata_filters:
        return "", [], first_index

    fragments: list[str] = []
    params: list[Any] = []
    index = first_index
    for key in sorted(metadata_filters):
        if key not in ALLOWED_METADATA_COLUMNS:
            raise UnknownMetadataField(key, ALLOWED_METADATA_COLUMNS)
        column = next(name for name in ALLOWED_METADATA_COLUMNS if name == key)
        fragments.append(f"AND {column} = ${index}")
        params.append(metadata_filters[key])
        index += 1
    return "\n".join(fragments), params, index


__all__ = [
    "ALLOWED_METADATA_COLUMNS",
    "CHUNK_COLUMNS",
    "COUNT_CHUNKS",
    "COUNT_DOCUMENTS",
    "COUNT_DOCUMENTS_WITH_RELATIONSHIP",
    "DOCUMENT_COLUMNS",
    "FIND_DOCUMENTS_BASE",
    "FIND_DOCUMENTS_TAIL",
    "GET_CHUNKS_BY_DOCUMENT_BASE",
    "GET_CHUNKS_BY_DOCUMENT_TAIL",
    "GET_CHUNKS_BY_IDS",
    "GET_DOCUMENTS_BY_IDS",
    "SEARCH_CHUNKS_BY_DOCUMENT_KEYWORD",
    "SMALL_DOMAIN_COLUMNS",
    "build_metadata_filters",
]
