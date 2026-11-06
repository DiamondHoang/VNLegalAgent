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

#: 587 of the 11.337 ``so_ky_hieu`` values start with an apostrophe, left
#: behind by the Excel export that produced the source sheet. Matching them
#: raw loses 9 documents outright and -- worse -- in 207 cases returns a
#: *different* province's document under the same number while silently
#: dropping the apostrophe-prefixed one. ``ltrim`` on both sides fixes that;
#: there is no index on ``so_ky_hieu``, so the function costs nothing.
#: The three calls mirror ``keyword.normalise_so_ky_hieu`` step for step
#: (strip -> lstrip apostrophe -> strip) so the two cannot drift apart.
#: ``documents`` holds 11.337 rows, so a sequential scan is sub-millisecond and
#: no extra index is warranted. ``ORDER BY ngay_ban_hanh DESC NULLS LAST`` puts
#: the newest of a duplicated ``so_ky_hieu`` first — 842 values are shared by
#: more than one document, one by as many as 35.
FIND_DOCUMENTS_BASE = f"""
SELECT {DOCUMENT_COLUMNS}
FROM documents
WHERE ($1::text IS NULL
       OR btrim(ltrim(btrim(so_ky_hieu), ''''))
          = btrim(ltrim(btrim($1::text), '''')))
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
#: ``ESCAPE`` chỉ hợp lệ với dạng vô hướng ``x ILIKE pattern ESCAPE c``.
#: Ghép nó vào ``ILIKE ANY(array)`` là lỗi cú pháp, nên câu lệnh này CHƯA BAO
#: GIỜ chạy được: mọi lần gọi search_chunks_by_document_keyword đều ném
#: PostgresSyntaxError. Không test nào bắt được vì unit test chạy trên store
#: giả (không có SQL), còn test integration thì bị bỏ qua khi thiếu biến môi
#: trường — nên tool này hỏng im lặng cho tới khi bộ đối chứng agent chạm vào.
#:
#: Trải phẳng mảng bằng ``unnest`` rồi so từng mẫu một, để giữ ESCAPE tường
#: minh. Có thể bỏ hẳn ESCAPE vì gạch chéo ngược vốn là mặc định của
#: PostgreSQL, nhưng dựa vào một mặc định của máy chủ cho một chuyện liên
#: quan tới đúng/sai thì không đáng.
SEARCH_CHUNKS_BY_DOCUMENT_KEYWORD = f"""
SELECT {CHUNK_COLUMNS}
FROM document_chunks
WHERE doc_id = ANY($1::text[])
  AND EXISTS (
      SELECT 1 FROM unnest($2::text[]) AS pattern
      WHERE content_text ILIKE pattern ESCAPE '\\'
  )
ORDER BY doc_id, id
LIMIT $3
"""

#: Rung 2 of the title ladder: the same substring test, run on the folded
#: title so missing diacritics and casing stop mattering. ``vnlegal_fold`` is
#: IMMUTABLE and indexed, so this uses ``documents_title_fold_trgm_idx``
#: rather than scanning. LIKE, not ILIKE: folding has already lowercased both
#: sides, and ILIKE on top would only cost time.
FIND_DOCUMENTS_FOLDED_TITLE = f"""
SELECT {DOCUMENT_COLUMNS}
FROM documents
WHERE vnlegal_fold(title) LIKE '%' || vnlegal_fold($1) || '%'
ORDER BY ngay_ban_hanh DESC NULLS LAST, id
LIMIT $2
"""

#: Rung 3: trigram matching, for typos and reordered words.
#:
#: ``word_similarity(query, title)`` — argument order matters. It asks how
#: well the *first* argument matches some stretch of the second. The reverse,
#: and plain ``similarity()``, both compare whole strings; against a
#: 100-character title a 20-character query would score near zero and the
#: threshold would never fire.
#:
#: ``title_score`` rides along for ordering. The mappers select named columns
#: from ``DOCUMENT_FIELDS``, so the extra column is ignored, not rejected.
FIND_DOCUMENTS_SIMILAR_TITLE = f"""
SELECT {DOCUMENT_COLUMNS},
       word_similarity(vnlegal_fold($1), vnlegal_fold(title)) AS title_score
FROM documents
WHERE title IS NOT NULL
  AND word_similarity(vnlegal_fold($1), vnlegal_fold(title)) >= $2
ORDER BY title_score DESC, ngay_ban_hanh DESC NULLS LAST, id
LIMIT $3
"""

#: Mấy khoản ĐẦU của mỗi Điều được hỏi, cho ngữ cảnh đưa vào cross-encoder.
#:
#: Một lượt cho cả lô thay vì một truy vấn mỗi ứng viên: ở độ sâu 200 thì đó
#: là chênh lệch giữa 1 và 200 vòng đi về.
#:
#: ``WITH ORDINALITY`` giữ thứ tự khoá đầu vào, nên người gọi ghép kết quả về
#: đúng ô mà không cần so lại chuỗi.
#:
#: ``ORDER BY id`` là thứ tự nạp, tức thứ tự trong ``document_chunks.json``,
#: tức thứ tự khoản trong điều. Thí nghiệm đọc tuần tự chính file đó, nên hai
#: bên chọn đúng cùng một khoản. Nếu một ngày job nạp đổi sang ghi song song
#: thì giả định này gãy mà không có lỗi nào bật ra.
#:
#: ``doc_id`` đứng trước trong vị từ để ``document_chunks_doc_id_idx`` thu
#: 672.614 dòng xuống nhiều nhất 1.884 trước khi jsonpath chạy.
GET_FIRST_CLAUSES_OF_DIEU = """
SELECT v.ord AS ord, c.chunk_id AS chunk_id, c.content_text AS content_text
FROM unnest($1::text[], $2::text[]) WITH ORDINALITY AS v(doc_id, path, ord)
CROSS JOIN LATERAL (
    SELECT chunk_id, content_text
    FROM document_chunks
    WHERE doc_id = v.doc_id
      AND hierarchy_path @? v.path::jsonpath
    ORDER BY id
    LIMIT $3::int
) AS c
ORDER BY v.ord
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
    "FIND_DOCUMENTS_FOLDED_TITLE",
    "FIND_DOCUMENTS_SIMILAR_TITLE",
    "FIND_DOCUMENTS_TAIL",
    "GET_CHUNKS_BY_DOCUMENT_BASE",
    "GET_CHUNKS_BY_DOCUMENT_TAIL",
    "GET_CHUNKS_BY_IDS",
    "GET_DOCUMENTS_BY_IDS",
    "SEARCH_CHUNKS_BY_DOCUMENT_KEYWORD",
    "SMALL_DOMAIN_COLUMNS",
    "build_metadata_filters",
]
