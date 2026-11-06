"""PostgreSQL implementation of the :class:`DocumentStore` port (member A).

The five methods mirror the five ``DocumentRetrievalAction`` values one-to-one.
Each runs exactly one constant, parameterised statement; none accepts SQL from
its caller.

The port declares the required signatures. Where this adapter needs more
control than the port exposes — ``limit`` and ``offset`` for the chunk
listing, for instance — the extra arguments are keyword-only *with defaults*,
so the class still satisfies the Protocol and ``ports/`` (a shared file) needs
no change.
"""

from __future__ import annotations

from typing import Any

from vnlegalagent.contracts import DocumentChunk, DocumentMetadata
from vnlegalagent.contracts.common import HierarchyPath

from . import queries
from .errors import TitleSearchUnavailable, TooManyIdentifiers
from .hierarchy import HierarchyPredicate, compile_from_contract, label_jsonpath
from .keyword import keyword_variants, to_like_patterns
from .mappers import to_document_chunk_list, to_document_metadata_list
from .title_search import clamp_similarity

#: A single document holds at most 1.884 chunks; 50 is a readable page.
DEFAULT_CHUNK_LIMIT = 50
MAX_CHUNK_LIMIT = 500

#: ``so_ky_hieu`` is not a key — 842 values are shared, one by 35 documents —
#: so a find can legitimately return many rows.
DEFAULT_DOCUMENT_LIMIT = 50
MAX_DOCUMENT_LIMIT = 200

#: Adapter discipline, applied identically to every array argument.
MAX_IDENTIFIERS = 200

#: Keyword hits are extremely sparse: median 1 matching chunk per pair, max 4.
DEFAULT_KEYWORD_LIMIT = 20
MAX_KEYWORD_LIMIT = 100


def _clamp(value: int | None, default: int, maximum: int) -> int:
    if value is None:
        return default
    return max(1, min(int(value), maximum))


def _check_identifiers(parameter: str, values: list[str]) -> None:
    if len(values) > MAX_IDENTIFIERS:
        raise TooManyIdentifiers(parameter, len(values), MAX_IDENTIFIERS)


class PostgresDocumentStore:
    """Read official document metadata and text from PostgreSQL."""

    def __init__(self, pool: Any) -> None:
        self._pool = pool

    async def _fetch(self, statement: str, *params: Any) -> list[Any]:
        async with self._pool.acquire() as connection:
            return await connection.fetch(statement, *params)

    async def find_documents(
        self,
        *,
        so_ky_hieu: str | None = None,
        title: str | None = None,
        metadata_filters: dict[str, Any] | None = None,
        limit: int | None = None,
    ) -> list[DocumentMetadata]:
        """Find documents by exact number, title substring and metadata.

        Returns a *list* by design. Callers must never assume one result:
        842 ``so_ky_hieu`` values and 190 titles are shared by more than one
        document.

        "Exact" is modulo the leading apostrophe that 587 of the stored
        numbers carry from the Excel export; FIND_DOCUMENTS_BASE strips it
        on both sides, so either spelling finds both.
        """
        filter_sql, filter_params, next_index = queries.build_metadata_filters(
            metadata_filters, first_index=3
        )
        effective_limit = _clamp(limit, DEFAULT_DOCUMENT_LIMIT, MAX_DOCUMENT_LIMIT)
        statement = (
            queries.FIND_DOCUMENTS_BASE
            + ("\n" + filter_sql if filter_sql else "")
            + queries.FIND_DOCUMENTS_TAIL.format(limit_placeholder=f"${next_index}")
        )
        params: list[Any] = [so_ky_hieu, title, *filter_params, effective_limit]
        rows = await self._fetch(statement, *params)
        return to_document_metadata_list(rows)

    async def find_documents_by_folded_title(
        self,
        title: str,
        *,
        limit: int | None = None,
    ) -> list[DocumentMetadata]:
        """Substring search on the diacritic-folded title.

        Strictly wider than :meth:`find_documents`: anything the exact rung
        matches, this matches too. It exists as a separate call rather than a
        flag so the service can report which rung actually answered, and so
        the migration dependency is isolated to the two methods that need it.
        """
        effective_limit = _clamp(limit, DEFAULT_DOCUMENT_LIMIT, MAX_DOCUMENT_LIMIT)
        rows = await self._fetch_title(
            queries.FIND_DOCUMENTS_FOLDED_TITLE, title, effective_limit
        )
        return to_document_metadata_list(rows)

    async def find_documents_by_title_similarity(
        self,
        title: str,
        *,
        min_similarity: float | None = None,
        limit: int | None = None,
    ) -> list[DocumentMetadata]:
        """Trigram search over titles, ordered by match quality.

        The threshold is clamped rather than taken as given: the caller may be
        an LLM, and a threshold of 0 would turn this into "every document,
        ranked", which is not a document-lane answer.
        """
        effective_limit = _clamp(limit, DEFAULT_DOCUMENT_LIMIT, MAX_DOCUMENT_LIMIT)
        threshold = clamp_similarity(min_similarity)
        rows = await self._fetch_title(
            queries.FIND_DOCUMENTS_SIMILAR_TITLE, title, threshold, effective_limit
        )
        return to_document_metadata_list(rows)

    async def _fetch_title(self, statement: str, *params: Any) -> list[Any]:
        """Run a widened-title statement, naming the migration if it is absent.

        asyncpg reports a missing function as SQLSTATE 42883 and a missing
        type/extension object as 42704. Matching on the code keeps this from
        importing asyncpg at module scope, which the adapter otherwise avoids
        so the package stays importable without a database driver installed.
        """
        try:
            return await self._fetch(statement, *params)
        except Exception as exc:  # noqa: BLE001 - re-raised below, narrowed by sqlstate
            if getattr(exc, "sqlstate", None) in {"42883", "42704"}:
                raise TitleSearchUnavailable(str(exc)) from exc
            raise

    async def get_documents_by_ids(
        self,
        document_ids: list[str],
    ) -> list[DocumentMetadata]:
        """Fetch metadata for known document IDs, preserving input order.

        Returning fewer rows than IDs requested is normal, not an error: an ID
        may name a document that exists only as a relationship endpoint. The
        caller decides what to do about the gap.
        """
        if not document_ids:
            return []
        _check_identifiers("document_ids", document_ids)
        rows = await self._fetch(queries.GET_DOCUMENTS_BY_IDS, list(document_ids))
        return to_document_metadata_list(rows)

    async def get_chunks_by_document(
        self,
        document_ids: list[str],
        *,
        hierarchy_path: HierarchyPath | None = None,
        hierarchy: HierarchyPredicate | None = None,
        limit: int | None = None,
        offset: int = 0,
    ) -> list[DocumentChunk]:
        """Fetch chunks for documents, optionally narrowed by hierarchy.

        ``hierarchy`` accepts an already-compiled predicate (the flat ASCII
        tool surface builds one); ``hierarchy_path`` accepts the contract's
        nested dict. Supplying both is a programming error.
        """
        if not document_ids:
            return []
        _check_identifiers("document_ids", document_ids)
        if hierarchy is not None and hierarchy_path:
            raise ValueError("Pass either hierarchy or hierarchy_path, not both")

        predicate = hierarchy if hierarchy is not None else compile_from_contract(
            hierarchy_path
        )
        predicate_sql, predicate_params, next_index = predicate.render(2)
        effective_limit = _clamp(limit, DEFAULT_CHUNK_LIMIT, MAX_CHUNK_LIMIT)
        statement = (
            queries.GET_CHUNKS_BY_DOCUMENT_BASE
            + (f"  AND {predicate_sql}\n" if predicate_sql else "")
            + queries.GET_CHUNKS_BY_DOCUMENT_TAIL.format(
                limit_placeholder=f"${next_index}",
                offset_placeholder=f"${next_index + 1}",
            )
        )
        params: list[Any] = [
            list(document_ids),
            *predicate_params,
            effective_limit,
            max(0, int(offset)),
        ]
        rows = await self._fetch(statement, *params)
        return to_document_chunk_list(rows)

    async def get_chunks_by_ids(
        self,
        chunk_ids: list[str],
    ) -> list[DocumentChunk]:
        """Fetch authoritative text for known chunk IDs, in the given order.

        This is where the semantic lane lands. The input order *is* the
        semantic ranking, so ``array_position`` ordering is load-bearing.
        """
        if not chunk_ids:
            return []
        _check_identifiers("chunk_ids", chunk_ids)
        rows = await self._fetch(queries.GET_CHUNKS_BY_IDS, list(chunk_ids))
        return to_document_chunk_list(rows)

    async def get_first_clauses_of_dieu(
        self,
        keys: list[tuple[str, str]],
        *,
        limit: int,
    ) -> list[list[tuple[str, str]]]:
        """Mấy khoản ĐẦU của từng Điều được hỏi, giữ đúng thứ tự khoá.

        Khoá là ``(doc_id, nhãn Điều)``. Trả về một danh sách song song với
        ``keys``: ô thứ i là các cặp ``(chunk_id, nguyên văn)`` của khoá thứ i,
        xếp theo thứ tự khoản trong điều.

        **Không nằm trong port.** Đây không phải một
        ``DocumentRetrievalAction``; nó là tiện ích cho khâu chấm lại, và nhét
        nó vào port sẽ buộc mọi bản cài đặt khác phải hiện thực một thứ chỉ
        cross-encoder cần.

        Người gọi phải tự loại chính chunk đang xét ra khỏi kết quả: nó
        thường là một trong những khoản đầu, và điều khoản không được làm ngữ
        cảnh cho chính nó.
        """
        if not keys:
            return []
        _check_identifiers("dieu_keys", [doc_id for doc_id, _ in keys])
        rows = await self._fetch(
            queries.GET_FIRST_CLAUSES_OF_DIEU,
            [doc_id for doc_id, _ in keys],
            [label_jsonpath(label) for _, label in keys],
            int(limit),
        )
        buckets: list[list[tuple[str, str]]] = [[] for _ in keys]
        for row in rows:
            buckets[int(row["ord"]) - 1].append(
                (str(row["chunk_id"]), str(row["content_text"] or ""))
            )
        return buckets

    async def search_chunks_by_document_keyword(
        self,
        document_ids: list[str],
        *,
        keyword: str,
        title: str | None = None,
        include_title_fallback: bool = False,
        limit: int | None = None,
    ) -> list[DocumentChunk]:
        """Find chunks inside given documents that mention ``keyword``.

        ``document_ids`` names the *affecting* documents and is always part of
        the predicate: an unscoped search would return chunks from unrelated
        documents that cite the same number.

        An empty result is an ordinary outcome — on real legal-effect pairs
        the document number appears in about 87% of cases, so roughly one in
        eight pairs legitimately finds nothing.
        """
        if not document_ids:
            return []
        _check_identifiers("document_ids", document_ids)
        variants = keyword_variants(
            keyword, title=title, include_title_fallback=include_title_fallback
        )
        if not variants:
            return []
        patterns = to_like_patterns(variants)
        effective_limit = _clamp(limit, DEFAULT_KEYWORD_LIMIT, MAX_KEYWORD_LIMIT)
        rows = await self._fetch(
            queries.SEARCH_CHUNKS_BY_DOCUMENT_KEYWORD,
            list(document_ids),
            patterns,
            effective_limit,
        )
        return to_document_chunk_list(rows)


__all__ = [
    "DEFAULT_CHUNK_LIMIT",
    "DEFAULT_DOCUMENT_LIMIT",
    "DEFAULT_KEYWORD_LIMIT",
    "MAX_CHUNK_LIMIT",
    "MAX_DOCUMENT_LIMIT",
    "MAX_IDENTIFIERS",
    "MAX_KEYWORD_LIMIT",
    "PostgresDocumentStore",
]
