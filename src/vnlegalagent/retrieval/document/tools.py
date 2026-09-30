"""Tool allow-list for the Legal Document Retrieval Agent (member A).

Five tools, mapping one-to-one onto ``DocumentRetrievalAction``. The factory
returns the complete list of tools the document agent can ever see; because
the semantic, relationship and reasoning factories are separate functions,
there is no code path by which this agent's model can reach another lane's
infrastructure.

Every tool returns a *summary* and registers the verbatim rows with the
collector. Docstrings are part of the interface: they are what the model reads
when deciding which tool to call, so they state the traps explicitly.
"""

from __future__ import annotations

import json
from typing import Any

from langchain_core.tools import BaseTool, tool

from vnlegalagent.infrastructure.postgres.hierarchy import compile_hierarchy
from vnlegalagent.infrastructure.postgres.keyword import (
    find_match_window,
    keyword_variants,
)
from vnlegalagent.infrastructure.postgres.queries import (
    ALLOWED_METADATA_COLUMNS,
    SMALL_DOMAIN_COLUMNS,
)
from vnlegalagent.ports import DocumentStore

from .collector import EvidenceCollector


def _json(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=False, default=str)


def document_retrieval_tools(
    store: DocumentStore,
    collector: EvidenceCollector,
) -> list[BaseTool]:
    """Build the document agent's complete tool allow-list."""

    @tool
    async def find_documents(
        so_ky_hieu: str | None = None,
        title: str | None = None,
        metadata_filters: dict[str, Any] | None = None,
    ) -> str:
        """Find legal documents by number, title fragment or metadata.

        Returns a LIST, never a single document: 842 different `so_ky_hieu`
        values are shared by more than one document (one by 35 of them), and
        190 titles are duplicated. Use `co_quan_ban_hanh`, `ngay_ban_hanh` and
        `pham_vi` in the result to pick the right one, and ask the user if it
        stays ambiguous.

        `metadata_filters` accepts only these keys:
        loai_van_ban, tinh_trang_hieu_luc, pham_vi, nganh, linh_vuc,
        co_quan_ban_hanh, chuc_danh, nguoi_ky. Any other key is rejected.
        """
        collector.record_call("find_documents")
        documents = await store.find_documents(
            so_ky_hieu=so_ky_hieu,
            title=title,
            metadata_filters=metadata_filters or None,
        )
        collector.add_documents(documents)
        return _json(
            {
                "count": len(documents),
                "documents": [collector.summarise_document(d) for d in documents],
            }
        )

    @tool
    async def get_documents_by_ids(document_ids: list[str]) -> str:
        """Fetch official metadata for known document IDs.

        Fewer results than IDs requested is a NORMAL outcome, not an error:
        an ID may refer to a document that exists only as a reference target.
        The response lists any such IDs under `not_found`.
        """
        collector.record_call("get_documents_by_ids")
        documents = await store.get_documents_by_ids(document_ids)
        collector.add_documents(documents)
        found = {d.id for d in documents}
        return _json(
            {
                "count": len(documents),
                "requested": len(document_ids),
                "not_found": [i for i in document_ids if i not in found],
                "documents": [collector.summarise_document(d) for d in documents],
            }
        )

    @tool
    async def get_chunks_by_document(
        document_ids: list[str],
        chuong: str | None = None,
        muc: str | None = None,
        dieu: str | None = None,
        khoan: str | None = None,
        diem: str | None = None,
        no_hierarchy: bool = False,
        limit: int = 50,
        offset: int = 0,
    ) -> str:
        """Fetch provisions of given documents, optionally at one position.

        Pass hierarchy levels as plain labels exactly as they are printed in
        the document: dieu="Điều 5", khoan="Khoản 2", chuong="Chương I". Each
        label matches at any depth, so the same call works whether or not the
        document is organised into chapters. Do NOT build nested objects.

        Each returned chunk has `labels` (bare labels such as "Điều 5" — pass
        these back as arguments) and `position` (the same levels with their
        titles, such as "Điều 5. Mức phạt tiền" — use it to read and cite).

        Set no_hierarchy=true to fetch only the preamble chunks, which carry
        no position at all.

        A single document can hold up to 1.884 chunks, so results are paginated:
        use `offset` to continue. Text is truncated in this response; the full
        wording is preserved internally and returned as final evidence.
        """
        collector.record_call("get_chunks_by_document")
        predicate = compile_hierarchy(
            chuong=chuong,
            muc=muc,
            dieu=dieu,
            khoan=khoan,
            diem=diem,
            no_hierarchy=no_hierarchy,
        )
        chunks = await store.get_chunks_by_document(
            document_ids, hierarchy=predicate, limit=limit, offset=offset
        )
        collector.add_chunks(chunks)
        return _json(
            {
                "count": len(chunks),
                "offset": offset,
                "chunks": [collector.summarise_chunk(c) for c in chunks],
            }
        )

    @tool
    async def get_chunks_by_ids(chunk_ids: list[str]) -> str:
        """Fetch official provisions for known chunk IDs, in the order given.

        Use this to turn semantic-search candidates into authoritative text.
        The input order is preserved, so pass the candidates in rank order.
        """
        collector.record_call("get_chunks_by_ids")
        chunks = await store.get_chunks_by_ids(chunk_ids)
        collector.add_chunks(chunks)
        found = {c.chunk_id for c in chunks}
        return _json(
            {
                "count": len(chunks),
                "requested": len(chunk_ids),
                "not_found": [i for i in chunk_ids if i not in found],
                "chunks": [collector.summarise_chunk(c) for c in chunks],
            }
        )

    @tool
    async def search_chunks_by_document_keyword(
        document_ids: list[str],
        keyword: str,
        limit: int = 20,
    ) -> str:
        """Find provisions inside given documents that mention a keyword.

        `document_ids` must name the documents to search within — the search
        is always restricted to them. `keyword` is normally the document
        number (`so_ky_hieu`) of another document you are looking for mentions
        of; searching by a full title does not work, because titles are never
        quoted verbatim inside provisions.

        IMPORTANT: a match does NOT prove a legal relationship. A document
        number frequently appears in a "Căn cứ …" preamble, which merely cites
        it. Read the returned text around the match and decide whether it
        actually describes an amendment, repeal or replacement before treating
        it as evidence.

        An empty result is a normal outcome — roughly one pair in eight
        mentions the other document only indirectly.
        """
        collector.record_call("search_chunks_by_document_keyword")
        chunks = await store.search_chunks_by_document_keyword(
            document_ids, keyword=keyword, limit=limit
        )
        collector.add_chunks(chunks)
        variants = keyword_variants(keyword)
        return _json(
            {
                "count": len(chunks),
                "searched_documents": document_ids,
                "keyword_variants": variants,
                "chunks": [
                    collector.summarise_chunk(
                        chunk,
                        preview=find_match_window(chunk.content_text, variants),
                    )
                    for chunk in chunks
                ],
            }
        )

    return [
        find_documents,
        get_documents_by_ids,
        get_chunks_by_document,
        get_chunks_by_ids,
        search_chunks_by_document_keyword,
    ]


#: Names the document agent is allowed to call. Used by tests to assert that
#: nothing from another lane leaked into the allow-list.
DOCUMENT_TOOL_NAMES: frozenset[str] = frozenset(
    {
        "find_documents",
        "get_documents_by_ids",
        "get_chunks_by_document",
        "get_chunks_by_ids",
        "search_chunks_by_document_keyword",
    }
)

__all__ = [
    "ALLOWED_METADATA_COLUMNS",
    "DOCUMENT_TOOL_NAMES",
    "SMALL_DOMAIN_COLUMNS",
    "document_retrieval_tools",
]
