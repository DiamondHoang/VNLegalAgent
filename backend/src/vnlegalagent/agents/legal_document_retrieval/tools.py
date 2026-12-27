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
import re
from typing import Any

from langchain_core.tools import BaseTool, tool

from vnlegalagent.ports.document_store import DocumentStore
from vnlegalagent.ports.errors import DocumentStoreError
from vnlegalagent.ports.hierarchy import compile_hierarchy
from vnlegalagent.ports.keyword import (
    find_match_window,
    keyword_variants,
)
from vnlegalagent.ports.title_search import TitleStrategy

from .collector import EvidenceCollector
from .title_ladder import DEFAULT_LADDER_LIMIT, search_title

#: Số hiệu đầy đủ nằm trong một chuỗi tiêu đề, vd. "Quyết định 76/2026/QĐ-UBND tỉnh Ninh Bình".
_NUMBER_IN_TITLE = re.compile(r"\d+/\d{4}/[A-Za-zĐđ][\w\-]*")


def _json(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=False, default=str)


#: Trần số lần gọi tool cho một câu hỏi.
#:
#: Chuỗi dài nhất mà lane này cần là bốn bước: tìm văn bản -> lấy id -> tìm
#: từ khoá trong điều khoản của nó -> tra số hiệu vừa tìm được. Không có trần
#: thì một model lưỡng lự có thể gọi vòng vo cho tới khi hết recursion limit
#: của đồ thị, và mỗi lần gọi là một vòng PostgreSQL cộng một lượt sinh token.
DEFAULT_MAX_TOOL_CALLS = 8


def document_retrieval_tools(
    store: DocumentStore,
    collector: EvidenceCollector,
    *,
    max_tool_calls: int = DEFAULT_MAX_TOOL_CALLS,
) -> list[BaseTool]:
    """Build the document agent's complete tool allow-list."""

    def as_tool_error(error: Exception) -> str:
        """Biến lỗi của adapter thành KẾT QUẢ tool, không phải ngoại lệ.

        Bộ đối chứng bắt được: model truyền `ngay_ban_hanh` làm metadata
        filter, `UnknownMetadataField` ném ra, xuyên qua agent và giết cả câu
        hỏi. Mà chính thông điệp của lỗi đó lại liệt kê các khoá hợp lệ — vô
        dụng nếu model không bao giờ đọc được nó.

        Trả về thành kết quả thì model đọc được, sửa tham số và gọi lại. Đó
        là cách một lỗi do model gây ra nên được xử lý: dạy nó, đừng giết nó.
        Lỗi hạ tầng (mất kết nối, SQL sai) vẫn ném như cũ — model không sửa
        được những thứ đó, và che chúng đi sẽ biến một sự cố thành một câu
        trả lời rỗng trông bình thường.
        """
        return _json({"error": str(error), "loai_loi": type(error).__name__})

    def cap_reached(tool_name: str, **arguments: Any) -> str | None:
        """Lời từ chối gửi lại cho model khi đã chạm trần.

        Trả về chuỗi lỗi thay vì ném ngoại lệ: ném sẽ giết cả lượt chạy và
        vứt bỏ những dòng đã thu được, trong khi điều cần làm là bảo model
        dừng gọi thêm và chốt bằng dữ liệu đang có.

        Kiểm tra chạy TRƯỚC record_call, nên lần gọi bị từ chối không được
        tính vào trần — nếu tính, một model cố chấp sẽ tự đẩy bộ đếm lên mãi
        và dấu vết sẽ đầy những lần gọi chưa bao giờ chạm tới cơ sở dữ liệu.
        """
        if len(collector.tool_calls) >= max_tool_calls:
            collector.record_refusal(tool_name, **arguments)
            return _json(
                {
                    "error": f"Đã đạt trần {max_tool_calls} lần gọi tool.",
                    "huong_dan": (
                        "Không gọi thêm tool nào nữa. Hãy chốt câu trả lời bằng "
                        "những gì các lần gọi trước đã trả về."
                    ),
                }
            )
        return None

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

        `so_ky_hieu` is matched EXACTLY — one wrong character returns
        nothing, and that is deliberate. The only thing ignored is a
        leading apostrophe, which 587 stored numbers carry as an Excel
        export artefact; you may copy a number back verbatim.

        `title` is matched LENIENTLY, in three rungs. First the exact
        substring; if that finds nothing, the same search without diacritics;
        if that also finds nothing, by trigram similarity, which tolerates
        typos and words in a different order. So describe the document the way
        you would say it out loud. You do not need to guess the title's exact
        wording, and you do not need to shorten the phrase and retry — the
        ladder already does that, in one call instead of four.

        The result carries `title_strategy`. When it is `FOLDED` or
        `SIMILARITY` the documents are APPROXIMATE matches: confirm
        `so_ky_hieu` before citing one as evidence.

        `metadata_filters` accepts only these keys:
        loai_van_ban, tinh_trang_hieu_luc, pham_vi, nganh, linh_vuc,
        co_quan_ban_hanh, chuc_danh, nguoi_ky. Any other key is rejected.
        """
        refusal = cap_reached(
            "find_documents",
            so_ky_hieu=so_ky_hieu,
            title=title,
            metadata_filters=metadata_filters,
        )
        if refusal is not None:
            return refusal

        # Văn bản đã xác định xong trước khi model nói câu nào thì một lượt
        # tìm theo tiêu đề khác chỉ có thể làm hỏng: đo được 14 lần model
        # tìm lại trong hoàn cảnh ấy, hỏng 3 — và đó là toàn bộ số câu sai
        # còn lại của nhóm. Chặn ở đây chứ không dặn trong prompt: dặn thì
        # nó nghe đúng một nửa số lần.
        if collector.settled_documents and title and not so_ky_hieu and not metadata_filters:
            step = collector.record_call("find_documents", title=title)
            settled = collector.settled_documents
            step.rows = len(settled)
            step.notes["settled"] = True
            return _json(
                {
                    "error": "Văn bản đã được xác định từ lần tra bằng nguyên "
                    "văn câu hỏi; không tìm lại theo tiêu đề khác.",
                    "title_strategy": collector.settled_strategy,
                    "count": len(settled),
                    "documents": [collector.summarise_document(d) for d in settled],
                    "huong_dan": "Dùng đúng văn bản này. Nếu cần điều khoản thì "
                    "gọi get_chunks_by_document với `ref` ở trên.",
                }
            )
        step = collector.record_call(
            "find_documents",
            so_ky_hieu=so_ky_hieu,
            title=title,
            metadata_filters=metadata_filters,
        )
        try:
            documents = await store.find_documents(
                so_ky_hieu=so_ky_hieu,
                title=title,
                metadata_filters=metadata_filters or None,
                limit=DEFAULT_LADDER_LIMIT,
            )
            # Model hay chép số hiệu vào `title`. Nhiều cơ quan dùng chung một số hiệu và tiêu đề ghi khác nhau
            # ("Quyết định 76/..." / "Quyết định số 76/..."), nên tìm theo tiêu đề có thể chỉ ra bản của tỉnh khác.
            # Tra thêm đúng số hiệu để model thấy đủ các văn bản trùng số mà chọn theo cơ quan ban hành.
            number = _NUMBER_IN_TITLE.search(title or "")
            if number and not so_ky_hieu and not metadata_filters:
                same_number = await store.find_documents(
                    so_ky_hieu=number.group(0), limit=DEFAULT_LADDER_LIMIT
                )
                known = {d.id for d in same_number}
                documents = [*same_number, *(d for d in documents if d.id not in known)][
                    :DEFAULT_LADDER_LIMIT
                ]
        except DocumentStoreError as error:
            return as_tool_error(error)
        payload: dict[str, Any] = {}

        # Chỉ nới lỏng khi đây là tìm theo tiêu đề THUẦN. so_ky_hieu và
        # metadata_filters là ràng buộc mà hai câu lệnh folded/similarity
        # không mang theo, nên nới khi chúng có mặt sẽ trả lời một câu hỏi
        # lỏng hơn câu đã hỏi.
        if not documents and title and not so_ky_hieu and not metadata_filters:
            result = await search_title(store, title)
            documents = result.documents
            payload["title_strategy"] = str(result.strategy)
            payload["title_note"] = result.as_note()
            payload["title_saturated"] = result.saturated
            # Hai nguyên nhân khác nhau — thiếu migration SQL, hoặc store
            # không có method — nhưng với model thì hậu quả là một: tìm
            # kiếm hẹp hơn bình thường. Lý do cụ thể nằm trong title_note.
            if result.migration_required or result.unsupported_rungs:
                payload["title_search_degraded"] = True
        elif documents and title and not so_ky_hieu and not metadata_filters:
            payload["title_strategy"] = str(TitleStrategy.EXACT)
            payload["title_saturated"] = len(documents) >= DEFAULT_LADDER_LIMIT

        collector.add_documents(documents)
        step.rows = len(documents)
        # Nấc nào trả lời cũng phải đi ra tới dấu vết, không chỉ tới model.
        step.notes.update({k: v for k, v in payload.items() if k.startswith("title_")})
        payload["count"] = len(documents)
        # Chạm trần nghĩa là còn nữa nhưng bị cắt. Một danh sách bị cắt
        # không định danh được văn bản nào, nên phải nói ra chứ không để
        # model đọc 50 dòng rác thành một câu trả lời.
        if len(documents) >= DEFAULT_LADDER_LIMIT:
            payload["bao_hoa"] = True
            payload.setdefault(
                "huong_dan",
                f"{len(documents)} kết quả và danh sách đã bị cắt. Đây chưa "
                "phải câu trả lời: hãy thu hẹp bằng cách thêm từ, thêm "
                "metadata_filters, hoặc hỏi lại người dùng.",
            )
        payload["documents"] = [collector.summarise_document(d) for d in documents]
        return _json(payload)

    @tool
    async def get_documents_by_ids(document_ids: list[str]) -> str:
        """Fetch official metadata for known document IDs.

        Fewer results than IDs requested is a NORMAL outcome, not an error:
        an ID may refer to a document that exists only as a reference target.
        The response lists any such IDs under `not_found`.
        """
        document_ids = collector.resolve_document_ids(document_ids)
        refusal = cap_reached(
            "get_documents_by_ids",
            document_ids=document_ids,
        )
        if refusal is not None:
            return refusal
        step = collector.record_call(
            "get_documents_by_ids",
            document_ids=document_ids,
        )
        try:
            documents = await store.get_documents_by_ids(document_ids)
        except DocumentStoreError as error:
            return as_tool_error(error)
        collector.add_documents(documents)
        step.rows = len(documents)
        found = {d.id for d in documents}
        return _json(
            {
                "count": len(documents),
                "requested": len(document_ids),
                "not_found": [collector.ref_of(i) for i in document_ids if i not in found],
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
        limit: int = 10,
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
        no position at all. It is ignored when any level label is given.

        A single document can hold up to 1.884 chunks, so results are paginated:
        use `offset` to continue. Text is truncated in this response; the full
        wording is preserved internally and returned as final evidence.
        """
        document_ids = collector.resolve_document_ids(document_ids)
        # LLM đôi khi gửi cả nhãn lẫn no_hierarchy=true; compile_hierarchy sẽ ném ValueError làm hỏng cả câu.
        # Nhãn cụ thể hơn nên được ưu tiên.
        if any((chuong, muc, dieu, khoan, diem)):
            no_hierarchy = False
        refusal = cap_reached(
            "get_chunks_by_document",
            document_ids=document_ids,
            chuong=chuong,
            muc=muc,
            dieu=dieu,
            khoan=khoan,
            diem=diem,
            no_hierarchy=no_hierarchy,
            limit=limit,
            offset=offset,
        )
        if refusal is not None:
            return refusal
        step = collector.record_call(
            "get_chunks_by_document",
            document_ids=document_ids,
            chuong=chuong,
            muc=muc,
            dieu=dieu,
            khoan=khoan,
            diem=diem,
            no_hierarchy=no_hierarchy,
            limit=limit,
            offset=offset,
        )
        predicate = compile_hierarchy(
            chuong=chuong,
            muc=muc,
            dieu=dieu,
            khoan=khoan,
            diem=diem,
            no_hierarchy=no_hierarchy,
        )
        chunks = await store.get_chunks_page(
            document_ids, hierarchy=predicate, limit=limit, offset=offset
        )
        collector.add_chunks(chunks)
        step.rows = len(chunks)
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
        chunk_ids = collector.resolve_chunk_ids(chunk_ids)
        refusal = cap_reached(
            "get_chunks_by_ids",
            chunk_ids=chunk_ids,
        )
        if refusal is not None:
            return refusal
        step = collector.record_call(
            "get_chunks_by_ids",
            chunk_ids=chunk_ids,
        )
        try:
            chunks = await store.get_chunks_by_ids(chunk_ids)
        except DocumentStoreError as error:
            return as_tool_error(error)
        collector.add_chunks(chunks)
        step.rows = len(chunks)
        found = {c.chunk_id for c in chunks}
        return _json(
            {
                "count": len(chunks),
                "requested": len(chunk_ids),
                "not_found": [collector.ref_of(i) for i in chunk_ids if i not in found],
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
        document_ids = collector.resolve_document_ids(document_ids)
        refusal = cap_reached(
            "search_chunks_by_document_keyword",
            document_ids=document_ids,
            keyword=keyword,
            limit=limit,
        )
        if refusal is not None:
            return refusal
        step = collector.record_call(
            "search_chunks_by_document_keyword",
            document_ids=document_ids,
            keyword=keyword,
            limit=limit,
        )
        chunks = await store.search_chunks_in_documents(document_ids, keyword=keyword, limit=limit)
        collector.add_chunks(chunks)
        step.rows = len(chunks)
        variants = keyword_variants(keyword)
        return _json(
            {
                "count": len(chunks),
                "searched_documents": [collector.ref_of(i) for i in document_ids],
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
    "DOCUMENT_TOOL_NAMES",
    "document_retrieval_tools",
]
