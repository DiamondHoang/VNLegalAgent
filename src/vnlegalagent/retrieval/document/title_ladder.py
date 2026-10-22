"""Escalate a title search only as far as it has to go (member A).

``find_documents`` answers with an exact substring match. When that returns
nothing — which is most of the time if the person typed without diacritics or
mistyped a word — the lane currently just says "not found", and the person has
no way to tell a genuine absence from a spelling problem.

This walks three rungs and stops at the first that answers:

1. ``EXACT``       — today's behaviour, unchanged. A precise query keeps its
                     precise result and its date ordering.
2. ``FOLDED``      — same substring test on the diacritic-folded title.
3. ``SIMILARITY``  — trigram ``word_similarity``, ordered by match quality.

It stops at the first non-empty rung rather than merging all three, because
merging would mix exact hits with approximate ones under a single ordering and
the caller could no longer tell them apart. Which rung answered is returned
alongside the documents, so the tool layer can tell the model — and the model
can tell the user — that a result is approximate.

Rungs 2 and 3 require ``migrations/001_title_search.sql``. On a database
without it the ladder degrades to rung 1 and reports
``migration_required=True`` instead of failing: an exact-match answer is still
a correct answer, but a silent downgrade would read as "fuzzy search does not
help" when it never ran at all.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from vnlegalagent.contracts import DocumentMetadata
from vnlegalagent.infrastructure.postgres.errors import TitleSearchUnavailable
from vnlegalagent.infrastructure.postgres.title_search import (
    TitleStrategy,
    is_fuzzy_worthwhile,
)


#: Thang nấc tự đặt trần thay vì để store dùng trần mặc định của nó. Nếu
#: không biết mình đã xin bao nhiêu thì nhìn 50 dòng trả về cũng không
#: phân biệt được "đúng 50 tiêu đề khớp" với "còn nữa nhưng bị cắt" — mà
#: hai thứ đó là một câu trả lời và một đống rác.
DEFAULT_LADDER_LIMIT = 50


@dataclass(frozen=True, slots=True)
class TitleSearchResult:
    documents: list[DocumentMetadata]
    strategy: TitleStrategy
    #: Rungs that ran and returned nothing, in order. Useful in a tool result:
    #: "exact and folded found nothing, this came from similarity matching".
    attempted: tuple[TitleStrategy, ...] = ()
    migration_required: bool = False
    min_similarity: float | None = None
    #: Nấc trả về đủ số dòng đã xin. Mảnh tiêu đề không phân biệt được gì,
    #: nên đây KHÔNG phải một câu trả lời dù nó khác rỗng — và bản vàng,
    #: nếu có nằm trong đống này, cũng có thể ở hạng 42.
    saturated: bool = False
    limit: int | None = None
    #: Nấc KHÔNG chạy được vì store không có method, khác hẳn nấc đã chạy
    #: mà không ra gì. Từ ngoài nhìn vào cả hai đều là rỗng, nhưng một bên
    #: nghĩa là "không có văn bản nào khớp" còn bên kia là "chưa tìm".
    #:
    #: Port khai báo 5 method, adapter Postgres có 7 — hai cái thừa là nấc
    #: 2 và 3. Ai viết một store mới theo port sẽ cài đủ 5, isinstance vẫn
    #: True, rồi thang nấc lặng lẽ tụt về chỉ còn khớp chính xác. Thiếu
    #: migration SQL thì đã được báo ra; thiếu method thì chưa.
    unsupported_rungs: tuple[TitleStrategy, ...] = ()

    def as_note(self) -> str:
        """One line for the model, explaining how much to trust the result."""
        if self.saturated:
            return (
                f"{len(self.documents)} kết quả, chạm trần — mảnh tiêu đề này KHÔNG "
                "đủ phân biệt, chưa định danh được văn bản nào. Hãy thêm từ cho "
                "hẹp lại, hoặc hỏi người dùng. Leo thang không giúp được: mỗi "
                "nấc sau chỉ rộng hơn nấc trước."
            )
        if self.strategy is TitleStrategy.EXACT:
            return "Khớp chính xác chuỗi con trong tiêu đề."
        if self.strategy is TitleStrategy.FOLDED:
            return (
                "Không khớp chính xác; kết quả này đến từ so khớp sau khi bỏ dấu "
                "và bỏ phân biệt hoa thường."
            )
        if self.strategy is TitleStrategy.SIMILARITY:
            return (
                "Không khớp chuỗi con; đây là kết quả GẦN ĐÚNG theo độ tương tự "
                f"tiêu đề (ngưỡng {self.min_similarity}). Hãy kiểm tra lại số ký "
                "hiệu trước khi dùng làm căn cứ."
            )
        if self.migration_required:
            return (
                "Không tìm thấy. Tìm kiếm mở rộng chưa khả dụng: cơ sở dữ liệu "
                "thiếu migration 001_title_search.sql."
            )
        if self.unsupported_rungs:
            missing = ", ".join(str(r) for r in self.unsupported_rungs)
            return (
                "Không tìm thấy. Kho này chỉ khớp chính xác: thiếu nấc "
                f"{missing}. Một kho khác có thể tìm ra."
            )
        return "Không tìm thấy văn bản nào có tiêu đề khớp."


async def search_title(
    store: Any,
    title: str,
    *,
    limit: int | None = None,
    min_similarity: float | None = None,
    allow_folded: bool = True,
    allow_similarity: bool = True,
) -> TitleSearchResult:
    """Walk the ladder, stopping at the first rung that returns anything."""
    attempted: list[TitleStrategy] = []
    unsupported: list[TitleStrategy] = []
    cap = limit or DEFAULT_LADDER_LIMIT

    def answered(documents, strategy, **extra) -> TitleSearchResult:
        return TitleSearchResult(
            documents,
            strategy,
            tuple(attempted),
            saturated=len(documents) >= cap,
            limit=cap,
            unsupported_rungs=tuple(unsupported),
            **extra,
        )

    documents = await store.find_documents(title=title, limit=cap)
    if documents:
        return answered(documents, TitleStrategy.EXACT)
    attempted.append(TitleStrategy.EXACT)

    migration_required = False

    # allow_folded=False là lựa chọn có chủ ý của người gọi, không phải
    # khuyết tật của kho — không được tính vào unsupported.
    if allow_folded:
        if not hasattr(store, "find_documents_by_folded_title"):
            unsupported.append(TitleStrategy.FOLDED)
        else:
            try:
                documents = await store.find_documents_by_folded_title(
                    title, limit=cap
                )
                if documents:
                    return answered(documents, TitleStrategy.FOLDED)
                attempted.append(TitleStrategy.FOLDED)
            except TitleSearchUnavailable:
                migration_required = True

    # A three-character fragment matches a large share of 11.337 titles under
    # a trigram comparison, which is noise rather than a search result. Bỏ
    # nấc này vì mảnh quá ngắn cũng là có chủ ý, không phải kho thiếu.
    if allow_similarity and not migration_required and is_fuzzy_worthwhile(title):
        if not hasattr(store, "find_documents_by_title_similarity"):
            unsupported.append(TitleStrategy.SIMILARITY)
        else:
            try:
                documents = await store.find_documents_by_title_similarity(
                    title, min_similarity=min_similarity, limit=cap
                )
                if documents:
                    from vnlegalagent.infrastructure.postgres.title_search import (
                        clamp_similarity,
                    )

                    return answered(
                        documents,
                        TitleStrategy.SIMILARITY,
                        min_similarity=clamp_similarity(min_similarity),
                    )
                attempted.append(TitleStrategy.SIMILARITY)
            except TitleSearchUnavailable:
                migration_required = True

    return TitleSearchResult(
        [],
        TitleStrategy.NONE,
        tuple(attempted),
        migration_required=migration_required,
        unsupported_rungs=tuple(unsupported),
        limit=cap,
    )


__all__ = ["DEFAULT_LADDER_LIMIT", "TitleSearchResult", "search_title"]
