"""Thang nấc tìm tiêu đề: dừng ở nấc đầu tiên có kết quả; thiếu migration thì tụt về EXACT và báo."""

from __future__ import annotations

import asyncio

from vnlegalagent.agents.legal_document_retrieval.title_ladder import search_title
from vnlegalagent.ports.title_search import (
    TitleSearchUnavailable,
    TitleStrategy,
    fold,
    is_fuzzy_worthwhile,
)


class Store:
    def __init__(self, exact=(), folded=(), similar=(), broken=False):
        self.exact, self.folded, self.similar, self.broken = (
            list(exact),
            list(folded),
            list(similar),
            broken,
        )
        self.calls: list[str] = []

    async def find_documents(self, *, title=None, limit=None, **_):
        self.calls.append("exact")
        return self.exact

    async def find_documents_by_folded_title(self, title, *, limit=None):
        self.calls.append("folded")
        if self.broken:
            raise TitleSearchUnavailable("thiếu migration")
        return self.folded

    async def find_documents_by_title_similarity(self, title, *, min_similarity=None, limit=None):
        self.calls.append("similar")
        return self.similar


def test_fold() -> None:
    assert fold("Thông tư số 88/2025/TT-BTC") == "thong tu so 88/2025/tt-btc"
    assert fold("ĐƯỜNG BỘ") == "duong bo"


def test_fuzzy_needs_min_length() -> None:
    assert not is_fuzzy_worthwhile("ab") and is_fuzzy_worthwhile("tai chinh")


def test_stops_at_first_rung() -> None:
    s = Store(exact=["E"], folded=["F"])
    r = asyncio.run(search_title(s, "tai chinh"))
    assert r.strategy is TitleStrategy.EXACT and s.calls == ["exact"]


def test_escalates_to_folded_then_similarity() -> None:
    assert (
        asyncio.run(search_title(Store(folded=["F"]), "tai chinh")).strategy is TitleStrategy.FOLDED
    )
    assert (
        asyncio.run(search_title(Store(similar=["S"]), "tai chinh")).strategy
        is TitleStrategy.SIMILARITY
    )


def test_missing_migration_reports_instead_of_failing() -> None:
    r = asyncio.run(search_title(Store(broken=True), "tai chinh"))
    assert r.documents == [] and r.migration_required and r.strategy is TitleStrategy.NONE
