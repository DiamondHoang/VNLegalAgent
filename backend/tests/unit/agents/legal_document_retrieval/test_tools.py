"""5 tool của Legal Document Retrieval Agent: trần số lần gọi, tra sẵn tiêu đề, bằng chứng thật nằm ở collector."""

from __future__ import annotations

import asyncio
import json

from tests.fakes import FakeDocumentStore, make_chunk, make_doc

from vnlegalagent.agents.legal_document_retrieval.agent import LegalDocumentRetrievalAgent
from vnlegalagent.agents.legal_document_retrieval.collector import EvidenceCollector
from vnlegalagent.agents.legal_document_retrieval.tools import (
    DOCUMENT_TOOL_NAMES,
    document_retrieval_tools,
)


def _store() -> FakeDocumentStore:
    docs = [make_doc("d1", "10/2025/NĐ-CP"), make_doc("d2", "20/2025/NĐ-CP")]
    chunks = [
        make_chunk(
            "c1", "d1", "Điều 5 quy định về 20/2025/NĐ-CP và mức phạt", {"điều": {"nhãn": "Điều 5"}}
        ),
        make_chunk("c2", "d1", "nội dung khác"),
    ]
    return FakeDocumentStore(docs, chunks)


def _tools(store, collector, cap=4):
    return {t.name: t for t in document_retrieval_tools(store, collector, max_tool_calls=cap)}


def test_tool_allow_list_is_exactly_five() -> None:
    assert set(_tools(_store(), EvidenceCollector())) == DOCUMENT_TOOL_NAMES


def test_find_documents_registers_rows_with_collector() -> None:
    collector = EvidenceCollector()
    tools = _tools(_store(), collector)
    out = json.loads(asyncio.run(tools["find_documents"].ainvoke({"so_ky_hieu": "10/2025/NĐ-CP"})))
    assert out["count"] == 1
    assert "d1" in collector.documents
    assert collector.tool_calls == ["find_documents"]


def test_keyword_search_scoped_to_given_documents() -> None:
    collector = EvidenceCollector()
    tools = _tools(_store(), collector)
    out = json.loads(
        asyncio.run(
            tools["search_chunks_by_document_keyword"].ainvoke(
                {"document_ids": ["d1"], "keyword": "20/2025/NĐ-CP"}
            )
        )
    )
    assert out["count"] == 1 and "c1" in collector.chunks


def test_get_chunks_by_document_collects_chunks() -> None:
    collector = EvidenceCollector()
    tools = _tools(_store(), collector)
    out = json.loads(
        asyncio.run(
            tools["get_chunks_by_document"].ainvoke({"document_ids": ["d1"], "dieu": "Điều 5"})
        )
    )
    assert out["count"] >= 1


def test_cap_refuses_without_counting_the_refused_call() -> None:
    collector = EvidenceCollector()
    tools = _tools(_store(), collector, cap=1)
    asyncio.run(tools["find_documents"].ainvoke({"so_ky_hieu": "10/2025/NĐ-CP"}))
    out = json.loads(asyncio.run(tools["find_documents"].ainvoke({"so_ky_hieu": "20/2025/NĐ-CP"})))
    assert "error" in out
    assert collector.tool_calls == ["find_documents"]


def test_prefetch_skipped_when_question_has_document_number() -> None:
    agent = LegalDocumentRetrievalAgent(llm=None, store=_store())  # type: ignore[arg-type]
    result = asyncio.run(agent._prefetch_title("tìm 10/2025/NĐ-CP", EvidenceCollector()))
    assert result is None


def test_prefetch_runs_ladder_on_verbatim_question() -> None:
    store = _store()
    collector = EvidenceCollector()
    agent = LegalDocumentRetrievalAgent(llm=None, store=store)  # type: ignore[arg-type]
    block = asyncio.run(agent._prefetch_title("Văn bản d1", collector))
    assert block is not None and "[Đã tra sẵn]" in block
    assert "d1" in collector.documents
    assert collector.tool_calls == []  # tra sẵn không tính vào trần của model
