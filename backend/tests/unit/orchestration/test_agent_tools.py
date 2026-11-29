"""Bọc retrieval thành tool: trace, ngân sách, từ chối tham số sai, dạng LangChain (T029a)."""

from datetime import UTC, date, datetime
from uuid import uuid4

import pytest

from fakes import (
    FakeDocumentStore,
    FakeEmbedder,
    FakeRelationshipStore,
    FakeSemanticStore,
    FixedClock,
    MemoryRunStore,
    ScriptedLlm,
    make_chunk,
    make_doc,
)
from vnlegalagent.config import Limits
from vnlegalagent.contracts.agents import DocumentRetrievalAction as A
from vnlegalagent.contracts.agents import DocumentRetrievalRequest
from vnlegalagent.contracts.budget import BudgetExceeded
from vnlegalagent.orchestration.agent_tools import Toolbox, langchain_tools
from vnlegalagent.orchestration.deps import Deps
from vnlegalagent.orchestration.trace import TraceRecorder
from vnlegalagent.agents.hybrid_retrieval import HybridConfig


def _deps(max_tool_calls: int = 100) -> Deps:
    return Deps(
        documents=FakeDocumentStore([make_doc("D1", "01/2020")], [make_chunk("c1", "D1", "x")]),
        semantic=FakeSemanticStore([], []), relationships=FakeRelationshipStore({}),
        embedder=FakeEmbedder(), reranker=None, llm=ScriptedLlm(), runs=MemoryRunStore(),
        limits=Limits(max_tool_calls=max_tool_calls), hybrid=HybridConfig(use_rerank=False),
        clock=FixedClock(date(2026, 1, 1)), now=lambda: datetime.now(UTC),
    )  # fmt: skip


def _rec(deps: Deps) -> TraceRecorder:
    return TraceRecorder(uuid4(), deps.runs, now=deps.now, limits={})


async def test_document_tool_uses_allow_list_name_and_records_summary() -> None:
    deps = _deps()
    rec = _rec(deps)
    async with rec.step("legal_document_retrieval", "deterministic", None) as step:
        res = await Toolbox(deps).documents(
            step, DocumentRetrievalRequest(action=A.FIND_DOCUMENTS, so_ky_hieu="01/2020")
        )
    assert [d.id for d in res.evidence.documents] == ["D1"]
    started = next(e for e in deps.runs.events if e.type == "tool_started")  # type: ignore[attr-defined]
    finished = next(e for e in deps.runs.events if e.type == "tool_finished")  # type: ignore[attr-defined]
    assert started.tool == "find_documents" and finished.status == "succeeded"
    assert finished.result_summary["documents"] == 1 and finished.source_ids == ["D1"]


async def test_bad_parameters_are_recorded_as_rejected_and_raised() -> None:
    deps = _deps()
    rec = _rec(deps)
    with pytest.raises(ValueError):
        async with rec.step("legal_document_retrieval", "deterministic", None) as step:
            await Toolbox(deps).documents(
                step, DocumentRetrievalRequest(action=A.GET_CHUNKS_BY_IDS)
            )
    finished = next(e for e in deps.runs.events if e.type == "tool_finished")  # type: ignore[attr-defined]
    assert finished.status == "rejected" and finished.error.code == "rejected"


async def test_tool_call_budget_is_enforced() -> None:
    deps = _deps(max_tool_calls=1)
    rec = _rec(deps)
    box = Toolbox(deps)
    req = DocumentRetrievalRequest(action=A.FIND_DOCUMENTS, so_ky_hieu="01/2020")
    with pytest.raises(BudgetExceeded):
        async with rec.step("legal_document_retrieval", "deterministic", None) as step:
            await box.documents(step, req)
            await box.documents(step, req)


def test_langchain_tools_expose_the_allow_list() -> None:
    names = {t.name for t in langchain_tools(_deps())}
    assert names == {
        "find_documents", "get_chunks_by_ids", "semantic_search", "get_incoming_legal_relationships",
    }  # fmt: skip
