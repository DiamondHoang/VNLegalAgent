"""Workflow end-to-end với LLM giả và kho trong bộ nhớ (viết trước T032, T033) - T034."""

from __future__ import annotations

from datetime import UTC, date, datetime
from typing import Any

import pytest

from fakes import (
    FakeDocumentStore,
    FakeEmbedder,
    FakeRelationshipStore,
    FakeSemanticStore,
    FixedClock,
    MemoryRunStore,
    ScriptedLlm,
    cand,
    make_chunk,
    make_doc,
)
from vnlegalagent.agents.grounded_answer.answer import AnswerDraft, AnswerVerdict, DraftClaim
from vnlegalagent.agents.hybrid_retrieval import HybridConfig
from vnlegalagent.config import Limits
from vnlegalagent.contracts.agents import (
    DocumentRetrievalAction,
    DocumentRetrievalRequest,
    RelationshipNode,
    RelationshipTree,
    RelationshipType,
    RetrievalPlan,
)
from vnlegalagent.contracts.budget import BudgetExceeded
from vnlegalagent.orchestration.deps import Deps
from vnlegalagent.orchestration.workflow import _RewrittenQuery, run_query

TODAY = date(2026, 11, 18)
TEXT = "Thời gian thử việc tối đa là 60 ngày đối với công việc có chức danh cần trình độ cao đẳng."


def _plan(agent: str) -> RetrievalPlan:
    return RetrievalPlan(query="x", selected_agent=agent)  # type: ignore[arg-type]


GOOD_DRAFT = AnswerDraft(
    answer="Tối đa 60 ngày.",
    claims=[
        DraftClaim(
            claim_id="k1",
            claim="Thử việc tối đa 60 ngày",
            chunk_ids=["c1"],
            quote="tối đa là 60 ngày",
        )
    ],
)
BAD_DRAFT = AnswerDraft(
    answer="Bịa.", claims=[DraftClaim(claim_id="k1", claim="bịa", chunk_ids=["zzz"], quote="x")]
)


def _world(**over: Any) -> dict[str, Any]:
    docs = [
        make_doc("D1", "145/2020/NĐ-CP", "Chính phủ"),
        make_doc("D2", "145/2020/NĐ-CP", "Tỉnh B"),
        make_doc("D3", "05/2021"),
    ]
    chunks = [make_chunk("c1", "D1", TEXT), make_chunk("c2", "D3", "Nội dung khác")]
    world: dict[str, Any] = {
        "documents": FakeDocumentStore(docs, chunks),
        "semantic": FakeSemanticStore([cand("c1", "D1", 1, 0.9)], [cand("c1", "D1", 1, 5.0)]),
        "relationships": FakeRelationshipStore({}),
    }
    return world | over


def _deps(llm: ScriptedLlm, runs: MemoryRunStore, **over: Any) -> Deps:
    w = _world(**over)
    return Deps(
        documents=w["documents"], semantic=w["semantic"], relationships=w["relationships"],
        embedder=FakeEmbedder(), reranker=None, llm=llm, runs=runs, limits=Limits(),
        hybrid=HybridConfig(use_rerank=False), clock=FixedClock(TODAY), now=lambda: datetime.now(UTC),
    )  # fmt: skip


def _agents(runs: MemoryRunStore) -> list[str]:
    return [e.agent for e in runs.events if e.type == "step_started"]  # type: ignore[union-attr]


async def test_semantic_route_answers_with_validated_citation() -> None:
    runs = MemoryRunStore()
    llm = ScriptedLlm(_plan("HYBRID_RETRIEVAL"), GOOD_DRAFT)
    detail = await run_query(_deps(llm, runs), "Thử việc tối đa bao lâu?")

    assert (
        detail.status == "succeeded"
        and detail.as_of_date == TODAY
        and detail.date_source == "default_today"
    )
    assert detail.answer is not None and detail.answer.answer == "Tối đa 60 ngày."
    assert [(c.doc_id, c.chunk_id) for c in detail.answer.citations] == [("D1", "c1")]
    assert detail.confidence == "high"  # D1 còn hiệu lực, không bị tác động, mọi nhận định có nguồn
    assert _agents(runs) == [
        "query_planning", "hybrid_retrieval", "legal_document_retrieval", "legal_relationship_retrieval",
        "legal_document_retrieval", "legal_evidence_analysis", "legal_evidence_analysis", "temporal_validity_engine",
        "grounded_answer",
    ]  # fmt: skip
    assert runs.events[-1].type == "run_finished" and runs.events[-1].status == "succeeded"  # type: ignore[union-attr]
    assert [e.seq for e in runs.events] == list(range(1, len(runs.events) + 1))
    assert runs.details[detail.run_id].status == "succeeded"
    assert detail.limits["max_llm_requests_per_query"] == 10  # giới hạn đã áp được ghi lại (FR-011)


async def test_step_kinds_llm_vs_deterministic() -> None:
    runs = MemoryRunStore()
    await run_query(_deps(ScriptedLlm(_plan("HYBRID_RETRIEVAL"), GOOD_DRAFT), runs), "q")
    kinds = {e.agent: e.kind for e in runs.events if e.type == "step_started"}  # type: ignore[union-attr]
    assert kinds["query_planning"] == "llm" and kinds["grounded_answer"] == "llm"
    assert kinds["hybrid_retrieval"] == "deterministic"
    evidence_kinds = [
        e.kind
        for e in runs.events
        if e.type == "step_started" and e.agent == "legal_evidence_analysis"  # type: ignore[union-attr]
    ]
    assert evidence_kinds == ["deterministic", "llm"]  # hợp nhất rồi trích xuất thay đổi


async def test_tool_calls_are_traced_with_names_in_order() -> None:
    runs = MemoryRunStore()
    await run_query(_deps(ScriptedLlm(_plan("HYBRID_RETRIEVAL"), GOOD_DRAFT), runs), "q")
    tools = [e.tool for e in runs.events if e.type == "tool_started"]  # type: ignore[union-attr]
    assert tools == [
        "semantic_search",
        "get_chunks_by_ids",
        "get_incoming_legal_relationships",
        "run_temporal_rule_engine",
    ]


async def test_document_route_finds_unique_document_then_scoped_retrieval() -> None:
    runs = MemoryRunStore()
    extraction = DocumentRetrievalRequest(
        action=DocumentRetrievalAction.FIND_DOCUMENTS, so_ky_hieu="05/2021"
    )
    store = FakeDocumentStore([make_doc("D3", "05/2021")], [make_chunk("c1", "D3", TEXT)])
    sem = FakeSemanticStore([cand("c1", "D3", 1, 0.9)], [])
    llm = ScriptedLlm(_plan("LEGAL_DOCUMENT_RETRIEVAL"), extraction, GOOD_DRAFT)
    detail = await run_query(
        _deps(llm, runs, documents=store, semantic=sem), "Nghị định 05/2021 quy định thử việc?"
    )
    assert detail.status == "succeeded"
    assert [c.chunk_id for c in detail.answer.citations] == ["c1"]  # type: ignore[union-attr]
    assert _agents(runs)[:3] == ["query_planning", "legal_document_retrieval", "hybrid_retrieval"]


async def test_duplicate_so_ky_hieu_falls_back_to_semantic_search_with_diagnostic() -> None:
    runs = MemoryRunStore()
    extraction = DocumentRetrievalRequest(
        action=DocumentRetrievalAction.FIND_DOCUMENTS, so_ky_hieu="145/2020/NĐ-CP"
    )
    llm = ScriptedLlm(_plan("LEGAL_DOCUMENT_RETRIEVAL"), extraction, GOOD_DRAFT)
    detail = await run_query(_deps(llm, runs), "Nghị định 145/2020/NĐ-CP quy định gì?")
    assert detail.status == "succeeded" and detail.answer is not None
    amb = next(d for d in detail.diagnostics if d.code == "document_ambiguous")
    assert set(amb.source_ids) == {"D1", "D2"} and not amb.blocking


async def test_incomplete_date_in_question_does_not_stop_the_run() -> None:
    runs = MemoryRunStore()
    llm = ScriptedLlm(_plan("HYBRID_RETRIEVAL"), GOOD_DRAFT)
    detail = await run_query(_deps(llm, runs), "Hồi tháng 3 năm 2024 thử việc tối đa bao lâu?")
    assert detail.status == "succeeded" and detail.date_source == "default_today"


async def test_no_evidence_is_failed_with_no_grounded_answer_and_skips_answer_llm() -> None:
    runs = MemoryRunStore()
    llm = ScriptedLlm(_plan("HYBRID_RETRIEVAL"), _RewrittenQuery(query="câu tìm kiếm viết lại"))
    deps = _deps(llm, runs, semantic=FakeSemanticStore([], []))
    detail = await run_query(deps, "câu hỏi không có nguồn")
    assert detail.status == "failed" and detail.confidence is None
    assert detail.answer is not None and detail.answer.answer is None
    assert any(d.code == "no_grounded_answer" and d.blocking for d in detail.diagnostics)
    assert len(llm.prompts) == 2  # lập kế hoạch + viết lại câu truy hồi; không gọi LLM trả lời


async def test_unsupported_claims_are_failed_with_no_grounded_answer() -> None:
    runs = MemoryRunStore()
    detail = await run_query(
        _deps(ScriptedLlm(_plan("HYBRID_RETRIEVAL"), BAD_DRAFT, BAD_DRAFT), runs), "q"
    )
    assert detail.status == "failed" and detail.answer is not None
    assert detail.answer.answer is None and detail.answer.rejected_claims[0].claim_id == "k1"
    assert any(d.code == "no_grounded_answer" for d in detail.diagnostics)


async def test_infrastructure_failure_is_failed_with_blocking_diagnostic_never_a_conclusion() -> (
    None
):
    class Down(FakeSemanticStore):
        async def dense_search(self, *a: Any, **k: Any) -> list[Any]:
            raise ConnectionError("qdrant down")

    runs = MemoryRunStore()
    deps = _deps(ScriptedLlm(_plan("HYBRID_RETRIEVAL")), runs, semantic=Down([], []))
    detail = await run_query(deps, "q")
    assert detail.status == "failed" and detail.answer is None
    assert any(d.blocking and d.code == "ConnectionError" for d in detail.diagnostics)
    assert runs.events[-1].type == "run_finished" and runs.events[-1].status == "failed"  # type: ignore[union-attr]
    failed_steps = [e for e in runs.events if e.type == "step_finished" and e.status == "failed"]  # type: ignore[union-attr]
    assert [e.step_id for e in failed_steps] == ["step-2"]


async def test_budget_exceeded_is_budget_exhausted() -> None:
    class Over(ScriptedLlm):
        async def generate_structured(self, prompt: str, schema: type[Any]) -> Any:
            if len(self.prompts) >= 1:
                raise BudgetExceeded("llm_requests_per_query", "đã dùng 6/6")
            return await super().generate_structured(prompt, schema)

    runs = MemoryRunStore()
    detail = await run_query(_deps(Over(_plan("HYBRID_RETRIEVAL")), runs), "q")
    assert detail.status == "budget_exhausted" and detail.answer is None
    assert runs.events[-1].status == "budget_exhausted"  # type: ignore[union-attr]


async def test_relationship_trees_are_fetched_for_found_documents() -> None:
    node = RelationshipNode(
        document_id="D9",
        relationship=RelationshipType.SUA_DOI_BO_SUNG,
        name="Sửa đổi, bổ sung",
        category="LEGAL_EFFECT",
        changes_document=True,
        affected_by=[],
    )  # type: ignore[arg-type]
    rel = FakeRelationshipStore({"D1": RelationshipTree(document_id="D1", affected_by=[node])})
    runs = MemoryRunStore()
    await run_query(
        _deps(ScriptedLlm(_plan("HYBRID_RETRIEVAL"), GOOD_DRAFT), runs, relationships=rel), "q"
    )
    ids, types, depth = rel.calls[0]
    assert ids == ["D1"] and depth == 3  # Limits.max_relationship_depth mặc định 3 (F1 như 5)
    assert RelationshipType.DAN_CHIEU not in types  # chỉ quan hệ có hiệu lực pháp lý


async def test_full_tool_payloads_are_persisted_per_run() -> None:
    runs = MemoryRunStore()
    detail = await run_query(_deps(ScriptedLlm(_plan("HYBRID_RETRIEVAL"), GOOD_DRAFT), runs), "q")
    assert (detail.run_id, "call-1") in runs.payloads


@pytest.mark.parametrize("as_of", [date(2023, 5, 1)])
async def test_explicit_as_of_date_is_frozen_and_marked_user(as_of: date) -> None:
    runs = MemoryRunStore()
    detail = await run_query(
        _deps(ScriptedLlm(_plan("HYBRID_RETRIEVAL"), GOOD_DRAFT), runs), "q", as_of_date=as_of
    )
    assert detail.as_of_date == as_of and detail.date_source == "user"
    started = runs.events[0]
    assert started.type == "run_started" and started.as_of_date == as_of  # type: ignore[union-attr]


# ------------------------------------------------------------------ US2: hiệu lực theo thời điểm
A_TXT = "Thời hạn xử lý hồ sơ là 10 ngày làm việc."
SEVEN = "Thời hạn xử lý hồ sơ là 7 ngày làm việc."
A_PATH = {"điều": {"nhãn": "Điều 5", "khoản": {"nhãn": "Khoản 1"}}}
B_PATH = {"điều": {"nhãn": "Điều 1", "khoản": {"nhãn": "Khoản 1"}}}


def _chain_world(c_start: str = "2026-01-01") -> dict[str, Any]:
    from datetime import date as d

    def starts(i: str, day: str) -> Any:
        y, m, dd = (int(x) for x in day.split("-"))
        return make_doc(i, f"{i}-2020", ngay_co_hieu_luc=d(y, m, dd), ngay_ban_hanh=d(y, m, dd))

    docs = [starts("A", "2024-01-01"), starts("B", "2025-01-01"), starts("C", c_start)]
    chunks = [
        make_chunk("cA", "A", A_TXT, A_PATH),
        make_chunk("cB", "B", f"Thay khoản 1 Điều 5 của văn bản A-2020 bằng: {SEVEN}", B_PATH),
        make_chunk(
            "cC",
            "C",
            "Trong khoản 1 Điều 1 của B-2020, thay cụm từ 7 ngày làm việc bằng 5 ngày làm việc.",
        ),
    ]
    sua = RelationshipType.SUA_DOI_BO_SUNG

    def node(doc: str, kids: list[RelationshipNode]) -> RelationshipNode:
        return RelationshipNode(
            document_id=doc, relationship=sua, name="Sửa đổi, bổ sung", category="LEGAL_EFFECT",
            changes_document=True, affected_by=kids,
        )  # type: ignore[arg-type]  # fmt: skip

    tree = RelationshipTree(document_id="A", affected_by=[node("B", [node("C", [])])])
    return {
        "documents": FakeDocumentStore(docs, chunks),
        "semantic": FakeSemanticStore([cand("cA", "A", 1, 0.9)], []),
        "relationships": FakeRelationshipStore({"A": tree}),
    }


def _extraction() -> Any:
    from vnlegalagent.agents.legal_evidence_analysis import ExtractedChange, ExtractedChanges
    from vnlegalagent.contracts.agents import ChangeAction

    return ExtractedChanges(
        changes=[
            ExtractedChange(
                source_doc_id="B", target_doc_id="A", action=ChangeAction.SUA_DOI_BO_SUNG,
                target_hierarchy_path=A_PATH, old_text=A_TXT, new_text=SEVEN, source_chunk_ids=["cA", "cB"],
            ),
            ExtractedChange(
                source_doc_id="C", target_doc_id="B", action=ChangeAction.SUA_DOI_BO_SUNG,
                target_hierarchy_path=B_PATH, old_text="7 ngày làm việc", new_text="5 ngày làm việc",
                source_chunk_ids=["cB", "cC"],
            ),
        ]
    )  # fmt: skip


def _cite(chunk: str, quote: str) -> AnswerDraft:
    return AnswerDraft(
        answer="Hiệu lực theo ngày áp dụng.",
        claims=[DraftClaim(claim_id="k1", claim="x", chunk_ids=[chunk], quote=quote)],
    )


async def test_amendment_chain_flows_through_extraction_and_temporal_engine() -> None:
    runs = MemoryRunStore()
    llm = ScriptedLlm(_plan("HYBRID_RETRIEVAL"), _extraction(), _cite("cC", "5 ngày làm việc"))
    detail = await run_query(
        _deps(llm, runs, **_chain_world()), "Thời hạn xử lý hồ sơ?", as_of_date=date(2026, 6, 1)
    )

    assert detail.status == "succeeded" and detail.confidence == "high"
    assert _agents(runs) == [
        "query_planning", "hybrid_retrieval", "legal_document_retrieval", "legal_relationship_retrieval",
        "legal_document_retrieval", "legal_evidence_analysis", "legal_evidence_analysis", "temporal_validity_engine",
        "grounded_answer",
    ]  # fmt: skip
    answer_prompt = llm.prompts[-1]
    assert (
        "5 ngày làm việc" in answer_prompt and "HET_HIEU_LUC_MOT_PHAN" in answer_prompt
    )  # hiệu lực do mã xác định
    assert "nội dung hiệu lực" in answer_prompt
    tools = [e.tool for e in runs.events if e.type == "tool_started"]  # type: ignore[union-attr]
    assert (
        "run_temporal_rule_engine" in tools
        and tools.count("search_chunks_by_document_keyword") == 2
    )
    kinds = {e.agent: e.kind for e in runs.events if e.type == "step_started"}  # type: ignore[union-attr]
    assert (
        kinds["legal_evidence_analysis"] == "llm"
        and kinds["temporal_validity_engine"] == "deterministic"
    )


async def test_validity_engine_uses_as_of_date_before_the_last_amendment() -> None:
    runs = MemoryRunStore()
    llm = ScriptedLlm(_plan("HYBRID_RETRIEVAL"), _extraction(), _cite("cB", "7 ngày làm việc"))
    await run_query(
        _deps(llm, runs, **_chain_world()), "Thời hạn xử lý hồ sơ?", as_of_date=date(2025, 6, 1)
    )
    prompt = llm.prompts[-1]
    assert (
        "7 ngày làm việc" in prompt
        and 'nội dung hiệu lực: "Thời hạn xử lý hồ sơ là 5' not in prompt
    )


async def test_hallucinated_change_is_dropped_and_visible_in_diagnostics() -> None:
    from vnlegalagent.agents.legal_evidence_analysis import ExtractedChanges

    bad = _extraction().changes[0].model_copy(update={"new_text": "Thời hạn là 99 ngày."})
    runs = MemoryRunStore()
    llm = ScriptedLlm(
        _plan("HYBRID_RETRIEVAL"),
        ExtractedChanges(changes=[bad]),
        _cite("cA", "10 ngày làm việc"),
        AnswerVerdict(direct=True),  # mức chắc chắn thấp nên có bước kiểm tra lần hai
    )
    detail = await run_query(_deps(llm, runs, **_chain_world()), "q", as_of_date=date(2026, 6, 1))
    assert "text_dropped" in {d.code for d in detail.diagnostics}
    assert detail.status == "succeeded" and detail.confidence == "low"


async def test_unhydrated_amending_source_is_reported_not_guessed() -> None:
    world = _chain_world()
    world["documents"].chunks = {
        k: v for k, v in world["documents"].chunks.items() if v.doc_id == "A"
    }
    runs = MemoryRunStore()
    llm = ScriptedLlm(
        _plan("HYBRID_RETRIEVAL"), _cite("cA", "10 ngày làm việc"), AnswerVerdict(direct=True)
    )
    detail = await run_query(_deps(llm, runs, **world), "q", as_of_date=date(2026, 6, 1))
    codes = {d.code for d in detail.diagnostics}
    assert {"change_source_not_found", "source_not_hydrated"} <= codes
    assert len(llm.prompts) == 3  # không gọi LLM trích xuất; có kiểm tra lần hai vì mức thấp
    assert detail.confidence == "low"  # hiệu lực chưa xác định vì thiếu nguồn sửa đổi
