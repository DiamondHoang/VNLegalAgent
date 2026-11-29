"""Trace recorder: thứ tự, nội dung sự kiện theo trace-events.schema.json, giới hạn đã áp (FR-011) - T031b."""

import json
from datetime import UTC, date, datetime
from pathlib import Path
from uuid import uuid4

import jsonschema
import pytest

from fakes import MemoryRunStore
from vnlegalagent.orchestration.trace import TraceRecorder

SCHEMA = json.loads(
    (
        Path(__file__).parents[4]
        / "specs/001-legal-qa-multiagent/contracts/trace-events.schema.json"
    ).read_text("utf-8")
)
LIMITS = {"max_relationship_depth": 5, "max_llm_requests_per_query": 6}


def _rec(store: MemoryRunStore, **kw: int) -> TraceRecorder:
    return TraceRecorder(uuid4(), store, now=lambda: datetime.now(UTC), limits=LIMITS, **kw)


async def test_event_order_seq_and_schema_validity() -> None:
    store = MemoryRunStore()
    rec = _rec(store)
    await rec.run_started("câu hỏi", date(2026, 11, 18), "default_today")
    async with rec.step("legal_document_retrieval", "deterministic", {"q": "x"}) as step:
        async with step.tool("find_documents", {"so_ky_hieu": "01/2020"}) as call:
            call.finish({"records": 2}, source_ids=["1", "2"])
        async with step.tool("get_chunks_by_ids", {"n": 3}) as call:
            call.finish({"records": 3})
        step.output({"documents": 2})
    await rec.run_finished("succeeded")

    types = [e.type for e in store.events]
    assert types == [
        "run_started", "step_started", "tool_started", "tool_finished",
        "tool_started", "tool_finished", "step_finished", "run_finished",
    ]  # fmt: skip
    assert [e.seq for e in store.events] == list(range(1, 9))
    for e in store.events:
        jsonschema.validate(e.model_dump(mode="json", exclude_none=True), SCHEMA)
    tool_started = [e for e in store.events if e.type == "tool_started"]
    assert [t.order for t in tool_started] == [1, 2]  # type: ignore[union-attr]
    assert [t.call_id for t in tool_started] == ["call-1", "call-2"]  # type: ignore[union-attr]


async def test_run_started_records_applied_limits() -> None:
    store = MemoryRunStore()
    rec = _rec(store)
    await rec.run_started("q", date(2026, 1, 1), "user")
    assert store.events[0].limits == LIMITS  # type: ignore[union-attr]


async def test_step_without_tools_still_emits_step_events() -> None:
    store = MemoryRunStore()
    rec = _rec(store)
    async with rec.step("legal_evidence_analysis", "deterministic", None) as step:
        step.output({"documents": 0})
    assert [e.type for e in store.events] == ["step_started", "step_finished"]
    assert store.events[1].status == "succeeded"  # type: ignore[union-attr]


async def test_large_summaries_are_truncated_and_flagged_with_full_payload_kept() -> None:
    store = MemoryRunStore()
    rec = _rec(store, max_summary_chars=200)
    big = {"text": "x" * 5000}
    async with rec.step("legal_document_retrieval", "deterministic", big) as step:
        async with step.tool("get_chunks_by_ids", big) as call:
            call.finish(big)
    step_started, tool_started, tool_finished = store.events[:3]
    assert len(json.dumps(step_started.input_summary)) <= 400  # type: ignore[union-attr]
    assert step_started.input_summary["truncated"] is True  # type: ignore[union-attr]
    assert tool_finished.has_full_payload is True  # type: ignore[union-attr]
    full = rec.full_payload("step-1", "call-1")
    assert full is not None and len(json.dumps(full)) > 5000


async def test_small_summary_is_not_flagged() -> None:
    store = MemoryRunStore()
    rec = _rec(store)
    async with rec.step("legal_document_retrieval", "deterministic", {"a": 1}) as step:
        async with step.tool("t", {"a": 1}) as call:
            call.finish({"records": 1})
    finished = [e for e in store.events if e.type == "tool_finished"][0]
    assert finished.has_full_payload is False  # type: ignore[union-attr]


async def test_tool_failure_is_recorded_with_error_and_reraised() -> None:
    store = MemoryRunStore()
    rec = _rec(store)
    with pytest.raises(ConnectionError):
        async with rec.step("hybrid_retrieval", "deterministic", None) as step:
            async with step.tool("semantic_search", {"q": "x"}):
                raise ConnectionError("qdrant down")
    finished = [e for e in store.events if e.type == "tool_finished"][0]
    assert finished.status == "failed" and finished.error is not None  # type: ignore[union-attr]
    assert "qdrant down" in finished.error.message and finished.error.code == "ConnectionError"  # type: ignore[union-attr]
    step_finished = store.events[-1]
    assert step_finished.type == "step_finished" and step_finished.status == "failed"  # type: ignore[union-attr]


async def test_rejected_tool_call_status() -> None:
    store = MemoryRunStore()
    rec = _rec(store)
    async with rec.step("legal_document_retrieval", "llm", None) as step:
        async with step.tool("find_documents", {"bad": 1}) as call:
            call.reject("trường lọc không được phép")
    finished = [e for e in store.events if e.type == "tool_finished"][0]
    assert finished.status == "rejected"  # type: ignore[union-attr]


async def test_budget_exceeded_marks_step_budget_exhausted() -> None:
    from vnlegalagent.contracts.budget import BudgetExceeded

    store = MemoryRunStore()
    rec = _rec(store)
    with pytest.raises(BudgetExceeded):
        async with rec.step("grounded_answer", "llm", None):
            raise BudgetExceeded("llm_requests_per_query", "đủ 6/6")
    assert store.events[-1].status == "budget_exhausted"  # type: ignore[union-attr]


async def test_slow_warning_and_warning_events_validate() -> None:
    store = MemoryRunStore()
    rec = _rec(store)
    async with rec.step("temporal_validity_engine", "deterministic", None) as step:
        await rec.slow_warning(91_000, running_step_id=step.step_id)
        await rec.warning(
            "missing_pointer", "chunk không hydrate được", blocking=False, step_id=step.step_id
        )
    for e in store.events:
        jsonschema.validate(e.model_dump(mode="json", exclude_none=True), SCHEMA)
    assert {"slow_warning", "warning"} <= {e.type for e in store.events}


async def test_call_ids_are_unique_across_steps_and_skipped_step_is_visible() -> None:
    store = MemoryRunStore()
    rec = _rec(store)
    async with rec.step("legal_document_retrieval", "deterministic", None) as step:
        async with step.tool("t1", {}) as call:
            call.finish({"records": 1})
    async with rec.step("legal_relationship_retrieval", "deterministic", None) as step:
        async with step.tool("t2", {}) as call:
            call.finish({"records": 1})
    async with rec.step("temporal_validity_engine", "deterministic", None) as step:
        step.skip("không có văn bản cần kiểm tra")
    started = [e for e in store.events if e.type == "tool_started"]
    assert [e.call_id for e in started] == ["call-1", "call-2"]  # type: ignore[union-attr]
    assert [e.order for e in started] == [1, 1]  # type: ignore[union-attr]
    assert store.events[-1].status == "skipped"  # type: ignore[union-attr]
    assert set(rec.payloads()) == {"call-1", "call-2"}
