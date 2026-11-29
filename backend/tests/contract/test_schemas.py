"""Test hợp đồng (T010): mô hình Pydantic phải khớp các JSON Schema trong tài liệu và spec."""

import json
from pathlib import Path
from typing import Any

import pytest
from jsonschema import Draft202012Validator
from pydantic import TypeAdapter, ValidationError

from vnlegalagent.contracts import agents, records, trace

REPO = Path(__file__).resolve().parents[3]
SHARED_SCHEMA = json.loads(
    (REPO / "docs/architecture_examples/contracts.schema.json").read_text(encoding="utf-8")
)
CONTRACTS = REPO / "specs/001-legal-qa-multiagent/contracts"


def _validator(name: str) -> Draft202012Validator:
    schema = json.loads((CONTRACTS / name).read_text(encoding="utf-8"))
    Draft202012Validator.check_schema(schema)
    return Draft202012Validator(schema, format_checker=Draft202012Validator.FORMAT_CHECKER)


@pytest.mark.parametrize("model_name", sorted(SHARED_SCHEMA))
def test_agent_model_matches_shared_schema(model_name: str) -> None:
    model = getattr(agents, model_name)
    assert model.model_json_schema() == SHARED_SCHEMA[model_name]


RUN_ID = "5b0c6f7e-6f0e-4a57-9a3c-1f2d3e4f5a6b"
TS = "2026-11-18T10:00:00+07:00"

TRACE_SAMPLES: list[dict[str, Any]] = [
    {
        "seq": 1,
        "run_id": RUN_ID,
        "ts": TS,
        "type": "run_started",
        "query": "câu hỏi",
        "as_of_date": "2026-11-18",
        "date_source": "default_today",
        "limits": {"max_depth": 5},
    },
    {
        "seq": 2,
        "run_id": RUN_ID,
        "ts": TS,
        "type": "step_started",
        "step_id": "s1",
        "agent": "query_planning",
        "kind": "llm",
    },
    {
        "seq": 3,
        "run_id": RUN_ID,
        "ts": TS,
        "type": "tool_started",
        "step_id": "s1",
        "call_id": "c1",
        "order": 1,
        "tool": "find_documents",
    },
    {
        "seq": 4,
        "run_id": RUN_ID,
        "ts": TS,
        "type": "tool_finished",
        "step_id": "s1",
        "call_id": "c1",
        "status": "succeeded",
        "duration_ms": 12,
        "source_ids": ["d1"],
        "error": None,
    },
    {
        "seq": 5,
        "run_id": RUN_ID,
        "ts": TS,
        "type": "step_finished",
        "step_id": "s1",
        "status": "succeeded",
        "duration_ms": 30,
        "warnings": [],
    },
    {
        "seq": 6,
        "run_id": RUN_ID,
        "ts": TS,
        "type": "warning",
        "step_id": None,
        "code": "truncated",
        "detail": "cắt bớt",
        "blocking": False,
    },
    {
        "seq": 7,
        "run_id": RUN_ID,
        "ts": TS,
        "type": "slow_warning",
        "elapsed_ms": 90000,
        "running_step_id": "s2",
    },
    {
        "seq": 8,
        "run_id": RUN_ID,
        "ts": TS,
        "type": "run_finished",
        "status": "succeeded",
        "duration_ms": 91000,
    },
]


@pytest.mark.parametrize("sample", TRACE_SAMPLES, ids=[s["type"] for s in TRACE_SAMPLES])
def test_trace_event_valid_for_schema_and_model(sample: dict[str, Any]) -> None:
    _validator("trace-events.schema.json").validate(sample)
    event = TypeAdapter(trace.TraceEvent).validate_python(sample)
    dumped = TypeAdapter(trace.TraceEvent).dump_python(event, mode="json", exclude_none=True)
    _validator("trace-events.schema.json").validate(dumped)


def test_slow_warning_below_threshold_rejected() -> None:
    bad = {**TRACE_SAMPLES[6], "elapsed_ms": 89999}
    assert not _validator("trace-events.schema.json").is_valid(bad)
    with pytest.raises(ValidationError):
        TypeAdapter(trace.TraceEvent).validate_python(bad)


def test_run_finished_rejects_removed_statuses() -> None:
    bad = {**TRACE_SAMPLES[7], "status": "insufficient_evidence"}
    assert not _validator("trace-events.schema.json").is_valid(bad)
    with pytest.raises(ValidationError):
        TypeAdapter(trace.TraceEvent).validate_python(bad)


RECORD: dict[str, Any] = {
    "record_id": "r1",
    "run_id": "run1",
    "case_id": "case1",
    "group": "unit",
    "target": "temporal_validity_engine",
    "purpose": "ngày biên",
    "status": "passed",
    "attempts": 1,
    "flags": {"synthetic": True, "model_reviewed": False, "disputed": False},
    "created_at": TS,
    "metrics": {"f1": {"value": None, "na_reason": "không áp dụng"}},
    "tokens": None,
}


def test_test_record_valid_for_schema_and_model() -> None:
    _validator("test-record.schema.json").validate(RECORD)
    model = records.TestRecord.model_validate(RECORD)
    _validator("test-record.schema.json").validate(model.model_dump(mode="json"))
    assert model.metrics["f1"].value is None


def test_skipped_record_requires_reason() -> None:
    bad = {**RECORD, "status": "skipped"}
    assert not _validator("test-record.schema.json").is_valid(bad)
    with pytest.raises(ValidationError):
        records.TestRecord.model_validate(bad)


def test_failed_record_requires_failure() -> None:
    bad = {**RECORD, "status": "failed"}
    assert not _validator("test-record.schema.json").is_valid(bad)
    with pytest.raises(ValidationError):
        records.TestRecord.model_validate(bad)


def test_review_verdict_includes_clarification_labels() -> None:
    review = {"reviewer": "claude", "rubric_hash": "h", "verdict": "clarified_correctly"}
    good = {**RECORD, "review": review}
    _validator("test-record.schema.json").validate(good)
    assert records.TestRecord.model_validate(good).review is not None


def _candidate(option_id: str) -> dict[str, Any]:
    return {
        "option_id": option_id,
        "config_ref": "cfg",
        "run_id": "dev1",
        "metrics": {"recall@5": 0.8},
        "excluded": False,
    }


DECISION: dict[str, Any] = {
    "decision_id": "d1",
    "subject": "system",
    "benchmark_round": 1,
    "candidates": [_candidate("a"), _candidate("b")],
    "rule": {"primary_metric": "recall@5", "tie_cases": 3, "tie_continuous": 0.03},
    "outcome": "clear_winner",
    "chosen_option_id": "a",
    "reason": "cao nhất",
    "frozen_config_hash": "a" * 64,
    "created_at": TS,
}


def test_selection_decision_valid_for_schema_and_model() -> None:
    _validator("selection-decision.schema.json").validate(DECISION)
    model = records.SelectionDecision.model_validate(DECISION)
    _validator("selection-decision.schema.json").validate(model.model_dump(mode="json"))


def test_selection_decision_needs_two_candidates() -> None:
    bad = {**DECISION, "candidates": [_candidate("a")]}
    assert not _validator("selection-decision.schema.json").is_valid(bad)
    with pytest.raises(ValidationError):
        records.SelectionDecision.model_validate(bad)
