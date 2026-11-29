"""Temporal rule engine: ví dụ A/B/C/D/E, thuộc tính (Hypothesis) và từng rule T01-T12 (T035)."""

from __future__ import annotations

import copy
import json
from datetime import date
from pathlib import Path
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from fixtures.temporal_examples import generate
from fixtures.temporal_examples.examples import (
    A_PATH,
    A_TEXT,
    B_CHANGE,
    B_PATH,
    CHUNK_IDS,
    SEVEN,
    build_examples,
    chunk,
    doc,
    node,
    requests_for,
)
from vnlegalagent.agents.temporal_validity_engine import canonical_path, run_temporal_rule_engine
from vnlegalagent.contracts.agents import TemporalValidityRequest, ValidityDecision

EXAMPLES = build_examples()
CASES = [(ex["name"], req, case) for ex in EXAMPLES for req, case in requests_for(ex)]
REPO_ROOT = Path(__file__).parents[4]


def _run(raw: dict[str, Any]) -> ValidityDecision:
    return run_temporal_rule_engine(TemporalValidityRequest.model_validate(raw))


def _hier(decision: ValidityDecision) -> list[dict[str, Any]]:
    return [
        {
            "doc_id": h.doc_id,
            "labels": list(canonical_path(h.hierarchy_path)),
            "status": h.status.value,
            "effective_text": h.effective_text,
            "valid_from": h.valid_from.isoformat() if h.valid_from else None,
            "valid_to": h.valid_to.isoformat() if h.valid_to else None,
        }
        for h in decision.hierarchy_results
    ]


def _request(
    as_of: str,
    docs: list[dict[str, Any]],
    chunks: list[dict[str, Any]],
    trees: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "as_of_date": as_of,
        "retrieval_context": {
            "documents": docs,
            "document_chunks": chunks,
            "relationship_trees": [],
        },
        "document_changes": {"document_change_trees": trees},
    }


# ------------------------------------------------------------------ ví dụ A/B/C/D/E (trước / đúng / sau mốc)
@pytest.mark.parametrize(
    ("name", "raw", "case"), CASES, ids=[f"{n}@{c['as_of']}" for n, _, c in CASES]
)
def test_examples_before_on_after_boundary(
    name: str, raw: dict[str, Any], case: dict[str, Any]
) -> None:
    decision = _run(raw)
    statuses = {r.doc_id: r.status.value for r in decision.document_results}
    for doc_id, expected in case["doc_status"].items():
        assert statuses[doc_id] == expected, f"{name}: văn bản {doc_id}"
    assert _hier(decision) == case["hierarchy"]
    assert len(decision.conflicts) == case["conflicts"]
    assert len(decision.missing_effective_dates) == case["missing"]
    assert decision.as_of_date == date.fromisoformat(case["as_of"])


def test_every_example_is_flagged_synthetic_and_has_before_on_after_cases() -> None:
    assert [ex["name"] for ex in EXAMPLES] == [
        "A_baseline", "A_with_end_date", "B_amends_A", "C_amends_B_chain", "D_reference_only", "E_independent",
    ]  # fmt: skip
    for ex in EXAMPLES:
        assert ex["synthetic"] is True and len(ex["cases"]) == 3


def test_committed_fixtures_match_generator() -> None:
    pretty, jsonl = generate.render()
    here = Path(generate.__file__).parent
    assert (here / "examples.json").read_text(encoding="utf-8") == pretty
    assert (here / "synthetic.jsonl").read_text(encoding="utf-8") == jsonl


def test_engine_does_not_mutate_its_input() -> None:
    _, raw, _ = next(c for c in CASES if c[0] == "C_amends_B_chain")
    before = copy.deepcopy(raw)
    request = TemporalValidityRequest.model_validate(raw)
    snapshot = request.model_dump_json()
    run_temporal_rule_engine(request)
    assert request.model_dump_json() == snapshot and raw == before


# ------------------------------------------------------------------ T01-T03: hiệu lực cấp văn bản
def test_null_end_with_confirmed_in_force_snapshot_is_in_force_without_claiming_permanence() -> (
    None
):
    raw = _request("2030-01-01", [doc("A", "2024-01-01", None, "Còn hiệu lực")], [], [])
    decision = _run(raw)
    assert decision.document_results[0].status.value == "CON_HIEU_LUC"
    assert decision.missing_effective_dates == []


def test_null_end_with_snapshot_saying_expired_follows_snapshot() -> None:
    raw = _request("2030-01-01", [doc("A", "2024-01-01", None, "Hết hiệu lực toàn bộ")], [], [])
    decision = _run(raw)
    assert decision.document_results[0].status.value == "HET_HIEU_LUC_TOAN_BO"
    assert decision.missing_effective_dates == []


def test_partial_snapshot_without_dated_amender_stays_in_force() -> None:
    """Cột tình trạng là trạng thái hiện nay, không có ngày hết một phần: không có văn bản sửa đổi có ngày thì không kết luận."""
    raw = _request("2030-01-01", [doc("A", "2024-01-01", None, "Hết hiệu lực một phần")], [], [])
    assert _run(raw).document_results[0].status.value == "CON_HIEU_LUC"


@pytest.mark.parametrize(
    ("as_of", "expected"), [("2026-06-30", "CON_HIEU_LUC"), ("2026-07-01", "HET_HIEU_LUC_MOT_PHAN")]
)
def test_partial_snapshot_uses_amender_effective_date(as_of: str, expected: str) -> None:
    raw = _request(as_of, [doc("A", "2024-01-01", None, "Hết hiệu lực một phần")], [], [])
    amender = node("B", "SUA_DOI_BO_SUNG", None, [])
    amender.pop("changes")
    amender["direction"] = "incoming"
    amender["metadata"] = {"ngay_co_hieu_luc": "2026-07-01"}
    raw["retrieval_context"]["relationship_trees"] = [
        {"document_id": "A", "affected_by": [amender]}
    ]
    assert _run(raw).document_results[0].status.value == expected


def test_missing_start_date_is_unknown_and_reported() -> None:
    decision = _run(_request("2025-01-01", [doc("A", None)], [], []))
    assert decision.document_results[0].status.value == "KHONG_XAC_DINH"
    assert decision.missing_effective_dates[0].missing_fields == ["ngay_co_hieu_luc"]


# ------------------------------------------------------------------ T04-T08: hành động
def _amend(action: str, path: dict[str, Any] | None, old: str | None, new: str | None, source_start: str = "2025-01-01",
           source: str = "B", target_doc: str = "A") -> dict[str, Any]:  # fmt: skip
    change = {"action": action, "target_hierarchy_path": path, "old_text": old, "new_text": new,
              "source_chunk_ids": [CHUNK_IDS["A"], CHUNK_IDS[source]]}  # fmt: skip
    return {
        "start": source_start,
        "tree": {"document_id": target_doc, "affected_by": [node(source, action, None, [change])]},
    }


def _world(
    as_of: str,
    tree: dict[str, Any],
    extra_docs: list[dict[str, Any]] | None = None,
    b_start: str | None = "2025-01-01",
) -> dict[str, Any]:
    docs = [doc("A", "2024-01-01"), doc("B", b_start)] + (extra_docs or [])
    chunks = [chunk("A", A_PATH, A_TEXT, 1), chunk("B", B_PATH, "Thay khoản 1 Điều 5 của A", 2)]
    return _request(as_of, docs, chunks, [tree])


def test_partial_phrase_replacement_keeps_rest_of_text() -> None:
    tree = _amend("SUA_DOI_BO_SUNG", A_PATH, "10 ngày", "3 ngày", "2025-01-01")["tree"]
    (h,) = _run(_world("2025-02-01", tree)).hierarchy_results
    assert h.effective_text == "Thời hạn xử lý hồ sơ là 3 ngày làm việc."


def test_supplement_adds_new_unit_when_path_absent_in_baseline() -> None:
    new_path = {"điều": {"nhãn": "Điều 5", "khoản": {"nhãn": "Khoản 2"}}}
    tree = _amend("BO_SUNG", new_path, None, "Bổ sung quy định mới.")["tree"]
    (h,) = _run(_world("2025-02-01", tree)).hierarchy_results
    assert h.status.value == "CON_HIEU_LUC" and h.effective_text == "Bổ sung quy định mới."


def test_scoped_repeal_makes_unit_lapse_and_document_partially_lapsed() -> None:
    tree = _amend("BAI_BO", A_PATH, None, None)["tree"]
    decision = _run(_world("2025-02-01", tree))
    (h,) = decision.hierarchy_results
    assert h.status.value == "HET_HIEU_LUC_TOAN_BO" and h.effective_text is None
    assert {r.doc_id: r.status.value for r in decision.document_results}[
        "A"
    ] == "HET_HIEU_LUC_MOT_PHAN"


def test_whole_document_repeal_and_suspension() -> None:
    repeal = _amend("BAI_BO", None, None, None)["tree"]
    statuses = {
        r.doc_id: r.status.value for r in _run(_world("2025-02-01", repeal)).document_results
    }
    assert statuses["A"] == "HET_HIEU_LUC_TOAN_BO"
    suspend = _amend("TAM_NGUNG_HIEU_LUC", None, None, None)["tree"]
    statuses = {
        r.doc_id: r.status.value for r in _run(_world("2025-02-01", suspend)).document_results
    }
    assert (
        statuses["A"] == "TAM_NGUNG_HIEU_LUC"
    )  # không suy tự phục hồi khi thiếu điều kiện kết thúc


def test_scoped_suspension_marks_unit_suspended() -> None:
    tree = _amend("DINH_CHI_THI_HANH", A_PATH, None, None)["tree"]
    (h,) = _run(_world("2025-02-01", tree)).hierarchy_results
    assert h.status.value == "TAM_NGUNG_HIEU_LUC"


def test_correction_applies_like_replacement() -> None:
    tree = _amend("DINH_CHINH", A_PATH, "10 ngày", "10 ngày làm", "2025-01-01")["tree"]
    (h,) = _run(_world("2025-02-01", tree)).hierarchy_results
    assert "10 ngày làm làm việc" in (h.effective_text or "")


# ------------------------------------------------------------------ T09, T10: không hỗ trợ / xung đột
def test_old_text_not_found_in_current_text_is_conflict_not_guess() -> None:
    tree = _amend("SUA_DOI_BO_SUNG", A_PATH, "99 ngày", "7 ngày")["tree"]
    decision = _run(_world("2025-02-01", tree))
    (h,) = decision.hierarchy_results
    assert h.status.value == "KHONG_XAC_DINH" and h.effective_text is None
    assert len(decision.conflicts) == 1 and "old_text" in decision.conflicts[0].reason


def test_two_overlapping_events_same_day_conflict_regardless_of_input_order() -> None:
    def tree(order: list[str]) -> dict[str, Any]:
        nodes = {
            "B": node(
                "B",
                "SUA_DOI_BO_SUNG",
                None,
                [
                    {
                        **B_CHANGE,
                        "new_text": "Thời hạn là 7 ngày.",
                        "source_chunk_ids": [CHUNK_IDS["B"]],
                    }
                ],
            ),
            "X": node(
                "X",
                "SUA_DOI_BO_SUNG",
                None,
                [
                    {
                        **B_CHANGE,
                        "new_text": "Thời hạn là 3 ngày.",
                        "source_chunk_ids": [CHUNK_IDS["A"]],
                    }
                ],
            ),
        }
        return {"document_id": "A", "affected_by": [nodes[k] for k in order]}

    results = []
    for order in (["B", "X"], ["X", "B"]):
        decision = _run(_world("2025-06-01", tree(order), [doc("X", "2025-01-01")]))
        (h,) = decision.hierarchy_results
        assert h.status.value == "KHONG_XAC_DINH" and h.effective_text is None
        assert len(decision.conflicts) == 1
        results.append(decision.model_dump_json())
    assert results[0] == results[1]  # thứ tự JSON không phải thứ tự pháp lý


def test_same_scope_different_days_apply_in_date_order() -> None:
    first = node(
        "B",
        "SUA_DOI_BO_SUNG",
        None,
        [{**B_CHANGE, "old_text": A_TEXT, "new_text": "Mười hai ngày."}],
    )
    second = node(
        "X",
        "SUA_DOI_BO_SUNG",
        None,
        [{**B_CHANGE, "old_text": "Mười hai ngày.", "new_text": "Hai ngày."}],
    )
    tree = {"document_id": "A", "affected_by": [second, first]}  # đảo thứ tự cố ý
    world = _world("2026-06-01", tree, [doc("X", "2026-01-01")])
    (h,) = _run(world).hierarchy_results
    assert h.effective_text == "Hai ngày." and h.valid_from == date(2026, 1, 1)


# ------------------------------------------------------------------ T11, T12: thông tin và tương lai
def test_informational_edge_never_changes_text_even_if_changes_are_present() -> None:
    bogus = node(
        "D", "DAN_CHIEU", None, [dict(B_CHANGE)]
    )  # extraction lỗi gán change cho quan hệ thông tin
    decision = _run(
        _world("2025-06-01", {"document_id": "A", "affected_by": [bogus]}, [doc("D", "2025-01-01")])
    )
    assert decision.hierarchy_results == []
    assert {r.doc_id: r.status.value for r in decision.document_results}["A"] == "CON_HIEU_LUC"


def test_future_event_is_not_applied_before_its_effective_date() -> None:
    tree = _amend("SUA_DOI_BO_SUNG", A_PATH, A_TEXT, SEVEN)["tree"]
    (h,) = _run(_world("2024-12-31", tree)).hierarchy_results
    assert h.effective_text == A_TEXT and h.valid_to == date(2025, 1, 1)


def test_event_whose_source_has_no_effective_date_is_reported_and_unit_is_unknown() -> None:
    tree = _amend("SUA_DOI_BO_SUNG", A_PATH, A_TEXT, SEVEN)["tree"]
    decision = _run(_world("2025-06-01", tree, b_start=None))
    (missing,) = [m for m in decision.missing_effective_dates if m.doc_id == "B"]
    assert (
        missing.missing_fields == ["ngay_co_hieu_luc"]
        and CHUNK_IDS["B"] in missing.source_chunk_ids
    )
    (h,) = decision.hierarchy_results
    assert h.status.value == "KHONG_XAC_DINH" and h.effective_text is None


# ------------------------------------------------------------------ chuỗi A-B-C: không bắc cầu máy móc
def _chain(c_change: dict[str, Any], c_start: str = "2026-01-01") -> dict[str, Any]:
    c_node = node("C", c_change["action"], None, [c_change])
    b_node = node("B", "SUA_DOI_BO_SUNG", [c_node], [B_CHANGE])
    chunks = [
        chunk("A", A_PATH, A_TEXT, 1),
        chunk("B", B_PATH, "Thay khoản 1 Điều 5 của A", 2),
        chunk("C", {"điều": {"nhãn": "Điều 1"}}, "...", 3),
    ]
    docs = [doc("A", "2024-01-01"), doc("B", "2025-01-01"), doc("C", c_start)]
    return _request("2026-06-01", docs, chunks, [{"document_id": "A", "affected_by": [b_node]}])


def test_chain_c_touching_other_part_of_b_leaves_a_with_bs_version() -> None:
    other = {"action": "SUA_DOI_BO_SUNG", "target_hierarchy_path": {"điều": {"nhãn": "Điều 9"}}, "old_text": "báo cáo",
             "new_text": "thông báo", "source_chunk_ids": [CHUNK_IDS["C"]]}  # fmt: skip
    (h,) = _run(_chain(other)).hierarchy_results
    assert h.effective_text == SEVEN and h.valid_from == date(2025, 1, 1)


def test_chain_c_phrase_not_in_bs_new_text_does_not_change_a() -> None:
    wrong = {"action": "SUA_DOI_BO_SUNG", "target_hierarchy_path": B_PATH, "old_text": "99 ngày", "new_text": "1 ngày",
             "source_chunk_ids": [CHUNK_IDS["C"]]}  # fmt: skip
    (h,) = _run(_chain(wrong)).hierarchy_results
    assert h.effective_text == SEVEN


def test_chain_c_repealing_the_part_that_amended_a_is_unknown_not_restored() -> None:
    repeal = {"action": "BAI_BO", "target_hierarchy_path": B_PATH, "old_text": None, "new_text": None,
              "source_chunk_ids": [CHUNK_IDS["C"]]}  # fmt: skip
    decision = _run(_chain(repeal))
    (h,) = decision.hierarchy_results
    assert (
        h.status.value == "KHONG_XAC_DINH"
        and h.effective_text != A_TEXT
        and h.effective_text is None
    )
    assert any("phục hồi" in c.reason for c in decision.conflicts)


def test_chain_deeper_than_two_levels_propagates_lineage() -> None:
    c_change = {"action": "SUA_DOI_BO_SUNG", "target_hierarchy_path": B_PATH, "old_text": "7 ngày làm việc",
                "new_text": "5 ngày làm việc", "source_chunk_ids": [CHUNK_IDS["C"]]}  # fmt: skip
    c_node = node("C", "SUA_DOI_BO_SUNG", None, [c_change])
    b_node = node("B", "SUA_DOI_BO_SUNG", [c_node], [B_CHANGE])
    raw = _chain(c_change)
    raw["document_changes"]["document_change_trees"] = [
        {"document_id": "A", "affected_by": [b_node]}
    ]
    (h,) = _run(raw).hierarchy_results
    assert h.effective_text == "Thời hạn xử lý hồ sơ là 5 ngày làm việc."
    assert set(h.applied_source_chunk_ids) >= {CHUNK_IDS["A"], CHUNK_IDS["B"], CHUNK_IDS["C"]}


# ------------------------------------------------------------------ Hypothesis
DATES = st.dates(min_value=date(2000, 1, 1), max_value=date(2040, 12, 31))


@settings(max_examples=150, deadline=None)
@given(start=DATES, end=st.none() | DATES, as_of=DATES)
def test_property_document_status_follows_start_end_without_changes(
    start: date, end: date | None, as_of: date
) -> None:
    (result,) = _run(
        _request(
            as_of.isoformat(),
            [doc("A", start.isoformat(), end.isoformat() if end else None)],
            [],
            [],
        )
    ).document_results
    if as_of < start:
        expected = "CHUA_CO_HIEU_LUC"
    elif end is not None and as_of > end:
        expected = "HET_HIEU_LUC_TOAN_BO"
    else:
        expected = "CON_HIEU_LUC"
    assert result.status.value == expected


@settings(max_examples=100, deadline=None)
@given(as_of=DATES, event_start=DATES)
def test_property_event_effective_only_from_its_start_date(as_of: date, event_start: date) -> None:
    tree = {
        "document_id": "A",
        "affected_by": [node("B", "SUA_DOI_BO_SUNG", None, [dict(B_CHANGE)])],
    }
    raw = _world(as_of.isoformat(), tree, b_start=event_start.isoformat())
    raw["retrieval_context"]["documents"][0] = doc("A", "2000-01-01")
    (h,) = _run(raw).hierarchy_results
    assert h.effective_text == (SEVEN if as_of >= event_start else A_TEXT)


@settings(max_examples=60, deadline=None)
@given(
    d1=DATES, d2=DATES, as_of=DATES, order=st.permutations([0, 1]),
)  # fmt: skip
def test_property_result_independent_of_input_order_and_deterministic(
    d1: date, d2: date, as_of: date, order: list[int]
) -> None:
    other_path = {"điều": {"nhãn": "Điều 7"}}
    n1 = node("B", "SUA_DOI_BO_SUNG", None, [dict(B_CHANGE)])
    n2 = node(
        "X",
        "BAI_BO",
        None,
        [
            {
                "action": "BAI_BO",
                "target_hierarchy_path": other_path,
                "old_text": None,
                "new_text": None,
                "source_chunk_ids": [CHUNK_IDS["A"]],
            }
        ],
    )
    nodes = [n1, n2]

    def build(seq: list[int]) -> dict[str, Any]:
        raw = _world(
            as_of.isoformat(),
            {"document_id": "A", "affected_by": [nodes[i] for i in seq]},
            [doc("X", d2.isoformat())],
            b_start=d1.isoformat(),
        )
        raw["retrieval_context"]["documents"][0] = doc("A", "2000-01-01")
        return raw

    first = _run(build([0, 1])).model_dump_json()
    assert _run(build(order)).model_dump_json() == first
    assert _run(build([0, 1])).model_dump_json() == first
    json.loads(first)


def _partial_snapshot_with_event(as_of: str, action: str) -> ValidityDecision:
    """A có cột "hết một phần" + văn bản sửa đổi trong đồ thị (hiệu lực 2026-01-01), rồi C tác động toàn văn bản từ 2026-06-01."""
    raw = _request(
        as_of,
        [doc("A", "2024-01-01", None, "Hết hiệu lực một phần"), doc("C", "2026-06-01")],
        [],
        [],
    )
    earlier = node("B", "SUA_DOI_BO_SUNG", None, [])
    earlier.pop("changes")
    earlier["direction"] = "incoming"
    earlier["metadata"] = {"ngay_co_hieu_luc": "2026-01-01"}
    raw["retrieval_context"]["relationship_trees"] = [
        {"document_id": "A", "affected_by": [earlier]}
    ]
    change = {
        "action": action,
        "target_hierarchy_path": None,
        "old_text": None,
        "new_text": None,
        "source_chunk_ids": [],
    }
    raw["document_changes"]["document_change_trees"] = [
        {"document_id": "A", "affected_by": [node("C", action, None, [change])]}
    ]
    return _run(raw)


@pytest.mark.parametrize(
    ("as_of", "action", "expected"),
    [
        (
            "2026-07-01",
            "BAI_BO",
            "HET_HIEU_LUC_TOAN_BO",
        ),  # đã sửa một phần rồi bị bãi bỏ toàn văn bản
        ("2026-07-01", "THAY_THE", "HET_HIEU_LUC_TOAN_BO"),
        (
            "2026-03-01",
            "BAI_BO",
            "HET_HIEU_LUC_MOT_PHAN",
        ),  # bãi bỏ chưa có hiệu lực: chỉ còn kết quả sửa một phần
    ],
)
def test_partially_amended_document_repealed_later_is_fully_expired(
    as_of: str, action: str, expected: str
) -> None:
    status = {
        r.doc_id: r.status.value
        for r in _partial_snapshot_with_event(as_of, action).document_results
    }
    assert status["A"] == expected


# ------------------------------------------------------------------ bộ test 240 câu: các lỗ hổng đã sửa
def test_null_end_with_suspended_snapshot_is_suspended() -> None:
    raw = _request("2030-01-01", [doc("A", "2024-01-01", None, "Ngưng hiệu lực")], [], [])
    assert _run(raw).document_results[0].status.value == "TAM_NGUNG_HIEU_LUC"


def test_missing_start_but_end_already_passed_is_expired_and_still_reported() -> None:
    decision = _run(
        _request("2025-06-01", [doc("A", None, "2025-01-01", "Hết hiệu lực toàn bộ")], [], [])
    )
    assert decision.document_results[0].status.value == "HET_HIEU_LUC_TOAN_BO"
    assert decision.missing_effective_dates[0].missing_fields == ["ngay_co_hieu_luc"]


def test_partial_snapshot_document_still_applies_provision_changes() -> None:
    """Văn bản đã bị sửa (cột 'hết một phần') vẫn phải áp thay đổi điều khoản; trước đây trả trạng thái nền và bỏ qua thay đổi."""
    tree = _amend("SUA_DOI_BO_SUNG", A_PATH, "10 ngày", "3 ngày", "2025-01-01")["tree"]
    raw = _world("2025-02-01", tree)
    raw["retrieval_context"]["documents"][0]["tinh_trang_hieu_luc"] = "Hết hiệu lực một phần"
    amender = node("B", "SUA_DOI_BO_SUNG", None, [])
    amender.pop("changes")
    amender["direction"] = "incoming"
    amender["metadata"] = {"ngay_co_hieu_luc": "2025-01-01"}
    raw["retrieval_context"]["relationship_trees"] = [
        {"document_id": "A", "affected_by": [amender]}
    ]
    decision = _run(raw)
    (h,) = decision.hierarchy_results
    assert h.effective_text == "Thời hạn xử lý hồ sơ là 3 ngày làm việc."
    assert {r.doc_id: r.status.value for r in decision.document_results}[
        "A"
    ] == "HET_HIEU_LUC_MOT_PHAN"


def test_correction_alone_does_not_make_document_partially_lapsed() -> None:
    tree = _amend("DINH_CHINH", A_PATH, "10 ngày", "3 ngày", "2025-01-01")["tree"]
    decision = _run(_world("2025-02-01", tree))
    assert {r.doc_id: r.status.value for r in decision.document_results}["A"] == "CON_HIEU_LUC"


@pytest.mark.parametrize("with_replacer", [False, True])
def test_expires_after_end_date(with_replacer: bool) -> None:
    """'Đến hết ngày X' còn hiệu lực: ngày hỏi = ngày hết vẫn CON_HIEU_LUC, kể cả khi văn bản thay thế bắt đầu đúng ngày đó."""
    raw = _request(
        "2025-06-30", [doc("A", "2024-01-01", "2025-06-30", "Hết hiệu lực toàn bộ")], [], []
    )
    amender = node("B", "THAY_THE", None, [])
    amender.pop("changes")
    amender["direction"] = "incoming"
    amender["metadata"] = {"ngay_co_hieu_luc": "2025-06-30"}
    if with_replacer:
        raw["retrieval_context"]["relationship_trees"] = [
            {"document_id": "A", "affected_by": [amender]}
        ]
    assert _run(raw).document_results[0].status.value == "CON_HIEU_LUC"
    raw["as_of_date"] = "2025-07-01"
    assert _run(raw).document_results[0].status.value == "HET_HIEU_LUC_TOAN_BO"


def test_text_change_without_new_text_keeps_provision_in_force_with_unknown_text() -> None:
    tree = _amend("SUA_DOI_BO_SUNG", A_PATH, None, None, "2025-01-01")["tree"]
    decision = _run(_world("2025-02-01", tree))
    (h,) = decision.hierarchy_results
    assert h.status.value == "CON_HIEU_LUC" and h.effective_text is None
    assert h.applied_source_chunk_ids  # thay đổi được ghi nhận là đã áp
    assert decision.conflicts == []
