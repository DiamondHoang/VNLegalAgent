"""Metric thuần; chỉ số không áp dụng là value=None kèm na_reason, không bao giờ là 0 (T054)."""

import math

import pytest

from vnlegalagent.contracts.records import Metric
from vnlegalagent.evaluation import metrics as m


def test_recall_at_k_counts_relevant_in_top_k() -> None:
    metric = m.recall_at_k(["a", "x", "b", "y"], ["a", "b", "c"], k=3)
    assert metric.value == pytest.approx(2 / 3)


def test_recall_without_relevant_is_not_applicable_not_zero() -> None:
    metric = m.recall_at_k(["a"], [], k=5)
    assert metric.value is None
    assert metric.na_reason


def test_empty_retrieval_with_relevant_is_real_zero() -> None:
    assert m.recall_at_k([], ["a"], k=5).value == 0.0


def test_mrr_uses_first_relevant_rank() -> None:
    assert m.mrr(["x", "b", "a"], ["a", "b"]).value == pytest.approx(0.5)
    assert m.mrr(["x", "y"], ["a"]).value == 0.0


def test_ndcg_perfect_and_worse_ordering() -> None:
    perfect = m.ndcg_at_k(["a", "b", "x"], ["a", "b"], k=3).value
    worse = m.ndcg_at_k(["x", "a", "b"], ["a", "b"], k=3).value
    assert perfect == pytest.approx(1.0)
    assert worse is not None and 0 < worse < 1
    assert worse == pytest.approx((1 / math.log2(3) + 1 / math.log2(4)) / (1 + 1 / math.log2(3)))


def test_evidence_group_recall_needs_any_member_per_group() -> None:
    metric = m.evidence_group_recall(["c2", "z"], [["c1", "c2"], ["c9"]])
    assert metric.value == pytest.approx(0.5)
    assert m.evidence_group_recall(["c2"], []).value is None


def test_route_accuracy_is_binary() -> None:
    assert m.route_accuracy("HYBRID_RETRIEVAL", "HYBRID_RETRIEVAL").value == 1.0
    assert m.route_accuracy("LEGAL_DOCUMENT_RETRIEVAL", "HYBRID_RETRIEVAL").value == 0.0


def test_validity_accuracy_over_expected_documents() -> None:
    got = {"d1": "Còn hiệu lực", "d2": "Hết hiệu lực"}
    assert m.validity_accuracy(got, {"d1": "Còn hiệu lực", "d2": "Còn hiệu lực"}).value == 0.5
    assert m.validity_accuracy(got, None).value is None
    assert m.validity_accuracy({}, {"d1": "x"}).value == 0.0  # thiếu kết quả là sai, không phải n/a


def test_citation_validity_ratio_and_na_without_citations() -> None:
    assert m.citation_validity(["c1", "zz"], {"c1", "c2"}).value == 0.5
    none = m.citation_validity([], {"c1"})
    assert none.value is None and none.na_reason


def test_set_f1() -> None:
    assert m.set_f1({"a", "b"}, {"a", "b"}).value == 1.0
    assert m.set_f1({"a"}, {"a", "b"}).value == pytest.approx(2 / 3)
    assert m.set_f1(set(), set()).value is None
    assert m.set_f1({"a"}, set()).value == 0.0


def test_aggregate_skips_not_applicable_and_keeps_reason() -> None:
    agg = m.aggregate([Metric(value=1.0), Metric(value=None, na_reason="x"), Metric(value=0.0)])
    assert agg.value == 0.5
    empty = m.aggregate([Metric(value=None, na_reason="không có nhãn")])
    assert empty.value is None and "không có nhãn" in (empty.na_reason or "")
    assert m.aggregate([]).value is None


def test_percentile_nearest_rank() -> None:
    values = list(range(1, 101))
    assert m.percentile(values, 50) == 50
    assert m.percentile(values, 95) == 95
    assert m.percentile([], 50) is None


def test_latency_summary_keeps_unknown_in_denominator() -> None:
    s = m.latency_summary([1000, 2000, 100_000, None], threshold_ms=90_000)
    assert s.count == 4 and s.known == 3
    assert s.within_threshold_rate == pytest.approx(2 / 4)  # None tính là không đạt
    assert s.p50_ms == 2000
    assert s.p95_ms == 100_000
    empty = m.latency_summary([], threshold_ms=90_000)
    assert empty.p50_ms is None and empty.within_threshold_rate is None
