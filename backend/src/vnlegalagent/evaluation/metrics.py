"""Metric thuần của đánh giá (FR-022, FR-027): không I/O, không LLM.

Quy tắc chung: chỉ số không áp dụng là `Metric(value=None, na_reason=...)`, không bao giờ là 0.
Giá trị 0 chỉ dành cho trường hợp áp dụng được mà kết quả sai.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence

from pydantic import BaseModel

from vnlegalagent.contracts.records import Metric


def _na(reason: str) -> Metric:
    return Metric(value=None, na_reason=reason)


def recall_at_k(ranked: Sequence[str], relevant: Sequence[str], k: int) -> Metric:
    rel = set(relevant)
    if not rel:
        return _na("không có nguồn chuẩn để tính recall")
    return Metric(value=len(rel & set(ranked[:k])) / len(rel))


def mrr(ranked: Sequence[str], relevant: Sequence[str]) -> Metric:
    rel = set(relevant)
    if not rel:
        return _na("không có nguồn chuẩn để tính MRR")
    for position, item in enumerate(ranked, start=1):
        if item in rel:
            return Metric(value=1 / position)
    return Metric(value=0.0)


def ndcg_at_k(ranked: Sequence[str], relevant: Sequence[str], k: int) -> Metric:
    rel = set(relevant)
    if not rel:
        return _na("không có nguồn chuẩn để tính nDCG")
    dcg = sum(1 / math.log2(i + 1) for i, item in enumerate(ranked[:k], start=1) if item in rel)
    ideal = sum(1 / math.log2(i + 1) for i in range(1, min(len(rel), k) + 1))
    return Metric(value=dcg / ideal)


def evidence_group_recall(retrieved: Sequence[str], groups: Sequence[Sequence[str]]) -> Metric:
    """Tỷ lệ nhóm bằng chứng bắt buộc có ít nhất một thành viên trong kết quả."""
    if not groups:
        return _na("mẫu không có nhóm bằng chứng bắt buộc")
    got = set(retrieved)
    return Metric(value=sum(1 for g in groups if got & set(g)) / len(groups))


def route_accuracy(predicted: str | None, expected: str) -> Metric:
    return Metric(value=1.0 if predicted == expected else 0.0)


def validity_accuracy(predicted: Mapping[str, str], expected: Mapping[str, str] | None) -> Metric:
    """Đúng trạng thái hiệu lực trên các văn bản có nhãn; văn bản thiếu kết quả tính là sai."""
    if not expected:
        return _na("mẫu không có nhãn hiệu lực")
    hits = sum(1 for doc_id, status in expected.items() if predicted.get(doc_id) == status)
    return Metric(value=hits / len(expected))


def citation_validity(cited_chunk_ids: Sequence[str], known_chunk_ids: set[str]) -> Metric:
    if not cited_chunk_ids:
        return _na("câu trả lời không có trích dẫn")
    return Metric(
        value=sum(1 for c in cited_chunk_ids if c in known_chunk_ids) / len(cited_chunk_ids)
    )


def set_f1(predicted: set[str], gold: set[str]) -> Metric:
    if not gold and not predicted:
        return _na("không có phần tử chuẩn lẫn dự đoán")
    tp = len(predicted & gold)
    if tp == 0:
        return Metric(value=0.0)
    precision, recall = tp / len(predicted), tp / len(gold)
    return Metric(value=2 * precision * recall / (precision + recall))


def aggregate(metrics: Iterable[Metric]) -> Metric:
    """Trung bình trên các ca áp dụng được; không ca nào áp dụng thì không áp dụng."""
    items = list(metrics)
    values = [x.value for x in items if x.value is not None]
    if values:
        return Metric(value=sum(values) / len(values))
    reasons = sorted({x.na_reason for x in items if x.na_reason})
    return _na("; ".join(reasons) if reasons else "không có ca nào để tính")


def percentile(values: Sequence[float], q: float) -> float | None:
    """Phân vị theo thứ hạng gần nhất (xác định, không nội suy)."""
    if not values:
        return None
    ordered = sorted(values)
    return ordered[max(0, math.ceil(q / 100 * len(ordered)) - 1)]


class LatencySummary(BaseModel):
    count: int  # mẫu số: mọi ca, kể cả ca lỗi/không có độ trễ
    known: int
    p50_ms: float | None
    p95_ms: float | None
    threshold_ms: int
    within_threshold_rate: float | None


def latency_summary(latencies: Sequence[int | None], *, threshold_ms: int) -> LatencySummary:
    """p50/p95 trên các độ trễ đã biết; tỷ lệ ≤ ngưỡng lấy mẫu số là mọi ca (SC-011)."""
    known = [x for x in latencies if x is not None]
    total = len(latencies)
    return LatencySummary(
        count=total,
        known=len(known),
        p50_ms=percentile(known, 50),
        p95_ms=percentile(known, 95),
        threshold_ms=threshold_ms,
        within_threshold_rate=(sum(1 for x in known if x <= threshold_ms) / total)
        if total
        else None,
    )
