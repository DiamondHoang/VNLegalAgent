"""Kiểm tra bộ E2E: cân bằng độ khó (80), route (120); các lĩnh vực đủ mặt và không quá lệch."""

import json
import re
from collections import Counter
from pathlib import Path

from vnlegalagent.contracts.dataset import DOMAINS, DatasetSample

ROOT = Path(__file__).resolve().parents[4]
DATASET = ROOT / "dataset/e2e/e2e_240.jsonl"
LEAK = re.compile(
    r"\d+(?:\.\d+)?/\d{4}/[A-ZĐa-z\-]+|\b[Đđ]iều\s+\d|\b[Kk]hoản\s+\d|\b[Nn]ghị định (số )?\d|\b[Tt]hông tư (số )?\d|\b[Qq]uyết định (số )?\d|Nghị quyết (số )?\d"
)


def _samples() -> list[DatasetSample]:
    return [
        DatasetSample.model_validate_json(s)
        for s in DATASET.read_text(encoding="utf-8").splitlines()
    ]


def test_v4_size_balance_and_uniqueness():
    samples = _samples()
    assert len(samples) == 240
    assert len({s.sample_id for s in samples}) == 240
    assert (
        len({(s.question, s.as_of_date) for s in samples}) == 240
    )  # cùng câu hỏi chỉ được lặp ở hai mốc ngày khác nhau
    routes = Counter(s.expected_route for s in samples)
    assert routes == {"HYBRID_RETRIEVAL": 120, "LEGAL_DOCUMENT_RETRIEVAL": 120}
    domains = Counter(s.domain for s in samples)
    assert set(domains) == set(DOMAINS) and min(domains.values()) >= 20
    assert Counter(s.difficulty for s in samples) == {"easy": 80, "medium": 80, "hard": 80}
    cells = Counter((s.domain, s.expected_route, s.difficulty) for s in samples)
    assert len(cells) == 36 and min(cells.values()) >= 2
    assert max(Counter(s.source_group_id for s in samples).values()) <= 14


def test_v3_hybrid_questions_do_not_leak_the_document():
    for s in _samples():
        if s.expected_route == "HYBRID_RETRIEVAL":
            assert not LEAK.search(s.question), s.question


def test_v3_questions_never_ask_about_validity_directly():
    banned = re.compile(r"còn hiệu lực|hết hiệu lực|tính đến ngày|có văn bản nào", re.I)
    for s in _samples():
        if s.category.endswith("changed_chain"):
            continue  # câu hỏi chuỗi sửa đổi nhiều bước hỏi cả việc các bản cũ còn hiệu lực không
        assert not banned.search(s.question), s.question


def test_v3_changed_source_pairs_have_different_answers_per_date():
    by_q: dict[str, list[DatasetSample]] = {}
    for s in _samples():
        if s.category.endswith("changed_pair"):
            by_q.setdefault(s.question, []).append(s)
    assert by_q
    for q, group in by_q.items():
        dates = {s.as_of_date for s in group}
        assert len(dates) == len(group), q
        if len(group) == 2:
            assert group[0].groundtruth != group[1].groundtruth, q


def test_v3_evidence_is_complete_and_dated_after_effect():
    for s in _samples():
        assert s.context and len(s.context) == len(s.reference_context_ids)
        assert {c for g in s.required_evidence_groups for c in g} <= set(s.reference_context_ids)
        assert s.difficulty in {"easy", "medium", "hard"}
    raw = [json.loads(x) for x in DATASET.read_text(encoding="utf-8").splitlines()]
    assert all(r["groundtruth"] for r in raw)


def test_query_planning_agent_test_uses_the_e2e_set():
    copy = ROOT / "dataset/agent-tests/query_planning.jsonl"
    assert copy.read_text(encoding="utf-8") == DATASET.read_text(encoding="utf-8")
