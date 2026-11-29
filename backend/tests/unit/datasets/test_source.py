"""Phân tích và chọn tập nguồn thô trong data/ (T019)."""

import json
from datetime import date
from pathlib import Path

import pytest

from vnlegalagent.contracts.agents import RelationshipType
from vnlegalagent.datasets.source import (
    parse_metadata_row,
    parse_relationship_rows,
    select_documents,
    stream_chunks,
)


def _meta(**kw: str | None) -> dict[str, str | None]:
    base: dict[str, str | None] = {
        "id": "1", "title": "t", "so_ky_hieu": "01/2020", "ngay_ban_hanh": "28/05/2026",
        "loai_van_ban": "Nghị định", "ngay_co_hieu_luc": "08/06/2026", "ngay_het_hieu_luc": None,
        "nganh": None, "linh_vuc": "Lao động", "co_quan_ban_hanh": "CP", "chuc_danh": None,
        "nguoi_ky": None, "pham_vi": "Trung ương", "tinh_trang_hieu_luc": "Còn hiệu lực",
    }  # fmt: skip
    return base | kw


def test_dates_are_converted_to_iso_and_empty_end_stays_none() -> None:
    doc = parse_metadata_row(_meta())
    assert doc.ngay_ban_hanh == date(2026, 5, 28)
    assert doc.ngay_co_hieu_luc == date(2026, 6, 8)
    assert doc.ngay_het_hieu_luc is None  # "chưa biết", không phải vĩnh viễn
    assert doc.has_relationship is False


def test_bad_date_becomes_none_not_crash() -> None:
    assert parse_metadata_row(_meta(ngay_ban_hanh="31/02/2020")).ngay_ban_hanh is None


def test_relationship_mapping_and_unknown_are_counted() -> None:
    rows = [
        {"doc_id": "B", "other_doc_id": "A", "relationship": "Sửa đổi, bổ sung"},
        {"doc_id": "D", "other_doc_id": "A", "relationship": "Dẫn chiếu"},
        {"doc_id": "X", "other_doc_id": "A", "relationship": "Loại quan hệ 99"},
        {"doc_id": "B", "other_doc_id": "A", "relationship": "Sửa đổi, bổ sung"},  # trùng
    ]
    edges, unknown = parse_relationship_rows(rows)
    assert edges == [
        ("B", RelationshipType.SUA_DOI_BO_SUNG, "A"),
        ("D", RelationshipType.DAN_CHIEU, "A"),
    ]
    assert unknown == {"Loại quan hệ 99": 1}


def _graph() -> tuple[dict[str, dict[str, str | None]], list[tuple[str, RelationshipType, str]]]:
    S = RelationshipType.SUA_DOI_BO_SUNG
    meta = {i: _meta(id=i, linh_vuc="Lao động" if i != "Z" else "Thuế") for i in "ABCDEFNOZ"}
    # C -> B -> A (chuỗi sửa đổi), D dẫn chiếu A, E -> F tách biệt
    edges = [("B", S, "A"), ("C", S, "B"), ("D", RelationshipType.DAN_CHIEU, "A"), ("E", S, "F")]
    return meta, edges


def test_selection_includes_seed_chain_in_both_directions() -> None:
    meta, edges = _graph()
    sel = select_documents(meta, edges, seeds={"B"}, noise_per_seed=0, max_depth=5, rng_seed=1)
    assert sel.seed_ids == {"B"}
    assert sel.chain_ids == {
        "A",
        "C",
        "D",
    }  # A là đích, C tác động B; D dẫn chiếu A (cùng thành phần)
    assert "E" not in sel.document_ids and "F" not in sel.document_ids


def test_selection_depth_limit() -> None:
    meta, edges = _graph()
    sel = select_documents(meta, edges, seeds={"C"}, noise_per_seed=0, max_depth=1, rng_seed=1)
    assert sel.chain_ids == {"B"}


def test_noise_is_same_field_deterministic_and_excludes_selected() -> None:
    meta, edges = _graph()
    a = select_documents(meta, edges, seeds={"A"}, noise_per_seed=2, max_depth=5, rng_seed=7)
    b = select_documents(meta, edges, seeds={"A"}, noise_per_seed=2, max_depth=5, rng_seed=7)
    assert a.noise_ids == b.noise_ids and len(a.noise_ids) == 2
    assert a.noise_ids.isdisjoint(a.seed_ids | a.chain_ids)
    assert "Z" not in a.noise_ids  # khác lĩnh vực
    assert a.document_ids == a.seed_ids | a.chain_ids | a.noise_ids


def test_unknown_seed_is_reported() -> None:
    meta, edges = _graph()
    sel = select_documents(meta, edges, seeds={"nope"}, noise_per_seed=0, max_depth=5, rng_seed=1)
    assert sel.missing_seed_ids == {"nope"}


def test_stream_chunks_filters_by_doc_and_keeps_vector(tmp_path: Path) -> None:
    path = tmp_path / "emb.jsonl"
    rows = [
        {"chunk_id": f"{d}_{i}", "doc_id": d, "chunk_type": "điều", "hierarchy_path": {"a": 1},
         "content_text": "nội dung", "dense_vector": [0.1, 0.2], "variant": "V1"}
        for d in ("A", "B", "C") for i in (0, 1)
    ]  # fmt: skip
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", "utf-8")
    got = list(stream_chunks(path, {"A", "C"}))
    assert [c.chunk_id for c, _ in got] == ["A_0", "A_1", "C_0", "C_1"]
    chunk, vec = got[0]
    assert vec == [0.1, 0.2] and chunk.qdrant_id and chunk.content_text == "nội dung"


def test_stream_chunks_rejects_duplicate_chunk_id(tmp_path: Path) -> None:
    path = tmp_path / "emb.jsonl"
    row = {"chunk_id": "A_0", "doc_id": "A", "chunk_type": None, "hierarchy_path": {},
           "content_text": "x", "dense_vector": [1.0]}  # fmt: skip
    path.write_text(json.dumps(row) + "\n" + json.dumps(row) + "\n", "utf-8")
    with pytest.raises(ValueError, match="trùng"):
        list(stream_chunks(path, {"A"}))
