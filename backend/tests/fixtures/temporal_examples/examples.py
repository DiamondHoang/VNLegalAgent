"""Bộ ví dụ giả lập A/B/C/D/E cho temporal rule engine (T036a, FR-021, SC-001).

TOÀN BỘ là dữ liệu giả lập (cờ `synthetic`), không phải văn bản pháp luật thật. Kết quả mong đợi được
viết tay theo chính sách trong docs/architecture_design.tex, KHÔNG sinh từ engine.
Mỗi ví dụ có các ca ngày trước / đúng / sau mốc.
"""

from __future__ import annotations

from typing import Any

A_PATH = {
    "điều": {"nhãn": "Điều 5", "tiêu_đề": "Thời hạn xử lý hồ sơ", "khoản": {"nhãn": "Khoản 1"}}
}
B_PATH = {"điều": {"nhãn": "Điều 1", "tiêu_đề": "Sửa đổi A", "khoản": {"nhãn": "Khoản 1"}}}
A_LABELS = ["Điều 5", "Khoản 1"]

A_TEXT = "Thời hạn xử lý hồ sơ là 10 ngày làm việc."
SEVEN = "Thời hạn xử lý hồ sơ là 7 ngày làm việc."
FIVE = "Thời hạn xử lý hồ sơ là 5 ngày làm việc."
B_TEXT = f"Thay khoản 1 Điều 5 của A bằng: {SEVEN}"
C_TEXT = (
    "Trong khoản 1 Điều 1 của B, thay cụm từ 7 ngày làm việc bằng 5 ngày làm việc; "
    "áp dụng từ ngày 01/01/2026 cho quy định tại A."
)

CHUNK_IDS = {k: f"{k}_000000_syn" for k in "ABCDE"}


def doc(
    doc_id: str, start: str | None, end: str | None = None, status: str = "Chưa xác minh"
) -> dict[str, Any]:
    return {
        "id": doc_id, "title": f"Văn bản giả lập {doc_id}", "so_ky_hieu": f"DEMO-{doc_id}",
        "ngay_ban_hanh": start, "loai_van_ban": "Văn bản giả lập", "ngay_co_hieu_luc": start,
        "ngay_het_hieu_luc": end, "nganh": "Minh họa", "linh_vuc": "Hồ sơ giả lập",
        "co_quan_ban_hanh": "Cơ quan giả lập", "chuc_danh": None, "nguoi_ky": None,
        "pham_vi": "Giả lập", "tinh_trang_hieu_luc": status, "has_relationship": True,
    }  # fmt: skip


def chunk(letter: str, path: dict[str, Any], text: str, n: int) -> dict[str, Any]:
    return {
        "id": n, "qdrant_id": f"00000000-0000-5000-8000-00000000000{n}", "chunk_id": CHUNK_IDS[letter],
        "doc_id": letter, "chunk_type": "khoản", "hierarchy_path": path, "content_text": text,
        "semantic_score": None,
    }  # fmt: skip


def node(
    doc_id: str, rel: str, children: list[dict[str, Any]] | None, changes: list[dict[str, Any]]
) -> dict[str, Any]:
    legal = rel not in ("DAN_CHIEU", "CAN_CU")
    return {
        "document_id": doc_id, "relationship": rel, "name": rel,
        "category": "LEGAL_EFFECT" if legal else "INFORMATIONAL", "changes_document": legal,
        "affected_by": children or [], "changes": changes,
    }  # fmt: skip


B_CHANGE = {
    "action": "SUA_DOI_BO_SUNG", "target_hierarchy_path": A_PATH, "old_text": A_TEXT,
    "new_text": SEVEN, "source_chunk_ids": [CHUNK_IDS["A"], CHUNK_IDS["B"]],
}  # fmt: skip
C_CHANGE = {
    "action": "SUA_DOI_BO_SUNG", "target_hierarchy_path": B_PATH, "old_text": "7 ngày làm việc",
    "new_text": "5 ngày làm việc", "source_chunk_ids": [CHUNK_IDS["B"], CHUNK_IDS["C"]],
}  # fmt: skip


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


def _case(
    as_of: str, docs: dict[str, str], hier: list[dict[str, Any]] | None = None, **kw: int
) -> dict[str, Any]:
    return {
        "as_of": as_of,
        "doc_status": docs,
        "hierarchy": hier or [],
        "conflicts": kw.get("conflicts", 0),
        "missing": kw.get("missing", 0),
    }


def _h(
    status: str, text: str | None, valid_from: str | None, valid_to: str | None = None
) -> dict[str, Any]:
    return {
        "doc_id": "A",
        "labels": A_LABELS,
        "status": status,
        "effective_text": text,
        "valid_from": valid_from,
        "valid_to": valid_to,
    }


def build_examples() -> list[dict[str, Any]]:
    a_chunk = chunk("A", A_PATH, A_TEXT, 1)
    b_chunk = chunk("B", B_PATH, B_TEXT, 2)
    c_chunk = chunk("C", {"điều": {"nhãn": "Điều 1"}}, C_TEXT, 3)
    d_chunk = chunk(
        "D",
        {"điều": {"nhãn": "Điều 1"}},
        "Dẫn chiếu khoản 1 Điều 5 của A để tra cứu thời hạn xử lý hồ sơ.",
        4,
    )
    e_chunk = chunk(
        "E", {"điều": {"nhãn": "Điều 1"}}, "Hồ sơ minh họa độc lập được nộp trực tuyến.", 5
    )

    ex: list[dict[str, Any]] = []

    ex.append({
        "name": "A_baseline", "synthetic": True,
        "description": "Văn bản A không bị tác động; hiệu lực từ 2024-01-01, ngày hết hiệu lực để trống (chưa biết).",
        "docs": [doc("A", "2024-01-01")], "chunks": [a_chunk], "trees": [],
        "cases": [
            _case("2023-12-31", {"A": "CHUA_CO_HIEU_LUC"}),
            _case("2024-01-01", {"A": "CON_HIEU_LUC"}),
            _case("2024-06-01", {"A": "CON_HIEU_LUC"}),
        ],
    })  # fmt: skip

    ex.append({
        "name": "A_with_end_date", "synthetic": True,
        "description": "A có ngày hết hiệu lực 2025-01-01 (đóng [start, end]: đó là ngày cuối còn hiệu lực, từ 2025-01-02 hết).",
        "docs": [doc("A", "2024-01-01", "2025-01-01")], "chunks": [a_chunk], "trees": [],
        "cases": [
            _case("2024-12-31", {"A": "CON_HIEU_LUC"}),
            _case("2025-01-01", {"A": "CON_HIEU_LUC"}),
            _case("2025-01-02", {"A": "HET_HIEU_LUC_TOAN_BO"}),
        ],
    })  # fmt: skip

    b_trees = [
        {"document_id": "A", "affected_by": [node("B", "SUA_DOI_BO_SUNG", None, [B_CHANGE])]}
    ]
    ex.append({
        "name": "B_amends_A", "synthetic": True,
        "description": "B (hiệu lực 2025-01-01) thay khoản 1 Điều 5 của A: 10 ngày thành 7 ngày.",
        "docs": [doc("A", "2024-01-01"), doc("B", "2025-01-01")], "chunks": [a_chunk, b_chunk], "trees": b_trees,
        "cases": [
            _case("2024-12-31", {"A": "CON_HIEU_LUC", "B": "CHUA_CO_HIEU_LUC"},
                  [_h("CON_HIEU_LUC", A_TEXT, "2024-01-01", "2025-01-01")]),
            _case("2025-01-01", {"A": "HET_HIEU_LUC_MOT_PHAN", "B": "CON_HIEU_LUC"},
                  [_h("CON_HIEU_LUC", SEVEN, "2025-01-01")]),
            _case("2025-06-01", {"A": "HET_HIEU_LUC_MOT_PHAN", "B": "CON_HIEU_LUC"},
                  [_h("CON_HIEU_LUC", SEVEN, "2025-01-01")]),
        ],
    })  # fmt: skip

    c_trees = [{"document_id": "A", "affected_by": [
        node("B", "SUA_DOI_BO_SUNG", [node("C", "SUA_DOI_BO_SUNG", None, [C_CHANGE])], [B_CHANGE])
    ]}]  # fmt: skip
    ex.append({
        "name": "C_amends_B_chain", "synthetic": True,
        "description": "Chuỗi A <- B <- C: C (2026-01-01) sửa đúng cụm từ do B tạo ra cho A (7 thành 5 ngày).",
        "docs": [doc("A", "2024-01-01"), doc("B", "2025-01-01"), doc("C", "2026-01-01")],
        "chunks": [a_chunk, b_chunk, c_chunk], "trees": c_trees,
        "cases": [
            _case("2025-12-31", {"A": "HET_HIEU_LUC_MOT_PHAN", "C": "CHUA_CO_HIEU_LUC"},
                  [_h("CON_HIEU_LUC", SEVEN, "2025-01-01", "2026-01-01")]),
            _case("2026-01-01", {"A": "HET_HIEU_LUC_MOT_PHAN", "C": "CON_HIEU_LUC"},
                  [_h("CON_HIEU_LUC", FIVE, "2026-01-01")]),
            _case("2026-06-01", {"A": "HET_HIEU_LUC_MOT_PHAN"}, [_h("CON_HIEU_LUC", FIVE, "2026-01-01")]),
        ],
    })  # fmt: skip

    d_trees = [{"document_id": "A", "affected_by": [node("D", "DAN_CHIEU", None, [])]}]
    ex.append({
        "name": "D_reference_only", "synthetic": True,
        "description": "D chỉ dẫn chiếu A (quan hệ thông tin): không sinh thay đổi nội dung hay hiệu lực.",
        "docs": [doc("A", "2024-01-01"), doc("D", "2025-01-01")], "chunks": [a_chunk, d_chunk], "trees": d_trees,
        "cases": [
            _case("2024-12-31", {"A": "CON_HIEU_LUC", "D": "CHUA_CO_HIEU_LUC"}),
            _case("2025-01-01", {"A": "CON_HIEU_LUC", "D": "CON_HIEU_LUC"}),
            _case("2025-06-01", {"A": "CON_HIEU_LUC", "D": "CON_HIEU_LUC"}),
        ],
    })  # fmt: skip

    ex.append({
        "name": "E_independent", "synthetic": True,
        "description": "E độc lập, không có quan hệ; hiệu lực từ 2024-06-01.",
        "docs": [doc("E", "2024-06-01")], "chunks": [e_chunk], "trees": [],
        "cases": [
            _case("2024-05-31", {"E": "CHUA_CO_HIEU_LUC"}),
            _case("2024-06-01", {"E": "CON_HIEU_LUC"}),
            _case("2024-09-01", {"E": "CON_HIEU_LUC"}),
        ],
    })  # fmt: skip

    return ex


def requests_for(example: dict[str, Any]) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """(TemporalValidityRequest dạng dict, ca mong đợi) cho từng ngày của một ví dụ."""
    return [
        (_request(c["as_of"], example["docs"], example["chunks"], example["trees"]), c)
        for c in example["cases"]
    ]
