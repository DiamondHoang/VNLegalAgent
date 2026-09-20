"""Output schema and normalization helpers for VBPL gateway payloads."""

from __future__ import annotations

import json
import re
from datetime import date, datetime
from typing import Any, Iterable

METADATA_FIELDS = (
    "id", "title", "so_ky_hieu", "ngay_ban_hanh", "loai_van_ban",
    "ngay_co_hieu_luc", "ngay_het_hieu_luc",
    "ngay_dang_cong_bao", "nganh", "linh_vuc", "co_quan_ban_hanh",
    "chuc_danh", "nguoi_ky", "pham_vi",
    "tinh_trang_hieu_luc",
)
REFERENCE_TYPES = {
    1: "Bãi bỏ", 2: "Bản dịch", 3: "Căn cứ", 4: "Dẫn chiếu", 5: "Đình chỉ thi hành",
    6: "Đính chính", 7: "Hợp nhất", 8: "Hướng dẫn áp dụng",
    9: "Quy định chi tiết, hướng dẫn thi hành", 10: "Sửa đổi, bổ sung",
    11: "Tạm ngưng hiệu lực", 12: "Thay thế", 13: "Bổ sung", 14: "Giải thích", 15: "Công bố",
}


def date_from_portal(value: Any) -> date | None:
    if not value:
        return None
    text = str(value).strip()
    for fmt in ("%Y-%m-%dT%H:%M:%S.%fZ", "%Y-%m-%dT%H:%M:%SZ", "%Y-%m-%d", "%d/%m/%Y"):
        try:
            return datetime.strptime(text, fmt).date()
        except ValueError:
            pass
    # Catalog dates may contain an explicit UTC offset, e.g. ``+07:00``.
    try:
        return datetime.fromisoformat(text.replace("Z", "+00:00")).date()
    except ValueError:
        return None


def format_date(value: Any) -> str | None:
    parsed = date_from_portal(value)
    return parsed.strftime("%d/%m/%Y") if parsed else (str(value) if value else None)


def joined(values: Iterable[Any]) -> str | None:
    clean = list(dict.fromkeys(str(value).strip() for value in values if value and str(value).strip()))
    return ", ".join(clean) if clean else None


def unwrap_catalog(text: str) -> dict[str, Any] | None:
    decoder = json.JSONDecoder()
    for marker in re.finditer(r"[0-9a-f]+:(?=\{)", text):
        try:
            candidate, _ = decoder.raw_decode(text, marker.end())
        except json.JSONDecodeError:
            continue
        if isinstance(candidate, dict) and isinstance(candidate.get("items"), list):
            return candidate
    return None


def document_item(document: dict[str, Any], fallback_id: str) -> dict[str, Any]:
    """Convert a detail payload into an intermediate item for Parquet output."""
    doc_id = str(document.get("id") or fallback_id)
    issues, majors = document.get("documentIssues") or [], document.get("documentMajors") or []
    fields, references = document.get("documentFields") or [], document.get("references") or []
    relationships: list[dict[str, str]] = []
    for reference in references:
        target = (reference.get("targetDocument") or {}).get("id")
        if target:
            relationships.append({"doc_id": doc_id, "other_doc_id": str(target), "relationship":
                REFERENCE_TYPES.get(reference.get("referenceType"), f"Loại quan hệ {reference.get('referenceType')}")})
    return {"metadata": {"id": doc_id, "title": document.get("title"), "so_ky_hieu": document.get("docNum"),
        "ngay_ban_hanh": format_date(document.get("issueDate")), "loai_van_ban": (document.get("docType") or {}).get("name"),
        "ngay_co_hieu_luc": format_date(document.get("effFrom")), "ngay_het_hieu_luc": format_date(document.get("effTo")),
        "ngay_dang_cong_bao": format_date(document.get("publicDate")),
        "nganh": joined(item.get("name") for item in majors), "linh_vuc": joined(item.get("name") for item in fields),
        "co_quan_ban_hanh": joined(item.get("agencyName") for item in issues) or document.get("agencyName"),
        "chuc_danh": joined(item.get("jobTitleName") for item in issues), "nguoi_ky": joined(item.get("personName") for item in issues),
        "pham_vi": "Trung ương" if document.get("isLw") is True else "Địa phương" if document.get("isLw") is False else None,
        "tinh_trang_hieu_luc": (document.get("effStatus") or {}).get("name")},
        "content_html": (document.get("documentContent") or {}).get("content"), "relationships": relationships}
