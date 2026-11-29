"""Tiện ích dùng chung cho các baseline và thí nghiệm (ghi nhật ký, ghi JSON, chuẩn hoá trích dẫn/hiệu lực)."""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any

VALIDITY = "CHUA_CO_HIEU_LUC | CON_HIEU_LUC | HET_HIEU_LUC_MOT_PHAN | HET_HIEU_LUC_TOAN_BO | TAM_NGUNG_HIEU_LUC | KHONG_XAC_DINH"

_CHUNK_ID = re.compile(r"_\d{6}_[0-9a-f]{12}$")


def coerce_citations(value: Any, chunk_ids: bool = False) -> Any:
    """Model nhỏ đôi khi trả trích dẫn là chuỗi trần thay vì object: chuyển chuỗi thành object (chunk_id nếu giống mã đoạn)."""
    if value is None:  # model trả null
        return []
    if isinstance(value, str):  # cả danh sách bị trả thành một chuỗi
        value = [value]
    if not isinstance(value, list):
        return value
    out = [({"chunk_id": v} if chunk_ids and _CHUNK_ID.search(v) else {"so_ky_hieu": v}) if isinstance(v, str) else v
           for v in value]  # fmt: skip
    for c in out:  # model nhỏ đôi khi trả provision là dict/list lồng nhau: làm phẳng thành chuỗi
        if (
            isinstance(c, dict)
            and c.get("provision") is not None
            and not isinstance(c["provision"], str)
        ):
            c["provision"] = _flatten(c["provision"])
    return out


def _flatten(v: Any) -> str:
    if isinstance(v, dict):
        return " ".join(x for x in (_flatten(i) for i in v.values()) if x)
    if isinstance(v, list):
        return " ".join(x for x in (_flatten(i) for i in v) if x)
    return "" if v is None else str(v)


def coerce_validity(value: Any) -> Any:
    """document_validity không dùng để chấm (bộ v3 không có expected_validity): bỏ phần tử sai cấu trúc thay vì làm hỏng cả câu."""
    return [v for v in value if isinstance(v, dict)] if isinstance(value, list) else []


def log_factory(path: Path):
    def log(msg: str) -> None:
        line = f"[{datetime.now():%H:%M:%S}] {msg}"
        print(line, flush=True)
        with path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    return log


def write(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
