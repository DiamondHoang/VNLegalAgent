"""Đọc và chọn tập nguồn thô trong `data/` (Parquet đã làm sạch, chunk kèm vector đã tính sẵn)."""

from __future__ import annotations

import itertools
import json
import random
import re
from collections import Counter, deque
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Any

from vnlegalagent.contracts.agents import DocumentChunk, DocumentMetadata, RelationshipType
from vnlegalagent.contracts.ids import qdrant_id_for

Edge = tuple[str, RelationshipType, str]  # (văn bản tác động, loại, văn bản bị tác động)

# Tên quan hệ trong Parquet (crawler/schema.py REFERENCE_TYPES) -> enum hợp đồng.
RELATIONSHIP_BY_NAME: dict[str, RelationshipType] = {
    "Bãi bỏ": RelationshipType.BAI_BO,
    "Bản dịch": RelationshipType.BAN_DICH,
    "Căn cứ": RelationshipType.CAN_CU,
    "Dẫn chiếu": RelationshipType.DAN_CHIEU,
    "Đình chỉ thi hành": RelationshipType.DINH_CHI_THI_HANH,
    "Đính chính": RelationshipType.DINH_CHINH,
    "Hợp nhất": RelationshipType.HOP_NHAT,
    "Hướng dẫn áp dụng": RelationshipType.HUONG_DAN_AP_DUNG,
    "Quy định chi tiết, hướng dẫn thi hành": (
        RelationshipType.QUY_DINH_CHI_TIET_HUONG_DAN_THI_HANH
    ),
    "Sửa đổi, bổ sung": RelationshipType.SUA_DOI_BO_SUNG,
    "Tạm ngưng hiệu lực": RelationshipType.TAM_NGUNG_HIEU_LUC,
    "Thay thế": RelationshipType.THAY_THE,
    "Bổ sung": RelationshipType.BO_SUNG,
    "Giải thích": RelationshipType.GIAI_THICH,
    "Công bố": RelationshipType.CONG_BO,
}

_DOC_ID_IN_LINE = re.compile(r'"doc_id"\s*:\s*"([^"]*)"')


def _iso(value: str | None) -> date | None:
    if not value:
        return None
    try:
        return datetime.strptime(value.strip(), "%d/%m/%Y").date()
    except ValueError:
        return None  # ngày hỏng thành "chưa biết", không làm hỏng cả lượt nạp


def parse_metadata_row(row: Mapping[str, Any]) -> DocumentMetadata:
    def text(key: str) -> str | None:
        value = row.get(key)
        return None if value is None else str(value)

    return DocumentMetadata(
        id=str(row["id"]),
        title=text("title"),
        so_ky_hieu=text("so_ky_hieu"),
        ngay_ban_hanh=_iso(text("ngay_ban_hanh")),
        loai_van_ban=text("loai_van_ban"),
        ngay_co_hieu_luc=_iso(text("ngay_co_hieu_luc")),
        ngay_het_hieu_luc=_iso(text("ngay_het_hieu_luc")),
        nganh=text("nganh"),
        linh_vuc=text("linh_vuc"),
        co_quan_ban_hanh=text("co_quan_ban_hanh"),
        chuc_danh=text("chuc_danh"),
        nguoi_ky=text("nguoi_ky"),
        pham_vi=text("pham_vi"),
        tinh_trang_hieu_luc=text("tinh_trang_hieu_luc"),
        has_relationship=False,
    )


def parse_relationship_rows(rows: Iterable[Mapping[str, Any]]) -> tuple[list[Edge], dict[str, int]]:
    """Trả (cạnh duy nhất theo thứ tự xuất hiện, số lượng theo tên quan hệ lạ)."""
    edges: list[Edge] = []
    seen: set[Edge] = set()
    unknown: Counter[str] = Counter()
    for row in rows:
        rel = RELATIONSHIP_BY_NAME.get(str(row["relationship"]))
        if rel is None:
            unknown[str(row["relationship"])] += 1
            continue
        edge = (str(row["doc_id"]), rel, str(row["other_doc_id"]))
        if edge not in seen:
            seen.add(edge)
            edges.append(edge)
    return edges, dict(unknown)


@dataclass
class Selection:
    seed_ids: set[str]
    chain_ids: set[str] = field(default_factory=set)
    noise_ids: set[str] = field(default_factory=set)
    missing_seed_ids: set[str] = field(default_factory=set)

    @property
    def document_ids(self) -> set[str]:
        return self.seed_ids | self.chain_ids | self.noise_ids


def select_documents(
    metadata: Mapping[str, Mapping[str, Any]],
    edges: list[Edge],
    *,
    seeds: set[str],
    noise_per_seed: int,
    max_depth: int,
    rng_seed: int,
    follow_types: set[RelationshipType] | None = None,
) -> Selection:
    """Hạt giống + chuỗi quan hệ (hai chiều, tới `max_depth` cạnh) + nhiễu cùng lĩnh vực."""
    present = {s for s in seeds if s in metadata}
    adjacent: dict[str, set[str]] = {}
    for source, rel, target in edges:
        if follow_types is not None and rel not in follow_types:
            continue
        adjacent.setdefault(source, set()).add(target)
        adjacent.setdefault(target, set()).add(source)

    chain: set[str] = set()
    queue: deque[tuple[str, int]] = deque((s, 0) for s in sorted(present))
    visited = set(present)
    while queue:
        node, depth = queue.popleft()
        if depth == max_depth:
            continue
        for nxt in sorted(adjacent.get(node, ())):
            if nxt not in visited and nxt in metadata:
                visited.add(nxt)
                chain.add(nxt)
                queue.append((nxt, depth + 1))

    fields = {metadata[s].get("linh_vuc") for s in present}
    taken = present | chain
    candidates = sorted(
        d for d, m in metadata.items() if d not in taken and m.get("linh_vuc") in fields
    )
    want = min(noise_per_seed * len(present), len(candidates))
    noise = set(random.Random(rng_seed).sample(candidates, want)) if want else set()
    return Selection(
        seed_ids=present, chain_ids=chain, noise_ids=noise, missing_seed_ids=seeds - present
    )


def stream_chunks(
    path: Path, doc_ids: set[str], *, skip_lines: int = 0
) -> Iterator[tuple[DocumentChunk, list[float]]]:
    """Đọc JSONL từng dòng (tệp hàng chục GB); chỉ phân tích dòng thuộc văn bản đã chọn."""
    seen: set[str] = set()
    with path.open(encoding="utf-8") as fh:
        for _ in itertools.islice(fh, skip_lines):  # chạy tiếp sau khi nạp dở: bỏ các dòng đã nạp
            pass
        for line in fh:
            match = _DOC_ID_IN_LINE.search(line)
            if match is not None and match.group(1) not in doc_ids:
                continue
            row = json.loads(line)
            if row["doc_id"] not in doc_ids:
                continue
            chunk_id = row["chunk_id"]
            if chunk_id in seen:
                raise ValueError(f"chunk_id trùng trong nguồn: {chunk_id}")
            seen.add(chunk_id)
            chunk = DocumentChunk(
                id=0,
                qdrant_id=qdrant_id_for(chunk_id),
                chunk_id=chunk_id,
                doc_id=row["doc_id"],
                chunk_type=row.get("chunk_type"),
                hierarchy_path=row["hierarchy_path"],
                content_text=row["content_text"],
            )
            yield chunk, [float(x) for x in row["dense_vector"]]
