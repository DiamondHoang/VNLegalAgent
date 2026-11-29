"""Read, merge, track changes, and save the three VBPL Parquet tables."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import pyarrow as pa
import pyarrow.parquet as pq

from schema import METADATA_FIELDS


def read_table(path: Path, columns: list[str]) -> list[dict[str, Any]]:
    return pq.read_table(path, columns=columns).to_pylist() if path.exists() else []


def write_table(path: Path, rows: Iterable[dict[str, Any]], fields: tuple[str, ...]) -> None:
    table = pa.Table.from_pylist(list(rows), schema=pa.schema([(field, pa.string()) for field in fields]))
    pq.write_table(table, path, compression="zstd")


def merge(output: Path, crawl_path: Path) -> dict[str, int]:
    old_meta = {str(row["id"]): row for row in read_table(output / "metadata.parquet", list(METADATA_FIELDS))}
    old_content = {str(row["id"]): row for row in read_table(output / "content.parquet", ["id", "content_html"])}
    old_rels = read_table(output / "relationships.parquet", ["doc_id", "other_doc_id", "relationship"])
    refreshed: set[str] = set(); new_rels: list[dict[str, str]] = []
    changes: list[tuple[str, str, list[str], bool]] = []
    with crawl_path.open(encoding="utf-8") as source:
        for line in source:
            item = json.loads(line); meta = item["metadata"]; doc_id = str(meta["id"]); refreshed.add(doc_id)
            previous_meta = old_meta.get(doc_id); is_new = previous_meta is None
            merged_meta = {key: (str(meta.get(key)) if meta.get(key) not in (None, "") else (previous_meta or {}).get(key)) for key in METADATA_FIELDS}
            changed_fields = [key for key in METADATA_FIELDS if not is_new and merged_meta.get(key) != previous_meta.get(key)]
            old_meta[doc_id] = merged_meta
            html = item.get("content_html")
            if isinstance(html, str) and html.strip():
                if not is_new and old_content.get(doc_id, {}).get("content_html") != html:
                    changed_fields.append("content_html")
                old_content[doc_id] = {"id": doc_id, "content_html": html}
            new_rels.extend(item.get("relationships") or [])
            changes.append((doc_id, merged_meta.get("title") or "(không có tiêu đề)", changed_fields, is_new))
    if not refreshed:
        raise RuntimeError("Không nhận được văn bản nào từ VBPL; không cập nhật dữ liệu hiện có.")
    old_sets: dict[str, set[tuple[str, str, str]]] = defaultdict(set); new_sets: dict[str, set[tuple[str, str, str]]] = defaultdict(set)
    for edge in old_rels: old_sets[str(edge["doc_id"])].add((str(edge["doc_id"]), str(edge["other_doc_id"]), str(edge["relationship"])))
    for edge in new_rels: new_sets[str(edge["doc_id"])].add((str(edge["doc_id"]), str(edge["other_doc_id"]), str(edge["relationship"])))
    new_count = changed_count = unchanged_count = 0
    for doc_id, title, fields, is_new in changes:
        added, removed = len(new_sets[doc_id] - old_sets[doc_id]), len(old_sets[doc_id] - new_sets[doc_id])
        if is_new:
            new_count += 1; print(f"[MỚI] {doc_id} | {title}")
        elif fields or added or removed:
            changed_count += 1; detail = ", ".join(fields) if fields else "không đổi metadata"
            print(f"[CẬP NHẬT] {doc_id} | {title} | trường: {detail} | quan hệ: +{added}, -{removed}")
        else: unchanged_count += 1
    kept_rels = [edge for edge in old_rels if str(edge["doc_id"]) not in refreshed]
    relations = {(str(edge["doc_id"]), str(edge["other_doc_id"]), str(edge["relationship"])): edge for edge in kept_rels + new_rels}
    stage = Path(tempfile.mkdtemp(prefix="vbpl-stage-", dir=output.parent))
    try:
        write_table(stage / "metadata.parquet", old_meta.values(), METADATA_FIELDS)
        write_table(stage / "content.parquet", old_content.values(), ("id", "content_html"))
        write_table(stage / "relationships.parquet", relations.values(), ("doc_id", "other_doc_id", "relationship"))
        for name in ("metadata", "content", "relationships"): os.replace(stage / f"{name}.parquet", output / f"{name}.parquet")
    finally: shutil.rmtree(stage, ignore_errors=True)
    return {"metadata": len(old_meta), "content": len(old_content), "relationships": len(relations), "refreshed": len(refreshed), "new_documents": new_count, "updated_documents": changed_count, "unchanged_documents": unchanged_count}
