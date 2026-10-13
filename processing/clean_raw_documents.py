"""Filter raw VBPL documents that cannot be chunked from three Parquet tables.

Run:

    .\\.venv\\Scripts\\python.exe .\\processing\\clean_raw_documents.py

Source HTML remains unchanged. Text extraction for chunking happens later; changing
HTML here would lose tables and structural signals from legal documents.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import tempfile
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT_DIR = ROOT / "data" / "raw"
DEFAULT_OUTPUT_DIR = ROOT / "data" / "cleaned_v2"
METADATA_FIELDS_TO_DROP = frozenset({
    "ngay_dang_cong_bao",
})
NON_VISIBLE_TEXT_TAGS = frozenset({"head", "script", "style", "template"})


def nonempty(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


class VisibleTextExtractor(HTMLParser):
    """Collect text outside non-visible HTML elements."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.text_parts: list[str] = []
        self.ignored_tag_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() in NON_VISIBLE_TEXT_TAGS:
            self.ignored_tag_depth += 1

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() in NON_VISIBLE_TEXT_TAGS and self.ignored_tag_depth:
            self.ignored_tag_depth -= 1

    def handle_data(self, data: str) -> None:
        if not self.ignored_tag_depth:
            self.text_parts.append(data)


def has_visible_text(html_source: Any) -> bool:
    """Return whether the HTML contains visible non-whitespace text."""
    if not isinstance(html_source, str):
        return False
    extractor = VisibleTextExtractor()
    extractor.feed(html_source)
    extractor.close()
    return any(text.strip() for text in extractor.text_parts)


def read(path: Path) -> pa.Table:
    if not path.exists():
        raise FileNotFoundError(f"Thiếu file dữ liệu cần thiết: {path}")
    return pq.read_table(path)


def write(path: Path, table: pa.Table) -> None:
    pq.write_table(table, path, compression="zstd")


def without_fields(schema: pa.Schema, fields: frozenset[str]) -> pa.Schema:
    """Return the metadata schema without fields unavailable from the source."""
    return pa.schema(
        [field for field in schema if field.name not in fields],
        metadata=schema.metadata,
    )


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(
        description=(
            "Chỉ giữ văn bản VBPL có trạng thái hiệu lực và HTML có text hiển thị."
        )
    )
    parser.add_argument(
        "--input-dir", type=Path, default=DEFAULT_INPUT_DIR,
        help="Thư mục chứa Parquet thô (mặc định: data/raw).",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR,
        help="Thư mục chứa Parquet đã làm sạch (mặc định: data/cleaned_v2).",
    )
    parser.add_argument("--dry-run", action="store_true", help="Chỉ báo cáo, không thay file.")
    args = parser.parse_args()

    input_dir = args.input_dir.resolve()
    output_dir = args.output_dir.resolve()
    metadata = read(input_dir / "metadata.parquet")
    content = read(input_dir / "content.parquet")
    relationships = read(input_dir / "relationships.parquet")
    metadata_rows = metadata.to_pylist()
    content_rows = content.to_pylist()
    relationship_rows = relationships.to_pylist()

    content_ids = {
        str(row["id"])
        for row in content_rows
        if row.get("id") is not None and has_visible_text(row.get("content_html"))
    }
    effective_status_ids = {
        str(row["id"])
        for row in metadata_rows
        if row.get("id") is not None and nonempty(row.get("tinh_trang_hieu_luc"))
    }
    kept_ids = effective_status_ids & content_ids
    metadata_ids = {str(row["id"]) for row in metadata_rows if row.get("id") is not None}

    cleaned_metadata = [
        {key: value for key, value in row.items() if key not in METADATA_FIELDS_TO_DROP}
        for row in metadata_rows
        if str(row.get("id")) in kept_ids
    ]
    cleaned_content = [
        row
        for row in content_rows
        if str(row.get("id")) in kept_ids and has_visible_text(row.get("content_html"))
    ]
    # Keep targets outside this crawl, but remove links whose source or target
    # is known to have failed the cleaning criteria.
    cleaned_relationships = [
        row
        for row in relationship_rows
        if str(row.get("doc_id")) in kept_ids
        and (
            str(row.get("other_doc_id")) not in metadata_ids
            or str(row.get("other_doc_id")) in kept_ids
        )
    ]

    no_visible_html_text = sum(
        row.get("id") is not None and str(row["id"]) not in content_ids
        for row in metadata_rows
    )
    missing_effective_status = sum(
        row.get("id") is not None and not nonempty(row.get("tinh_trang_hieu_luc"))
        for row in metadata_rows
    )
    print(f"Thư mục input:  {input_dir}")
    print(f"Thư mục output: {output_dir}")
    print(f"metadata:      {len(metadata_rows):,} -> {len(cleaned_metadata):,}")
    print(f"content:       {len(content_rows):,} -> {len(cleaned_content):,}")
    print(f"relationships: {len(relationship_rows):,} -> {len(cleaned_relationships):,}")
    print(f"Số ID văn bản bị loại: {len({str(row['id']) for row in metadata_rows} - kept_ids):,}")
    print(f"Dòng metadata không có trạng thái hiệu lực: {missing_effective_status:,}")
    print(f"Dòng metadata có HTML không chứa text hiển thị: {no_visible_html_text:,}")
    if args.dry_run:
        print("Chạy thử: không có file nào bị thay đổi.")
        return

    output_dir.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix="clean-vbpl-", dir=output_dir.parent))
    try:
        cleaned_metadata_schema = without_fields(metadata.schema, METADATA_FIELDS_TO_DROP)
        write(stage / "metadata.parquet", pa.Table.from_pylist(cleaned_metadata, schema=cleaned_metadata_schema))
        write(stage / "content.parquet", pa.Table.from_pylist(cleaned_content, schema=content.schema))
        write(
            stage / "relationships.parquet",
            pa.Table.from_pylist(cleaned_relationships, schema=relationships.schema),
        )
        for name in ("metadata", "content", "relationships"):
            os.replace(stage / f"{name}.parquet", output_dir / f"{name}.parquet")
    finally:
        shutil.rmtree(stage, ignore_errors=True)
    print("Đã ghi cả ba file Parquet đã làm sạch.")


if __name__ == "__main__":
    main()
