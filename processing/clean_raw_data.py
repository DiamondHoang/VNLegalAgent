"""Filter VBPL data: exclude documents missing status, title, or text, or containing images.

Run: python processing/clean_raw_data.py
Use --dry-run to preview statistics; by default, write three tables to data/cleaned.
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import sys
import tempfile
import unicodedata
from html.parser import HTMLParser
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT_DIR = ROOT / "data" / "raw"
METADATA_FIELDS_TO_DROP = frozenset({"ngay_dang_cong_bao"})
NON_VISIBLE_TEXT_TAGS = frozenset({"head", "script", "style", "template"})


def nonempty(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


class VisibleTextExtractor(HTMLParser):
    """Extract text outside HTML elements with non-visible content."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.text_parts: list[str] = []
        self.ignored_tag_depth = 0

    def handle_starttag(self, tag, attrs) -> None:
        if tag.lower() in NON_VISIBLE_TEXT_TAGS:
            self.ignored_tag_depth += 1

    def handle_endtag(self, tag) -> None:
        if tag.lower() in NON_VISIBLE_TEXT_TAGS and self.ignored_tag_depth:
            self.ignored_tag_depth -= 1

    def handle_data(self, data) -> None:
        if not self.ignored_tag_depth:
            self.text_parts.append(data)


def has_visible_text(html_source: object) -> bool:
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
    return pa.schema([field for field in schema if field.name not in fields], metadata=schema.metadata)

DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parents[1] / "data" / "cleaned"
IMAGE_DATA_URL = re.compile(r"data:image/[a-z0-9.+-]+\s*;\s*base64\s*,", re.I)


class ImageTagDetector(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.found = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() == "img":
            self.found = True

    handle_startendtag = handle_starttag


def contains_image(html: object) -> bool:
    if not isinstance(html, str):
        return False
    if IMAGE_DATA_URL.search(html):
        return True
    if "<" not in html or "img" not in html.lower():
        return False
    detector = ImageTagDetector()
    detector.feed(html)
    return detector.found


def meaningful_title(value: object) -> bool:
    if not isinstance(value, str):
        return False
    title = unicodedata.normalize("NFKC", value).strip()
    return (bool(re.search(r"[^\W\d_]", title, re.UNICODE))
            and title.casefold() not in {
                "null", "none", "nan", "n/a", "không có", "chưa có", "no number",
            })


def print_table(title: str, headers: tuple[str, ...], rows: list[tuple]) -> None:
    """Print a table with left-aligned labels and right-aligned values using standard libraries."""
    cells = [tuple(unicodedata.normalize("NFC", str(value)) for value in row) for row in rows]
    widths = [max(len(header), *(len(row[i]) for row in cells)) for i, header in enumerate(headers)]
    border = "+" + "+".join("-" * (width + 2) for width in widths) + "+"

    def line(row):
        return "| " + " | ".join(value.ljust(widths[i]) if i == 0 else value.rjust(widths[i])
                                  for i, value in enumerate(row)) + " |"

    print(f"\n{title}\n{border}\n{line(headers)}\n{border}")
    for row in cells:
        print(line(row))
    print(border)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    metadata = read(args.input_dir / "metadata.parquet")
    content = read(args.input_dir / "content.parquet")
    relationships = read(args.input_dir / "relationships.parquet")
    metadata_rows = metadata.to_pylist()
    content_rows = content.to_pylist()
        # Parse HTML once for both filtering and exclusion-reason statistics.
    content_checks = [
        (str(row["id"]), has_visible_text(row.get("content_html")), contains_image(row.get("content_html")))
        for row in content_rows if row.get("id") is not None
    ]
    valid_content_ids = {doc_id for doc_id, has_text, has_image in content_checks if has_text and not has_image}
    text_ids = {doc_id for doc_id, has_text, _ in content_checks if has_text}
    image_ids = {doc_id for doc_id, _, has_image in content_checks if has_image}
    metadata_ids = {str(row["id"]) for row in metadata_rows if row.get("id") is not None}
    kept_ids = {
        str(row["id"]) for row in metadata_rows
        if row.get("id") is not None and nonempty(row.get("tinh_trang_hieu_luc"))
        and meaningful_title(row.get("title"))
    } & valid_content_ids

    cleaned_metadata = [
        {key: value for key, value in row.items() if key not in METADATA_FIELDS_TO_DROP}
        for row in metadata_rows if str(row.get("id")) in kept_ids
    ]
    cleaned_content = [row for row in content_rows if str(row.get("id")) in kept_ids]
    cleaned_relationships = [
        row for row in relationships.to_pylist()
        if str(row.get("doc_id")) in kept_ids
        and (str(row.get("other_doc_id")) not in metadata_ids
             or str(row.get("other_doc_id")) in kept_ids)
    ]
    removed_ids = metadata_ids - kept_ids
    print("\nBÁO CÁO LÀM SẠCH DỮ LIỆU")
    print(f"Đầu vào : {args.input_dir.resolve()}")
    print(f"Đầu ra  : {args.output_dir.resolve()}")
    print(f"Chế độ  : {'Chạy thử — không ghi file' if args.dry_run else 'Ghi dữ liệu đã làm sạch'}")
    print_table("SỐ DÒNG TRƯỚC VÀ SAU LỌC", ("Bảng", "Đầu vào", "Giữ lại", "Loại bỏ"), [
        (name, f"{before:,}", f"{after:,}", f"{before - after:,}")
        for name, before, after in (
            ("metadata", len(metadata_rows), len(cleaned_metadata)),
            ("content", len(content_rows), len(cleaned_content)),
            ("relationships", relationships.num_rows, len(cleaned_relationships)),
        )
    ])
    print_table("TỔNG HỢP VĂN BẢN", ("Chỉ tiêu", "Số văn bản"), [
        ("Đầu vào", f"{len(metadata_ids):,}"),
        ("Giữ lại", f"{len(kept_ids):,}"),
        ("Loại bỏ", f"{len(removed_ids):,}"),
    ])
    # Group actual title errors so the report omits errors that never occurred.
    title_reasons: dict[str, set[str]] = {}
    for row in metadata_rows:
        title = row.get("title")
        if row.get("id") is None or meaningful_title(title):
            continue
        if not isinstance(title, str) or not title.strip():
            label = "Tiêu đề bị thiếu hoặc để trống"
        else:
            normalized = unicodedata.normalize("NFKC", title).strip()
            if normalized.casefold() in {"null", "none", "nan", "n/a", "không có", "chưa có", "no number"}:
                label = f"Tiêu đề ghi '{normalized}'"
            else:
                label = "Tiêu đề chỉ có số hoặc ký hiệu, không có chữ"
        title_reasons.setdefault(label, set()).add(str(row["id"]))
    reasons = [
        ("Thiếu tình trạng hiệu lực", {str(row['id']) for row in metadata_rows
         if row.get('id') is not None and not nonempty(row.get('tinh_trang_hieu_luc'))}),
        *title_reasons.items(),
        ("Thiếu nội dung hoặc HTML không có chữ", metadata_ids - text_ids),
        ("HTML chứa ảnh (kể cả khi có chữ)", image_ids),
    ]
    print_table("LÝ DO LOẠI VĂN BẢN", ("Lý do", "Số văn bản"), [
        (label, f"{len(ids & removed_ids):,}") for label, ids in reasons
    ])
    print("Dữ liệu HTML được giữ nguyên; bỏ cột metadata: ngay_dang_cong_bao.")
    if args.dry_run:
        print("\nHoàn tất chạy thử. Không ghi hoặc thay đổi file Parquet.")
        return

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix="clean-vbpl-", dir=output_dir.parent))
    try:
        write(stage / "metadata.parquet", pa.Table.from_pylist(
            cleaned_metadata, schema=without_fields(metadata.schema, METADATA_FIELDS_TO_DROP)))
        write(stage / "content.parquet", pa.Table.from_pylist(cleaned_content, schema=content.schema))
        write(stage / "relationships.parquet", pa.Table.from_pylist(
            cleaned_relationships, schema=relationships.schema))
        for name in ("metadata", "content", "relationships"):
            os.replace(stage / f"{name}.parquet", output_dir / f"{name}.parquet")
    finally:
        shutil.rmtree(stage, ignore_errors=True)
    print(f"Đã ghi ba file Parquet đã làm sạch vào {output_dir}")


if __name__ == "__main__":
    main()
