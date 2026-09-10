"""Báo cáo số lượng giá trị rỗng của từng cột trong các bảng Parquet thô.

Lệnh chạy:

    .\\.venv\\Scripts\\python.exe .\\processing\\eda\\pre.py
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from html.parser import HTMLParser
from pathlib import Path
from typing import AbstractSet

import pyarrow.compute as pc
import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT_DIR = ROOT / "data" / "raw"
NON_VISIBLE_TEXT_TAGS = frozenset({"head", "script", "style", "template"})
# Chỉ có trong Parquet do crawler phiên bản cũ ghi ra. Crawler hiện tại không
# xuất các trường này vì VBPL gateway không cung cấp dữ liệu.
LEGACY_METADATA_FIELDS = frozenset({"nguon_thu_thap", "thong_tin_ap_dung"})


class VisibleTextExtractor(HTMLParser):
    """Thu thập text không nằm trong phần tử HTML không hiển thị."""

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


def has_visible_text(html_source: str) -> bool:
    extractor = VisibleTextExtractor()
    extractor.feed(html_source)
    extractor.close()
    return any(text.strip() for text in extractor.text_parts)


def report_nulls(
    path: Path,
    *,
    include_column_details: bool = True,
    excluded_columns: AbstractSet[str] = frozenset(),
) -> None:
    """In kích thước bảng và tùy chọn thống kê giá trị rỗng của một Parquet."""
    table = pq.read_table(path)
    selected_columns = [name for name in table.column_names if name not in excluded_columns]
    table = table.select(selected_columns)
    total_rows = table.num_rows

    print(f"\n{'=' * 72}\nFile: {path.name}")
    print(f"Rows: {total_rows:,}")
    print(f"Columns: {table.num_columns:,}\n")
    if not include_column_details:
        return

    print(f"{'Column':<32} {'Null count':>12} {'Total':>12} {'Null rate':>11}")
    print("-" * 71)

    for column_name in table.column_names:
        null_count = pc.sum(pc.is_null(table[column_name])).as_py() or 0
        null_rate = (null_count / total_rows * 100) if total_rows else 0
        print(f"{column_name:<32} {null_count:>12,} {total_rows:>12,} {null_rate:>10.2f}%")

    status_column = "tinh_trang_hieu_luc"
    if status_column in table.column_names:
        status_counts = Counter(
            value for value in table[status_column].to_pylist() if value is not None
        )
        print(f"\nUnique non-null values in '{status_column}': {len(status_counts):,}")
        for value, count in status_counts.most_common():
            print(f"  {value}: {count:,}")

    html_column = "content_html"
    if html_column in table.column_names:
        textless_html_ids = [
            str(document_id)
            for document_id, value in zip(
                table["id"].to_pylist(), table[html_column].to_pylist(), strict=True
            )
            if isinstance(value, str) and not has_visible_text(value)
        ]
        textless_html_count = len(textless_html_ids)
        textless_html_rate = (textless_html_count / total_rows * 100) if total_rows else 0
        print(
            f"\nHTML with no visible text content: "
            f"{textless_html_count:,} ({textless_html_rate:.2f}%)"
        )
        if textless_html_ids:
            print("Document IDs with no visible text content:")
            for document_id in textless_html_ids:
                print(f"  {document_id}")

def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=DEFAULT_INPUT_DIR,
        help="Thư mục chứa metadata.parquet, content.parquet và relationships.parquet.",
    )
    args = parser.parse_args()

    input_dir = args.input_dir.resolve()
    for filename in ("metadata.parquet", "content.parquet", "relationships.parquet"):
        path = input_dir / filename
        if not path.is_file():
            raise FileNotFoundError(f"Thiếu file Parquet cần thiết: {path}")
        report_nulls(
            path,
            include_column_details=filename != "relationships.parquet",
            excluded_columns=LEGACY_METADATA_FIELDS if filename == "metadata.parquet" else frozenset(),
        )


if __name__ == "__main__":
    main()
