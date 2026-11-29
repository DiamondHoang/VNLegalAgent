"""Explore raw data and export reports without modifying the source tables.

Run from the project root: python processing/eda.py
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from datetime import date, datetime
from html.parser import HTMLParser
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
DATE_FIELDS = (
    "ngay_ban_hanh", "ngay_co_hieu_luc", "ngay_het_hieu_luc", "ngay_dang_cong_bao",
)


class HTMLInspector(HTMLParser):
    """Extract visible text and detect images, ignoring common hidden HTML elements."""

    HIDDEN = {"head", "script", "style", "template"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.hidden_depth = 0
        self.parts: list[str] = []
        self.has_image = False

    def handle_starttag(self, tag, attrs):
        if tag in self.HIDDEN:
            self.hidden_depth += 1
        if tag == "img" or (tag == "input" and dict(attrs).get("type", "").lower() == "image"):
            self.has_image = True

    def handle_endtag(self, tag):
        if tag in self.HIDDEN and self.hidden_depth:
            self.hidden_depth -= 1

    def handle_startendtag(self, tag, attrs):
        self.handle_starttag(tag, attrs)
        self.handle_endtag(tag)

    def handle_data(self, data):
        if not self.hidden_depth:
            self.parts.append(data)


def missing(value) -> bool:
    """Treat null, empty strings, and whitespace-only strings as missing values."""
    return value is None or (isinstance(value, str) and not value.strip())


def parse_date(value) -> date | None:
    if missing(value):
        return None
    text = str(value).strip()
    try:
        return datetime.strptime(text, "%d/%m/%Y").date()
    except ValueError:
        try:
            return datetime.fromisoformat(text.replace("Z", "+00:00")).date()
        except ValueError:
            return None


def summarize_lengths(values: list[int]) -> dict:
    """Summarize text lengths after removing HTML and normalizing whitespace."""
    if not values:
        return {"count": 0, "min": None, "median": None, "p95": None, "max": None}
    ordered = sorted(values)
    size = len(ordered)
    middle = size // 2
    median = ordered[middle] if size % 2 else (ordered[middle - 1] + ordered[middle]) / 2
    return {"count": size, "min": ordered[0], "median": median,
            "p95": ordered[max(0, (95 * size + 99) // 100 - 1)], "max": ordered[-1]}


def inspect(input_dir: Path, short_chars: int) -> tuple[dict, dict]:
    tables = {}
    required = {"metadata": {"id"}, "content": {"id", "content_html"},
                "relationships": {"doc_id", "other_doc_id", "relationship"}}
    for name, fields in required.items():
        table = pq.read_table(input_dir / f"{name}.parquet")
        absent = fields - set(table.column_names)
        if absent:
            raise ValueError(f"{name}.parquet thiếu cột: {', '.join(sorted(absent))}")
        tables[name] = table

    report = {"input_dir": str(input_dir), "short_text_threshold_chars": short_chars,
              "tables": {}, "notes": [
                  "Chỉ thống kê, không loại hoặc sửa dữ liệu nguồn.",
                  "Đích quan hệ ngoài metadata có thể hợp lệ do nằm ngoài phạm vi crawl.",
                  "Nhận biết chữ dựa trên HTML, không chạy CSS/JavaScript và không OCR ảnh.",
                  "Độ dài tính theo ký tự sau khi chuẩn hóa khoảng trắng; ngưỡng ngắn chỉ để xem lại.",
              ]}
    issues: dict[str, list] = {}

    def record(name: str, entries: list) -> int:
        issues[name] = entries
        return len(entries)

    for name, table in tables.items():
        columns = {}
        for field in table.column_names:
            values = table[field].to_pylist()
            nulls = sum(v is None for v in values)
            blanks = sum(isinstance(v, str) and not v.strip() for v in values)
            columns[field] = {"null": nulls, "blank": blanks, "missing": nulls + blanks,
                              "missing_rate_percent": round(100 * (nulls + blanks) / len(values), 2) if values else 0}
        report["tables"][name] = {"rows": table.num_rows, "columns": columns}

    meta, content, rels = (tables[name].to_pylist() for name in required)

    def ids(rows, field):
        return {str(row[field]) for row in rows if not missing(row[field])}

    meta_ids, content_ids = ids(meta, "id"), ids(content, "id")
    for name, rows in (("metadata", meta), ("content", content)):
        counts = Counter(str(row["id"]) for row in rows if not missing(row["id"]))
        duplicates = [{"id": key, "count": count} for key, count in sorted(counts.items()) if count > 1]
        report["tables"][name]["duplicate_id_groups"] = record(f"{name}_duplicate_ids", duplicates)
        report["tables"][name]["duplicate_extra_rows"] = sum(item["count"] - 1 for item in duplicates)

    edge_counts = Counter(tuple(row[field] for field in ("doc_id", "other_doc_id", "relationship")) for row in rels)
    duplicate_edges = [{"doc_id": key[0], "other_doc_id": key[1], "relationship": key[2], "count": count}
                       for key, count in edge_counts.items() if count > 1]
    report["tables"]["relationships"]["duplicate_edge_groups"] = record("duplicate_relationships", duplicate_edges)
    report["tables"]["relationships"]["duplicate_extra_rows"] = sum(row["count"] - 1 for row in duplicate_edges)
    report["joins"] = {
        "metadata_without_content": record("metadata_without_content", sorted(meta_ids - content_ids)),
        "content_without_metadata": record("content_without_metadata", sorted(content_ids - meta_ids)),
        "relationship_sources_without_metadata": record("relationship_sources_without_metadata", sorted(ids(rels, "doc_id") - meta_ids)),
        "relationship_targets_outside_metadata": record("relationship_targets_outside_metadata", sorted(ids(rels, "other_doc_id") - meta_ids)),
    }
    report["effect_status_counts"] = dict(Counter(str(row["tinh_trang_hieu_luc"])
        for row in meta if not missing(row.get("tinh_trang_hieu_luc"))))

    html_issues = {key: [] for key in ("missing_html", "html_without_text", "html_with_images",
                                    "image_only_html", "short_text", "html_parse_errors")}
    lengths = []
    for index, row in enumerate(content):
        entry = {"row": index + 1, "id": row["id"]}
        html = row["content_html"]
        if missing(html):
            html_issues["missing_html"].append(entry)
            continue
        parser = HTMLInspector()
        try:
            parser.feed(str(html))
            parser.close()
        except Exception as exc:
            html_issues["html_parse_errors"].append({**entry, "error": str(exc)})
            continue
        length = len(" ".join(" ".join(parser.parts).split()))
        lengths.append(length)
        if parser.has_image:
            html_issues["html_with_images"].append(entry)
        if length == 0:
            html_issues["html_without_text"].append(entry)
            if parser.has_image:
                html_issues["image_only_html"].append(entry)
        elif length < short_chars:
            html_issues["short_text"].append({**entry, "text_chars": length})
    report["html"] = {key: record(key, entries) for key, entries in html_issues.items()}
    report["html"]["text_length_chars"] = summarize_lengths(lengths)

    invalid_dates, reversed_dates = [], []
    for index, row in enumerate(meta):
        parsed = {}
        for field in DATE_FIELDS:
            value = row.get(field)
            parsed[field] = parse_date(value)
            if not missing(value) and parsed[field] is None:
                invalid_dates.append({"row": index + 1, "id": row["id"], "field": field, "value": value})
        start, end = parsed["ngay_co_hieu_luc"], parsed["ngay_het_hieu_luc"]
        if start and end and end < start:
            reversed_dates.append({"row": index + 1, "id": row["id"],
                                   "ngay_co_hieu_luc": row["ngay_co_hieu_luc"],
                                   "ngay_het_hieu_luc": row["ngay_het_hieu_luc"]})
    report["dates"] = {"invalid_values": record("invalid_dates", invalid_dates),
                       "expiry_before_effective": record("expiry_before_effective", reversed_dates)}

        # Record the location and ID of each missing field for source inspection.
    missing_fields = []
    for name, table in tables.items():
        key = "doc_id" if name == "relationships" else "id"
        for index, row in enumerate(table.to_pylist()):
            fields = [field for field, value in row.items() if missing(value)]
            if fields:
                missing_fields.append({"table": name, "row": index + 1, "id": row[key], "fields": fields})
    record("missing_fields", missing_fields)
    return report, issues


def print_table(title: str, headers: tuple[str, ...], rows: list[tuple], numeric: tuple[int, ...] = ()) -> None:
    """Print a column-aligned table using only the standard library."""
    import unicodedata

        # Normalize Vietnamese diacritics for consistent column-width calculations.
    cells = [tuple(unicodedata.normalize("NFC", str(value)) for value in row) for row in rows]
    widths = [max(len(header), *(len(row[i]) for row in cells)) if cells else len(header)
              for i, header in enumerate(headers)]
    border = "+" + "+".join("-" * (width + 2) for width in widths) + "+"

    def line(row):
        return "| " + " | ".join(value.rjust(widths[i]) if i in numeric else value.ljust(widths[i])
                                  for i, value in enumerate(row)) + " |"

    print(f"\n{title}\n{border}\n{line(headers)}\n{border}")
    for row in cells:
        print(line(row))
    print(border)


def print_report(report: dict, issues: dict) -> None:
    """Display results as tables with Vietnamese labels."""
    print_table("TỔNG QUAN", ("Bảng", "Số dòng", "Số cột"), [
        (name, f"{table['rows']:,}", len(table["columns"]))
        for name, table in report["tables"].items()
    ], numeric=(1, 2))
    for name, table in report["tables"].items():
        print_table(f"DỮ LIỆU THIẾU — {name}", ("Field", "Null", "Tỷ lệ null"), [
            (field, f"{stats['null']:,}",
             f"{100 * stats['null'] / table['rows'] if table['rows'] else 0:.2f}%")
            for field, stats in table["columns"].items()
        ], numeric=(1, 2))
    labels = {
        "metadata_duplicate_ids": "ID metadata trùng (nhóm)",
        "content_duplicate_ids": "ID content trùng (nhóm)",
        "duplicate_relationships": "Quan hệ trùng (nhóm)",
        "metadata_without_content": "ID metadata thiếu content",
        "content_without_metadata": "ID content thiếu metadata",
        "relationship_sources_without_metadata": "ID nguồn quan hệ thiếu metadata",
        "relationship_targets_outside_metadata": "ID đích ngoài metadata (có thể hợp lệ)",
        "missing_html": "Dòng thiếu HTML",
        "html_without_text": "HTML không có chữ",
        "html_with_images": "HTML có ảnh",
        "image_only_html": "HTML có ảnh nhưng không có chữ",
        "short_text": f"Nội dung ngắn (< {report['short_text_threshold_chars']} ký tự)",
        "html_parse_errors": "Lỗi đọc HTML",
        "invalid_dates": "Giá trị ngày không đọc được",
        "expiry_before_effective": "Dòng có ngày hết hiệu lực trước ngày hiệu lực",
        "missing_fields": "Dòng có ít nhất một field thiếu (cả 3 bảng)",
    }
    print_table("KIỂM TRA CHẤT LƯỢNG", ("Chỉ tiêu", "Số lượng"), [
        (labels[name], f"{len(issues[name]):,}")
        for name in ("html_without_text", "html_with_images", "image_only_html", "short_text")
    ], numeric=(1,))
    print_table("TÌNH TRẠNG HIỆU LỰC", ("Trạng thái", "Số dòng"), [
        (status, f"{count:,}") for status, count in sorted(report["effect_status_counts"].items(), key=lambda item: -item[1])
    ], numeric=(1,))

def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=ROOT / "data/raw", help="Thư mục chứa ba bảng Parquet.")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data/eda", help="Thư mục lưu báo cáo JSON.")
    parser.add_argument("--short-chars", type=int, default=100, help="Ngưỡng số ký tự để đánh dấu nội dung ngắn.")
    args = parser.parse_args()
    if args.short_chars < 1:
        parser.error("--short-chars phải lớn hơn 0")
    report, issues = inspect(args.input_dir.resolve(), args.short_chars)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for filename, payload in (("report.json", report), ("issues.json", issues)):
        (args.output_dir / filename).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print_report(report, issues)
    print(f"\nBáo cáo: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
