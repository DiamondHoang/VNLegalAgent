"""Export a selected Parquet file as a UTF-8 JSON array.

Example commands:

    # Export metadata for loading into PostgreSQL.
    .\\.venv\\Scripts\\python.exe .\\processing\\export_parquet_json.py

    # Automatically select the source file and output JSON filename.
    .\\.venv\\Scripts\\python.exe .\\processing\\export_parquet_json.py --input .\\data\\cleaned\\relationships.parquet --output .\\data\\export\\relationships.json

    # Export only the specified columns.
    .\\.venv\\Scripts\\python.exe .\\processing\\export_parquet_json.py --columns id title loai_van_ban
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date, datetime
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = ROOT / "data" / "cleaned" / "metadata.parquet"
DEFAULT_OUTPUT = ROOT / "data" / "export" / "metadata.json"
POSTGRES_DATE_COLUMNS = frozenset({"ngay_ban_hanh", "ngay_co_hieu_luc", "ngay_het_hieu_luc"})


def postgres_date(value: object) -> str | None:
    if value is None or not str(value).strip():
        return None
    text = str(value).strip()
    for pattern in ("%d/%m/%Y", "%Y-%m-%d"):
        try:
            return datetime.strptime(text, pattern).date().isoformat()
        except ValueError:
            pass
    raise ValueError(f"Định dạng ngày không hỗ trợ: {text!r}")


def json_default(value: Any) -> str:
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    raise TypeError(f"Không thể chuyển kiểu {type(value).__name__} sang JSON")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="File .parquet nguồn.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="File .json đầu ra.")
    parser.add_argument(
        "--columns", nargs="+", help="Tên các cột cần xuất; mặc định xuất tất cả cột.",
    )
    parser.add_argument(
        "--preserve-date-text", action="store_true",
        help="Không chuyển các cột ngày DD/MM/YYYY sang YYYY-MM-DD.",
    )
    args = parser.parse_args()
    if args.input.suffix.lower() != ".parquet":
        parser.error("--input phải là file có đuôi .parquet")
    if args.output.suffix.lower() != ".json":
        parser.error("--output phải là file có đuôi .json")

    table = pq.read_table(args.input, columns=args.columns)
    columns = table.column_names
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="\n") as stream:
        stream.write("[")
        for index, source in enumerate(table.to_pylist()):
            if index:
                stream.write(",")
            row = {
                name: postgres_date(value)
                if not args.preserve_date_text and name in POSTGRES_DATE_COLUMNS
                else value
                for name, value in source.items()
            }
            json.dump(row, stream, ensure_ascii=False, separators=(",", ":"), default=json_default)
        stream.write("]\n")
    print(f"rows={table.num_rows:,}")
    print(f"columns={len(columns):,}")
    print(f"output={args.output.resolve()}")


if __name__ == "__main__":
    main()
