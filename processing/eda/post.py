"""Báo cáo số lượng giá trị rỗng của từng cột trong Parquet đã làm sạch.

Lệnh chạy:

    .\\.venv\\Scripts\\python.exe .\\processing\\eda\\post.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

try:
    from .pre import report_nulls
except ImportError:
    from pre import report_nulls


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT_DIR = ROOT / "data" / "cleaned"


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=DEFAULT_INPUT_DIR,
        help="Thư mục chứa metadata, content và relationships Parquet đã làm sạch.",
    )
    args = parser.parse_args()

    input_dir = args.input_dir.resolve()
    for filename in ("metadata.parquet", "content.parquet", "relationships.parquet"):
        path = input_dir / filename
        if not path.is_file():
            raise FileNotFoundError(f"Thiếu file Parquet cần thiết: {path}")
        report_nulls(
            path,
            include_column_details=filename == "metadata.parquet",
            include_html_summary=filename == "content.parquet",
        )


if __name__ == "__main__":
    main()
