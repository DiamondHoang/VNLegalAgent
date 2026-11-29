"""Thời gian xử lý trung bình mỗi câu (giây), từ `duration_ms` trong `final.json` (không gọi LLM).

Chạy:  .venv/Scripts/python.exe backend/scripts/experiments/latency.py <run_dir> [<run_dir> ...]
Kết quả: results/grading/latency/summary.md.

`duration_ms` là thời gian thực của một câu từ lúc bắt đầu đến lúc có kết quả, gồm cả thời gian chờ bộ giới hạn tốc độ NVIDIA và các lần thử lại.
Mọi câu nằm trong thống kê (kể cả failed/error). Các run chạy song song (E2E_CONCURRENCY) nên con số phản ánh thời gian
chờ trong điều kiện chạy thật, không phải thời gian của một câu chạy một mình.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from statistics import mean, median

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

REPO = Path(__file__).resolve().parents[3]
OUT = REPO / "results" / "grading" / "latency"


def label(run_dir: Path) -> str:
    return "__".join(run_dir.resolve().relative_to(REPO / "results").parts)


def percentile(xs: list[float], q: float) -> float:
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("run_dirs", nargs="+")
    a = p.parse_args()
    lines = [
        "| Hệ thống | n | Trung bình (giây/câu) | Trung vị | P95 | Nhỏ nhất | Lớn nhất |",
        "|---|---|---|---|---|---|---|",
    ]
    for rd in a.run_dirs:
        run = (REPO / rd) if not Path(rd).is_absolute() else Path(rd)
        secs = [
            json.loads(f.read_text(encoding="utf-8"))["duration_ms"] / 1000
            for f in sorted(run.glob("*/final.json"))
        ]
        lines.append(
            f"| {label(run)} | {len(secs)} | {mean(secs):.1f} | {median(secs):.1f} | {percentile(secs, 0.95):.1f} | {min(secs):.1f} | {max(secs):.1f} |"
        )
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
