"""Backward-compatible CLI entry point for the VBPL 2026 crawler."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

from scrapy.crawler import CrawlerProcess
from scrapy import signals

from config import DEFAULT_CATALOG_ACTION
from parquet_store import merge, read_table
from vbpl_spider import Vbpl2026Spider

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "data" / "raw"


def main() -> None:
    # Windows consoles may default to cp1252; all CLI messages are Vietnamese.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="Thu thập và cập nhật tăng dần dữ liệu VBPL 2026.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--cutoff", default="2025-06-13", help="Ngày ban hành >= YYYY-MM-DD (mặc định: 2025-06-13)")
    parser.add_argument("--page-size", type=int, default=100)
    parser.add_argument("--max-pages", type=int, default=0, help="Giới hạn khi thử nghiệm; 0 là toàn bộ danh mục")
    parser.add_argument("--catalog-action-id", default=DEFAULT_CATALOG_ACTION)
    parser.add_argument("--restart", action="store_true", help="Xóa checkpoint/queue dang dở và crawl lại từ đầu")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    state_dir = args.output_dir.parent / "crawl_state"
    checkpoint_file = state_dir / "vbpl_checkpoint.jsonl"
    job_dir = state_dir / "vbpl_jobdir"
    if args.restart and state_dir.exists():
        shutil.rmtree(state_dir)
    state_dir.mkdir(parents=True, exist_ok=True)
    existing_ids = [str(row["id"]) for row in read_table(args.output_dir / "metadata.parquet", ["id"])]
    close_reason: dict[str, str] = {}
    process = CrawlerProcess({"LOG_LEVEL": "INFO", "JOBDIR": str(job_dir), "FEEDS": {
        # Supplying an encoding also makes Scrapy's JSON-lines exporter emit
        # Unicode characters directly instead of JSON \\uXXXX escapes.
        str(checkpoint_file): {
            "format": "jsonlines",
            "encoding": "utf-8",
            "overwrite": False,
        }}})
    crawler = process.create_crawler(Vbpl2026Spider)

    def record_close(spider, reason):
        close_reason.setdefault("reason", reason)

    crawler.signals.connect(record_close, signal=signals.spider_closed)
    process.crawl(crawler, cutoff=args.cutoff, existing_ids=",".join(existing_ids), page_size=args.page_size,
                  max_pages=args.max_pages, catalog_action_id=args.catalog_action_id, checkpoint_file=str(checkpoint_file))
    process.start()
    if close_reason.get("reason") != "finished":
        raise RuntimeError("Crawl chưa hoàn tất; checkpoint đã được giữ lại. Chạy lại cùng lệnh để tiếp tục.")
    try:
        print(json.dumps(merge(args.output_dir, checkpoint_file), ensure_ascii=False, indent=2))
    except Exception:
        print(f"Giữ checkpoint để tiếp tục: {checkpoint_file}")
        raise
    shutil.rmtree(state_dir)


if __name__ == "__main__":
    main()
