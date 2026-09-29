"""Clean raw VBPL tables and exclude empty titles and image-bearing documents."""

from __future__ import annotations

import argparse
import os
import re
import shutil
import tempfile
import unicodedata
from html.parser import HTMLParser
from pathlib import Path

import pyarrow as pa

from clean_raw_documents import (
    DEFAULT_INPUT_DIR, METADATA_FIELDS_TO_DROP, has_visible_text,
    nonempty, read, without_fields, write,
)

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


def main() -> None:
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
    valid_content_ids = {
        str(row["id"]) for row in content_rows
        if row.get("id") is not None and has_visible_text(row.get("content_html"))
        and not contains_image(row.get("content_html"))
    }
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
    print(f"metadata: {len(metadata_rows):,} -> {len(cleaned_metadata):,}")
    print(f"content: {len(content_rows):,} -> {len(cleaned_content):,}")
    print(f"relationships: {relationships.num_rows:,} -> {len(cleaned_relationships):,}")
    print(f"Excluded document IDs: {len(metadata_ids - kept_ids):,}")
    print(f"Invalid titles: {sum(not meaningful_title(row.get('title')) for row in metadata_rows):,}")
    print(f"Image HTML: {sum(contains_image(row.get('content_html')) for row in content_rows):,}")
    if args.dry_run:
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
    print(f"Wrote three cleaned Parquet files to {output_dir}")


if __name__ == "__main__":
    main()
