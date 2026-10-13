"""Add same-document context to sparse chunks in an existing JSON chunk array."""

from __future__ import annotations

import argparse
import json
import os
import re
import tempfile
from pathlib import Path

import pyarrow.parquet as pq

from chunk_documents import make_chunk, normalize_text
MAX_CHARS = 4000


def too_short(content: str) -> bool:
    text = normalize_text(re.sub(r"<[^>]*>", " ", content))
    return len(text) < 80 or len(text.split()) < 12


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = ROOT / "data/processed/document_chunks_bounded.json"
DEFAULT_METADATA = ROOT / "data/cleaned/metadata.parquet"


def visible(content: str) -> str:
    return normalize_text(re.sub(r"<[^>]*>", " ", content))


def finalize(group: list[dict], titles: dict[str, str]) -> list[dict]:
    for index, chunk in enumerate(group):
        content = str(chunk["content_text"])
        if not too_short(content):
            continue
        if len(content) > MAX_CHARS - 500 and "<" in content:
            content = visible(content)
            chunk["content_text"] = content
        doc_id = str(chunk["doc_id"])
        context = [titles.get(doc_id, "")]
        for neighbor in sorted(range(len(group)), key=lambda position: abs(position - index)):
            if neighbor == index:
                continue
            context.append(visible(str(group[neighbor]["content_text"]))[:300])
            if len(" ".join(context).split()) >= 30:
                break
        prefix = normalize_text(" ".join(context)).strip()
        if prefix:
            available = MAX_CHARS - len(content) - 1
            prefix = prefix[:available].rsplit(" ", 1)[0] if len(prefix) > available else prefix
            chunk["content_text"] = prefix + "\n" + content
        if too_short(str(chunk["content_text"])):
            raise ValueError(f"Cannot add enough real context to {chunk['chunk_id']}: "
                             f"title={titles.get(doc_id, '')!r}, neighbors={len(group)}, "
                             f"content={str(chunk['content_text'])[:300]!r}")
        chunk["chunk_id"] = make_chunk(
            doc_id, index, chunk["chunk_type"], chunk["hierarchy_path"],
            str(chunk["content_text"]),
        )["chunk_id"]
    return group


def finalize_file(input_path: Path, metadata_path: Path) -> tuple[int, int]:
    titles = {
        str(row["id"]): str(row["title"] or "")
        for row in pq.read_table(metadata_path, columns=["id", "title"]).to_pylist()
    }
    output = input_path.resolve()
    fd, stage_name = tempfile.mkstemp(prefix="bounded-final-", suffix=".json", dir=output.parent)
    count = updated = 0
    try:
        with output.open(encoding="utf-8") as source, os.fdopen(fd, "w", encoding="utf-8", newline="\n") as target:
            target.write("[\n")
            first = True
            group: list[dict] = []
            current_id = None

            def write_group() -> None:
                nonlocal first, count, updated
                before = sum(too_short(str(chunk["content_text"])) for chunk in group)
                for chunk in finalize(group, titles):
                    if not first:
                        target.write(",\n")
                    json.dump(chunk, target, ensure_ascii=False, separators=(",", ":"))
                    first = False
                    count += 1
                updated += before

            for line in source:
                line = line.strip().rstrip(",")
                if line in {"", "[", "]"}:
                    continue
                row = json.loads(line)
                doc_id = row["doc_id"]
                if group and doc_id != current_id:
                    write_group()
                    group = []
                group.append(row)
                current_id = doc_id
            if group:
                write_group()
            target.write("\n]\n")
        os.replace(stage_name, output)
    finally:
        if os.path.exists(stage_name):
            os.unlink(stage_name)
    return count, updated


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--metadata", type=Path, default=DEFAULT_METADATA)
    args = parser.parse_args()
    count, updated = finalize_file(args.input, args.metadata)
    print(f"chunks={count:,} short_chunks_fixed={updated:,} output={args.input.resolve()}")


if __name__ == "__main__":
    main()
