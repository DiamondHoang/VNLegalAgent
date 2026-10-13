"""Keep legal hierarchy units intact and bound content outside the hierarchy.

Run: python processing/chunk_documents_complete.py
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq
from lxml import etree, html

from chunk_documents import (
    DEFAULT_CONTENT, DEFAULT_METADATA, ROOT, chunk_document, make_chunk,
    normalize_text, sanitize_tree,
)

DEFAULT_OUTPUT = ROOT / "data" / "processed" / "document_chunks.json"
MIN_CHARS = 80
MIN_WORDS = 12
MAX_CHARS = 2000
MAX_WORDS = 350


def plain_text(source: str) -> str:
    try:
        root = html.document_fromstring(source)
        sanitize_tree(root)
        body = root.find("body")
        return normalize_text(" ".join((body if body is not None else root).itertext()))
    except (etree.ParserError, ValueError):
        return normalize_text(re.sub(r"<[^>]*>", " ", source))


def too_short(content: str) -> bool:
    text = normalize_text(re.sub(r"<[^>]*>", " ", content))
    return len(text) < MIN_CHARS or len(text.split()) < MIN_WORDS


def split_text(content: str, limit: int = MAX_CHARS) -> list[str]:
    """Split at paragraph, sentence, then word boundaries without losing text."""
    if len(content) <= limit:
        return [content]
    parts: list[str] = []
    remaining = content.strip()
    while len(remaining) > limit:
        cuts = [remaining.rfind(mark, 0, limit + 1) for mark in ("\n", ". ", "; ", ", ", " ")]
        cut = next((position + 1 for position in cuts if position >= limit // 2), limit)
        if len(remaining) - cut < MIN_CHARS and len(remaining) <= limit + MIN_CHARS:
            cut = max(limit // 2, len(remaining) // 2)
        parts.append(remaining[:cut].strip())
        remaining = remaining[cut:].strip()
    if remaining:
        parts.append(remaining)
    return parts


def split_table(content: str, limit: int = MAX_CHARS) -> list[str]:
    """Group table rows with repeated headers; split oversized cells as text."""
    try:
        table = html.fragment_fromstring(content)
    except (etree.ParserError, ValueError):
        return split_text(plain_text(content), limit)
    if table.tag.lower() != "table":
        return split_text(plain_text(content), limit)
    rows = table.xpath(".//tr")
    if not rows:
        return split_text(plain_text(content), limit)
    header = [row for row in rows if row.xpath("./th")][:1]
    data_rows = [row for row in rows if row not in header and normalize_text(" ".join(row.itertext()))]

    def render(group: list[etree._Element]) -> str:
        clone = etree.Element("table")
        for row in [*header, *group]:
            clean_row = etree.SubElement(clone, "tr")
            for cell_index, cell in enumerate(row.xpath("./th|./td")):
                cell_text = normalize_text(" ".join(cell.itertext()))
                if not cell_text:
                    continue
                attrs = {name: value for name, value in cell.attrib.items()
                         if name in {"colspan", "rowspan"}}
                attrs["data-col"] = cell.get("data-col", str(cell_index))
                clean_cell = etree.SubElement(clean_row, cell.tag, attrib=attrs)
                clean_cell.text = cell_text
        return html.tostring(clone, encoding="unicode", method="html")

    result: list[str] = []
    group: list[etree._Element] = []
    for row in data_rows:
        candidate = render([*group, row])
        if len(candidate) <= limit:
            group.append(row)
            continue
        if group:
            result.append(render(group))
            group = []
        if len(render([row])) <= limit:
            group.append(row)
            continue
        # A single source row can be enormous. Preserve its text and column
        # structure in individually valid table fragments.
        cells = row.xpath("./th|./td")
        cell_texts = [normalize_text(" ".join(cell.itertext())) for cell in cells]
        for cell_index, cell_text in enumerate(cell_texts):
            if not cell_text:
                continue
            overhead = len(render([row])) - sum(len(value) for value in cell_texts)
            cell_limit = max(100, limit - max(overhead, 0) - 100)
            for piece in split_text(cell_text, cell_limit):
                fragment = etree.Element("tr", attrib=row.attrib)
                for index, cell in enumerate(cells):
                    if index != cell_index:
                        continue
                    new_cell = etree.SubElement(fragment, cell.tag,
                                                attrib={name: value for name, value in cell.attrib.items()
                                                        if name in {"colspan", "rowspan"}})
                    new_cell.attrib["data-col"] = str(index)
                    new_cell.text = piece
                rendered = render([fragment])
                if len(rendered) <= limit:
                    result.append(rendered)
                else:
                    result.extend(split_text(piece, limit))
    if group:
        result.append(render(group))
    return result or split_text(plain_text(content), limit)


def split_by_words(content: str) -> list[str]:
    words = list(re.finditer(r"\S+", content))
    if len(words) <= MAX_WORDS:
        return [content]
    parts = []
    for start in range(0, len(words), MAX_WORDS):
        first = words[start].start()
        last = words[min(start + MAX_WORDS, len(words)) - 1].end()
        parts.append(content[first:last])
    return parts


def split_oversized(chunks: list[dict[str, object]], doc_id: str) -> list[dict[str, object]]:
    result: list[dict[str, object]] = []
    for chunk in chunks:
        content = str(chunk["content_text"])
        if chunk["hierarchy_path"]:
            # A legal provision keeps its complete path and text in one chunk.
            result.append(chunk.copy())
            continue
        if len(content) <= MAX_CHARS:
            pieces = [content]
        elif content.lstrip().lower().startswith("<table"):
            pieces = split_table(content)
        else:
            pieces = split_text(content)
        for piece in pieces:
            bounded = ([piece] if len(piece) <= MAX_CHARS
                       else split_text(plain_text(piece), MAX_CHARS))
            for part in bounded:
                for word_bounded in split_by_words(part):
                    item = chunk.copy()
                    item["content_text"] = word_bounded
                    result.append(item)
    compacted: list[dict[str, object]] = []
    for item in result:
        content = str(item["content_text"])
        if (too_short(content) and not item["hierarchy_path"] and compacted
                and not compacted[-1]["hierarchy_path"]
                and len(str(compacted[-1]["content_text"])) + len(content) + 1 <= MAX_CHARS):
            combined = str(compacted[-1]["content_text"]) + "\n" + content
            if len(combined.split()) <= MAX_WORDS:
                compacted[-1]["content_text"] = combined
            else:
                compacted.append(item)
        else:
            compacted.append(item)
    result = compacted
    for index, chunk in enumerate(result):
        chunk["chunk_id"] = make_chunk(
            doc_id, index, chunk["chunk_type"], chunk["hierarchy_path"],
            str(chunk["content_text"]),
        )["chunk_id"]
    return result


def complete_chunks(doc_id: str, source: str, metadata: dict,
                    audit: Counter[tuple[str, str]]) -> list[dict[str, object]]:
    chunks = chunk_document(doc_id, source, str(metadata.get("loai_van_ban") or ""), audit)
    if not chunks:
        text = plain_text(source)
        title = normalize_text(str(metadata.get("title") or ""))
        content = text if text else title
        if not content:
            raise ValueError(f"Document {doc_id} has neither visible content nor title")
        chunks = [make_chunk(doc_id, 0, None, {}, content)]

    # Never move text between hierarchy paths: a short clause or point still
    # represents its own legal unit. Only unstructured material is bounded.
    return split_oversized(chunks, doc_id)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--content", type=Path, default=DEFAULT_CONTENT)
    parser.add_argument("--metadata", type=Path, default=DEFAULT_METADATA)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()

    metadata = {
        str(row["id"]): row for row in pq.read_table(
            args.metadata, columns=["id", "title", "loai_van_ban"]
        ).to_pylist()
    }
    rows = pq.read_table(args.content, columns=["id", "content_html"]).to_pylist()
    if args.limit is not None:
        rows = rows[:args.limit]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    audit: Counter[tuple[str, str]] = Counter()
    count = short_count = max_chars = 0
    with args.output.open("w", encoding="utf-8", newline="\n") as stream:
        stream.write("[\n")
        first = True
        for row in rows:
            doc_id = str(row["id"])
            chunks = complete_chunks(doc_id, row["content_html"] or "", metadata.get(doc_id, {}), audit)
            for chunk in chunks:
                if not first:
                    stream.write(",\n")
                json.dump(chunk, stream, ensure_ascii=False, separators=(",", ":"))
                first = False
                count += 1
                short_count += too_short(str(chunk["content_text"]))
                max_chars = max(max_chars, len(str(chunk["content_text"])))
        stream.write("\n]\n")
    # Do not add text from neighboring hierarchy units to short chunks.
    print(f"documents={len(rows):,} chunks={count:,} max_chars={max_chars:,}")
    print(f"output={args.output.resolve()}")


if __name__ == "__main__":
    main()
