"""Complete legal-document chunking in one standalone script.

Run: python processing/chunk_documents.py
Sample: python processing/chunk_documents.py --limit 10 --output data/processed/sample_chunks.json

Reads cleaned content/metadata Parquet and writes a UTF-8 JSON array.
Only unstructured chunks are bounded to 2,000 characters and 350 words.
Legal hierarchy units remain intact even when longer; short legal units
never borrow neighboring content. Tables use sanitized HTML where feasible.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import re
import sys
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import pyarrow.parquet as pq
from lxml import etree, html


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONTENT = ROOT / "data" / "cleaned" / "content.parquet"
DEFAULT_METADATA = ROOT / "data" / "cleaned" / "metadata.parquet"
DEFAULT_OUTPUT = ROOT / "data" / "processed" / "document_chunks.json"

HIERARCHY_LEVELS = ("chương", "mục", "tiểu_mục", "điều", "khoản", "điểm")
LEVEL_INDEX = {name: index for index, name in enumerate(HIERARCHY_LEVELS)}
CLASS_LEVELS = {
    "prov-chapter": "chương",
    "prov-section": "mục",
    "prov-subsection": "tiểu_mục",
    "prov-article": "điều",
    "prov-clause": "khoản",
    "prov-item": "điểm",
}
DOCUMENT_TYPE = re.compile(
    r"^(?:BỘ\s+LUẬT|LUẬT|PHÁP\s+LỆNH|NGHỊ\s+ĐỊNH|NGHỊ\s+QUYẾT"
    r"(?:\s+LIÊN\s+TỊCH)?|QUYẾT\s+ĐỊNH|THÔNG\s+TƯ(?:\s+LIÊN\s+TỊCH)?|"
    r"VĂN\s+BẢN\s+HỢP\s+NHẤT|QUY\s+ĐỊNH)(?:\s+SỐ\b.*)?$",
    re.I,
)
PREAMBLE_START = re.compile(
    r"^(?:CĂN\s+CỨ\b|XÉT\b|THEO\s+ĐỀ\s+NGHỊ\b|"
    r"QUỐC\s+HỘI\s+(?:BAN\s+HÀNH|QUYẾT\s+NGHỊ)\b|"
    r"ỦY\s+BAN\s+THƯỜNG\s+VỤ\s+QUỐC\s+HỘI\s+(?:BAN\s+HÀNH|QUYẾT\s+NGHỊ)\b|"
    r"THỦ\s+TƯỚNG\s+CHÍNH\s+PHỦ\s+BAN\s+HÀNH\b|"
    r"CHÍNH\s+PHỦ\s+BAN\s+HÀNH\b|QUYẾT\s+NGHỊ\s*:)",
    re.I,
)
APPENDIX = re.compile(r"^(?:PHỤ\s+LỤC(?:\s|$)|MẪU\s+(?:SỐ\s+)?[\w./-]+(?:\s|$))", re.I)
IMAGE_URL = re.compile(r"(?:^data:image/|\.(?:avif|bmp|emf|gif|jpe?g|png|svg|tiff?|webp|wmf)(?:[?#]|$))", re.I)
BLOCK_TAGS = frozenset({"p", "h1", "h2", "h3", "h4", "h5", "h6", "li", "pre", "blockquote", "address", "caption"})
IGNORED_TAGS = frozenset({"head", "script", "style", "template", "noscript"})


@dataclass
class Block:
    kind: str
    content: str
    classes: frozenset[str] = frozenset()
    centered: bool = False


def normalize_text(value: str) -> str:
    value = unicodedata.normalize("NFC", value).replace("\xa0", " ")
    return re.sub(r"\s+", " ", value).strip()


def visible_text(element: etree._Element) -> str:
    return normalize_text(" ".join(element.itertext()))


def sanitize_tree(root: etree._Element) -> None:
    for bad in root.xpath(".//script|.//style|.//template|.//noscript|.//img|.//picture|.//source"):
        bad.drop_tree()
    for anchor in list(root.xpath(".//a")):
        href = anchor.get("href", "")
        if IMAGE_URL.search(href) and not visible_text(anchor):
            anchor.drop_tree()


def table_html(element: etree._Element) -> str:
    clone = copy.deepcopy(element)
    sanitize_tree(clone)
    return html.tostring(clone, encoding="unicode", method="html").strip()


def iter_blocks(source: str) -> Iterator[Block]:
    try:
        document = html.document_fromstring(source)
    except (etree.ParserError, ValueError):
        return
    sanitize_tree(document)
    body = document.find("body")
    root = body if body is not None else document

    def walk(element: etree._Element) -> Iterator[Block]:
        if not isinstance(element.tag, str):
            return
        tag = element.tag.lower()
        if tag in IGNORED_TAGS:
            return
        if tag == "table":
            serialized = table_html(element)
            if visible_text(element):
                yield Block("table", serialized, frozenset((element.get("class") or "").split()))
            return
        if tag in BLOCK_TAGS:
            text = visible_text(element)
            style = (element.get("style") or "").casefold().replace(" ", "")
            centered = "text-align:center" in style or tag in {"h1", "h2"}
            if text:
                yield Block(
                    "text", text,
                    frozenset((element.get("class") or "").split()),
                    centered,
                )
            elif tag == "p":
                yield Block("blank", "")
            return
        own_text = normalize_text(element.text or "")
        if own_text:
            yield Block("text", own_text, frozenset((element.get("class") or "").split()))
        for child in element:
            yield from walk(child)
            tail = normalize_text(child.tail or "")
            if tail:
                yield Block("text", tail)

    yield from walk(root)


def text_level(text: str, current: dict[str, dict[str, str]]) -> tuple[str | None, str | None]:
    value = normalize_text(text).casefold()
    tests = (
        ("tiểu_mục", r"^tiểu\s+mục\s+((?:\d+(?:\.\d+)*)|[ivxlcdm]+)\b"),
        ("chương", r"^chương\s+((?:\d+(?:\.\d+)*)|[ivxlcdm]+)\b"),
        ("mục", r"^mục\s+((?:\d+(?:\.\d+)*)|[ivxlcdm]+)\b"),
        ("điều", r"^điều\s+(\d+[a-zđ]?)\b"),
    )
    for level, pattern in tests:
        match = re.search(pattern, value, re.I)
        if match:
            return level, match.group(1)
    if "điều" in current:
        match = re.search(r"^(\d+[a-zđ]?)[.)]\s+", value, re.I)
        if match:
            return "khoản", match.group(1)
        match = re.search(r"^([a-zđ])[.)]\s+", value, re.I)
        if match:
            return "điểm", match.group(1)
    return None, None


def class_level(classes: frozenset[str]) -> str | None:
    return next((level for name, level in CLASS_LEVELS.items() if name in classes), None)


def after_heading_label(text: str, level: str, number: str) -> str:
    patterns = {
        "chương": rf"^chương\s+{re.escape(number)}\s*[.:-]?\s*",
        "mục": rf"^mục\s+{re.escape(number)}\s*[.:-]?\s*",
        "tiểu_mục": rf"^tiểu\s+mục\s+{re.escape(number)}\s*[.:-]?\s*",
        "điều": rf"^điều\s+{re.escape(number)}\s*[.:-]?\s*",
        "khoản": rf"^{re.escape(number)}[.)]\s*",
        "điểm": rf"^{re.escape(number)}[.)]\s*",
    }
    return re.sub(patterns[level], "", text, count=1, flags=re.I).strip()


def title_from_heading(text: str, level: str, number: str) -> str:
    if level in {"khoản", "điểm"}:
        return ""
    return after_heading_label(text, level, number)


def hierarchy_json(current: dict[str, dict[str, str]]) -> dict[str, object]:
    nested: dict[str, object] = {}
    cursor = nested
    present = [level for level in HIERARCHY_LEVELS if level in current]
    for index, level in enumerate(present):
        node = dict(current[level])
        cursor[level] = node
        if index < len(present) - 1:
            cursor = node
    return nested


def start_index(blocks: list[Block], document_type: str) -> int:
    """Return the first content block after the document title block."""
    expected = normalize_text(document_type).casefold()
    title_index: int | None = None
    for index, block in enumerate(blocks[:150]):
        if block.kind != "text":
            continue
        folded = normalize_text(block.content).casefold()
        if DOCUMENT_TYPE.match(block.content) or folded == expected:
            title_index = index
            break

    if title_index is not None:
        saw_title_continuation = False
        for index in range(title_index + 1, len(blocks)):
            block = blocks[index]
            if block.kind == "blank":
                if saw_title_continuation:
                    following = index + 1
                    while following < len(blocks) and blocks[following].kind == "blank":
                        following += 1
                    return following
                continue
            if block.kind == "table":
                return index
            text = block.content
            if text_level(text, {})[0] or APPENDIX.match(text) or PREAMBLE_START.match(text):
                return index
            if re.fullmatch(r"[-–—_=.*\s]{3,}", text):
                following = index + 1
                while following < len(blocks) and blocks[following].kind == "blank":
                    following += 1
                return following
            # Centered subtitle lines and the attachment citation belong to the
            # title block, irrespective of their wording.
            if block.centered or re.match(r"^\(\s*Ban\s+hành\s+kèm\s+theo\b", text, re.I):
                saw_title_continuation = True
                continue
            # A standalone document-type heading is normally followed by at
            # least one subtitle/name block, even when the source omitted its
            # centering style.
            if not saw_title_continuation:
                saw_title_continuation = True
                continue
            # Without an explicit separator, retain the first non-title-looking
            # line instead of searching ahead for a particular phrase.
            return index

    # Sources without an identifiable title start at their first legal-content
    # marker. This is a fallback, not a definition of where preamble begins.
    for index, block in enumerate(blocks):
        if block.kind != "text":
            continue
        if PREAMBLE_START.match(block.content):
            return index
        if text_level(block.content, {})[0] or APPENDIX.match(block.content):
            return index
    return 0


def make_chunk(doc_id: str, index: int, chunk_type: str | None,
               hierarchy: dict[str, object], content: str) -> dict[str, object]:
    digest = hashlib.sha1(f"{doc_id}\0{index}\0{content}".encode("utf-8")).hexdigest()[:12]
    return {
        "chunk_id": f"{doc_id}_{index:06d}_{digest}",
        "doc_id": doc_id,
        "chunk_type": chunk_type,
        "hierarchy_path": hierarchy,
        "content_text": content,
    }


def chunk_document(doc_id: str, source: str, document_type: str,
                   audit: Counter[tuple[str, str]]) -> list[dict[str, object]]:
    blocks = list(iter_blocks(source))
    blocks = blocks[start_index(blocks, document_type):]
    chunks: list[dict[str, object]] = []
    current: dict[str, dict[str, str]] = {}
    buffer: list[str] = []
    buffer_type: str | None = None
    buffer_hierarchy: dict[str, object] = {}
    in_appendix = False

    def flush() -> None:
        nonlocal buffer
        content = "\n".join(part for part in buffer if part).strip()
        if content:
            chunks.append(make_chunk(
                doc_id, len(chunks), buffer_type, buffer_hierarchy, content,
            ))
        buffer = []

    for block in blocks:
        if block.kind == "blank":
            continue
        if block.kind == "table":
            flush()
            chunks.append(make_chunk(doc_id, len(chunks), None, {}, block.content))
            continue
        text = block.content
        if APPENDIX.match(text):
            flush()
            current.clear()
            in_appendix = True
            buffer_type = None
            buffer_hierarchy = {}
            buffer = [text]
            continue
        if in_appendix:
            buffer.append(text)
            continue

        detected, number = text_level(text, current)
        styled = class_level(block.classes)
        if styled:
            audit[(styled, detected or "không_rõ")] += 1
        if detected and number:
            flush()
            if detected in {"chương", "mục", "tiểu_mục"}:
                number = number.upper()
            depth = LEVEL_INDEX[detected]
            for old_level in HIERARCHY_LEVELS[depth:]:
                current.pop(old_level, None)
            label_names = {
                "chương": "Chương", "mục": "Mục", "tiểu_mục": "Tiểu mục",
                "điều": "Điều", "khoản": "Khoản", "điểm": "Điểm",
            }
            node = {"nhãn": f"{label_names[detected]} {number}"}
            title = title_from_heading(text, detected, number)
            if title:
                node["tiêu_đề"] = title
            current[detected] = node
            buffer_type = detected
            buffer_hierarchy = hierarchy_json(current)
            inline_content = (
                after_heading_label(text, detected, number)
                if detected in {"khoản", "điểm"} else ""
            )
            buffer = [inline_content] if inline_content else []
        else:
            letters = [char for char in text if char.isalpha()]
            mostly_upper = bool(letters) and sum(char.isupper() for char in letters) / len(letters) >= 0.8
            if (
                buffer_type in {"chương", "mục", "tiểu_mục"}
                and not buffer
                and "tiêu_đề" not in current.get(buffer_type, {})
                and len(text) <= 500
                and (block.centered or mostly_upper)
            ):
                current[buffer_type]["tiêu_đề"] = text
                buffer_hierarchy = hierarchy_json(current)
                continue
            buffer.append(text)
    flush()
    # Re-number after table/buffer interleaving and regenerate stable IDs.
    for index, chunk in enumerate(chunks):
        chunk["chunk_id"] = make_chunk(doc_id, index, chunk["chunk_type"], chunk["hierarchy_path"], chunk["content_text"])["chunk_id"]  # type: ignore[arg-type]
    return chunks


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


def fits(content: str, limit: int = MAX_CHARS) -> bool:
    return len(content) <= limit and len(content.split()) <= MAX_WORDS


def bounded_text(content: str, limit: int = MAX_CHARS) -> list[str]:
    return [part for piece in split_text(content, limit)
            for part in split_by_words(piece) if part.strip()]


def split_table(content: str, limit: int = MAX_CHARS) -> list[str]:
    """Bound serialized HTML, never split a tag or encoded entity."""
    try:
        table = html.fragment_fromstring(content)
    except (etree.ParserError, ValueError):
        return bounded_text(plain_text(content), limit)
    if table.tag.lower() != "table":
        return bounded_text(plain_text(content), limit)
    rows = table.xpath(".//tr")
    header = [row for row in rows if row.xpath("./th")][:1]
    data_rows = [row for row in rows if row not in header and visible_text(row)]

    def render(group: list[etree._Element]) -> str:
        clone = etree.Element("table")
        for row in [*header, *group]:
            clean_row = etree.SubElement(clone, "tr")
            for index, cell in enumerate(row.xpath("./th|./td")):
                attrs = {key: value for key, value in cell.attrib.items()
                         if key in {"colspan", "rowspan", "data-col"}}
                attrs.setdefault("data-col", str(index))
                clean_cell = etree.SubElement(clean_row, cell.tag, attrib=attrs)
                clean_cell.text = visible_text(cell)
        return html.tostring(clone, encoding="unicode", method="html")

    if not data_rows or not fits(render([]), limit):
        return bounded_text(plain_text(content), limit)
    result: list[str] = []
    group: list[etree._Element] = []
    for row in data_rows:
        if fits(render([*group, row]), limit):
            group.append(row)
            continue
        if group:
            result.append(render(group))
            group = []
        if fits(render([row]), limit):
            group.append(row)
            continue
        for index, cell in enumerate(row.xpath("./th|./td")):
            text = visible_text(cell)
            if not text:
                continue
            fragment = etree.Element("tr")
            attrs = {key: value for key, value in cell.attrib.items()
                     if key in {"colspan", "rowspan"}}
            attrs["data-col"] = cell.get("data-col", str(index))
            target = etree.SubElement(fragment, cell.tag, attrib=attrs)
            target.text = ""
            # If even a minimal fragment cannot fit, retain this cell as text.
            if not fits(render([fragment]) + "x", limit):
                result.extend(bounded_text(text, limit))
                continue
            remaining = text
            while remaining:
                low, high = 1, len(remaining)
                best = 0
                while low <= high:
                    mid = (low + high) // 2
                    target.text = remaining[:mid]
                    if fits(render([fragment]), limit):
                        best = mid
                        low = mid + 1
                    else:
                        high = mid - 1
                if not best:
                    result.extend(bounded_text(remaining, limit))
                    break
                cut = best
                if best < len(remaining):
                    boundary = remaining.rfind(" ", 0, best + 1)
                    if boundary >= best // 2:
                        cut = boundary
                target.text = remaining[:cut].strip()
                result.append(render([fragment]))
                remaining = remaining[cut:].strip()
    if group:
        result.append(render(group))
    return result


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
        if content.lstrip().lower().startswith("<table"):
            pieces = [content] if fits(content) else split_table(content)
        else:
            pieces = bounded_text(content)
        for piece in pieces:
            item = chunk.copy()
            item["content_text"] = piece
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
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--content", type=Path, default=DEFAULT_CONTENT)
    parser.add_argument("--metadata", type=Path, default=DEFAULT_METADATA)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.limit is not None and args.limit < 0:
        parser.error("--limit must be non-negative")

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
