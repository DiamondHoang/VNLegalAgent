"""Split legal documents by text into a JSON array using streaming.

Run:

    .\\.venv\\Scripts\\python.exe .\\processing\\chunk_documents.py

Only chapters, sections, subsections, articles, clauses, and points form the hierarchy.
Content outside the hierarchy uses an empty hierarchy. Tables remain as sanitized
HTML; images and image links are removed.
"""

from __future__ import annotations

import argparse
import copy
import difflib
import hashlib
import html as std_html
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
DEFAULT_MAX_CHARS = 12_000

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
    r"CHÍNH\s+PHỦ\s+BAN\s+HÀNH\b|QUYẾT\s+(?:ĐỊNH|NGHỊ)\s*:)",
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


def resolve_level(text_detected: str | None, styled: str | None) -> str | None:
    """Resolve noisy source CSS against an explicit legal marker in the text.

    VBPL source classes are frequently shifted (for example ``prov-clause`` on
    an ``a)`` point). An explicit Chương/Mục/Điều/number/letter marker is the
    authoritative signal. CSS is deliberately not allowed to override it.
    CSS without a textual marker is treated as presentation only, because many
    sources repeat the same class on continuation paragraphs.
    """
    return text_detected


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


def comparable_title(value: str) -> str:
    """Normalize punctuation and whitespace for tolerant title comparison."""
    value = normalize_text(value).casefold()
    return re.sub(r"[^\w]+", " ", value, flags=re.UNICODE).strip()


def index_after_metadata_title(blocks: list[Block], title: str) -> int | None:
    """Find a metadata title spanning up to eight adjacent text blocks."""
    expected = comparable_title(title)
    if len(expected) < 12:
        return None
    for start, block in enumerate(blocks[:150]):
        if block.kind != "text":
            continue
        pieces: list[str] = []
        last_text_index = start
        for index in range(start, min(len(blocks), start + 10)):
            candidate_block = blocks[index]
            if candidate_block.kind == "blank":
                continue
            if candidate_block.kind != "text":
                break
            pieces.append(candidate_block.content)
            last_text_index = index
            candidate = comparable_title(" ".join(pieces))
            if expected in candidate or candidate in expected and len(candidate) >= len(expected) * 0.85:
                matched = True
            else:
                length_ratio = len(candidate) / len(expected)
                matched = (
                    0.75 <= length_ratio <= 1.25
                    and difflib.SequenceMatcher(None, expected, candidate).ratio() >= 0.88
                )
            if matched:
                following = last_text_index + 1
                while following < len(blocks) and blocks[following].kind == "blank":
                    following += 1
                return following
            if len(candidate) > len(expected) * 1.25:
                break
    return None


def start_index(blocks: list[Block], title: str, document_type: str) -> int:
    """Return the first content block after the document title block."""
    title_end = index_after_metadata_title(blocks, title)
    if title_end is not None:
        return title_end

    # Metadata type and the heading printed in the document can differ. Find a
    # positive legal-content marker, and retain that marker, instead of guessing
    # how many non-centered lines are continuations of the title.
    for index, block in enumerate(blocks):
        if block.kind == "table":
            return index
        if block.kind != "text":
            continue
        if PREAMBLE_START.match(block.content):
            return index
        if text_level(block.content, {})[0] or APPENDIX.match(block.content):
            return index

    # Some short documents have no preamble or numbered provision. In that
    # case remove only an explicit document-type heading and the centered title
    # lines immediately following it. Do not search arbitrarily far ahead.
    expected = normalize_text(document_type).casefold()
    for title_index, block in enumerate(blocks[:150]):
        if block.kind != "text":
            continue
        folded = normalize_text(block.content).casefold()
        if not (DOCUMENT_TYPE.match(block.content) or folded == expected):
            continue
        index = title_index + 1
        while index < len(blocks):
            candidate = blocks[index]
            if candidate.kind == "blank":
                index += 1
                continue
            if candidate.kind != "text" or not candidate.centered:
                return index
            index += 1
        return len(blocks)

    # With no reliable title boundary, preserving all visible text is safer
    # than silently deleting content.
    return 0


def split_text(content: str, max_chars: int) -> list[str]:
    """Split at paragraph/sentence/word boundaries without dropping content."""
    if len(content) <= max_chars:
        return [content] if content else []

    units: list[str] = []
    for paragraph in content.splitlines():
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        sentences = (
            [paragraph]
            if len(paragraph) <= max_chars
            else re.split(r"(?<=[.!?;:])\s+", paragraph)
        )
        for sentence in sentences:
            sentence = sentence.strip()
            while len(sentence) > max_chars:
                cut = sentence.rfind(" ", 0, max_chars + 1)
                if cut <= 0:
                    cut = max_chars
                units.append(sentence[:cut].strip())
                sentence = sentence[cut:].strip()
            if sentence:
                units.append(sentence)

    parts: list[str] = []
    current: list[str] = []
    current_size = 0
    for unit in units:
        separator_size = 1 if current else 0
        if current and current_size + separator_size + len(unit) > max_chars:
            parts.append("\n".join(current))
            current = []
            current_size = 0
            separator_size = 0
        current.append(unit)
        current_size += separator_size + len(unit)
    if current:
        parts.append("\n".join(current))
    return parts


def split_table(content: str, max_chars: int) -> list[str]:
    """Split an HTML table between rows and repeat header rows in each part."""
    if len(content) <= max_chars:
        return [content]
    try:
        table = html.fragment_fromstring(content)
    except (etree.ParserError, ValueError):
        wrapper = html.fragment_fromstring(content, create_parent="div")
        return split_text(visible_text(wrapper), max_chars)

    rows = table.xpath(".//tr")
    if not rows:
        return split_text(visible_text(table), max_chars)

    header_rows: list[etree._Element] = []
    data_rows: list[etree._Element] = []
    for row in rows:
        if row.xpath("ancestor::thead") or row.xpath("./th"):
            header_rows.append(row)
        else:
            data_rows.append(row)
    if not data_rows:
        data_rows = rows
        header_rows = []

    attributes = "".join(
        f' {name}="{std_html.escape(value, quote=True)}"'
        for name, value in table.attrib.items()
    )
    header_html = "".join(
        html.tostring(row, encoding="unicode", method="html") for row in header_rows
    )
    prefix = f"<table{attributes}><thead>{header_html}</thead><tbody>"
    suffix = "</tbody></table>"
    if len(prefix) + len(suffix) >= max_chars:
        data_rows = header_rows + data_rows
        header_rows = []
        header_html = ""
        prefix = f"<table{attributes}><thead></thead><tbody>"
    if len(prefix) + len(suffix) >= max_chars:
        prefix = "<table><thead></thead><tbody>"
    available = max(1, max_chars - len(prefix) - len(suffix))
    cell_prefix = "<tr><td>"
    cell_suffix = "</td></tr>"
    cell_available = max(1, available - len(cell_prefix) - len(cell_suffix))
    parts: list[str] = []
    current_rows: list[str] = []
    current_size = 0

    def flush_rows() -> None:
        nonlocal current_rows, current_size
        if current_rows:
            parts.append(prefix + "".join(current_rows) + suffix)
            current_rows = []
            current_size = 0

    for row in data_rows:
        row_html = html.tostring(row, encoding="unicode", method="html")
        if len(row_html) > available:
            flush_rows()
            pending = split_text(visible_text(row), cell_available)
            while pending:
                piece = pending.pop(0)
                escaped = std_html.escape(piece)
                if len(escaped) > cell_available:
                    low, high = 1, len(piece)
                    while low < high:
                        middle = (low + high + 1) // 2
                        if len(std_html.escape(piece[:middle])) <= cell_available:
                            low = middle
                        else:
                            high = middle - 1
                    cut = piece.rfind(" ", 0, low + 1)
                    if cut <= 0:
                        cut = low
                    pending.insert(0, piece[cut:].lstrip())
                    piece = piece[:cut].rstrip()
                    escaped = std_html.escape(piece)
                parts.append(prefix + cell_prefix + escaped + cell_suffix + suffix)
            continue
        if current_rows and current_size + len(row_html) > available:
            flush_rows()
        current_rows.append(row_html)
        current_size += len(row_html)
    flush_rows()
    return parts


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


def chunk_document(doc_id: str, source: str, title: str, document_type: str,
                   audit: Counter[tuple[str, str]],
                   max_chars: int = DEFAULT_MAX_CHARS) -> list[dict[str, object]]:
    if max_chars < 1:
        raise ValueError("max_chars must be greater than zero")
    blocks = list(iter_blocks(source))
    blocks = blocks[start_index(blocks, title, document_type):]
    chunks: list[dict[str, object]] = []
    current: dict[str, dict[str, str]] = {}
    buffer: list[str] = []
    buffer_type: str | None = None
    buffer_hierarchy: dict[str, object] = {}
    in_appendix = False

    def flush() -> None:
        nonlocal buffer
        content = "\n".join(part for part in buffer if part).strip()
        for part in split_text(content, max_chars):
            chunks.append(make_chunk(
                doc_id, len(chunks), buffer_type, buffer_hierarchy, part,
            ))
        buffer = []

    for block in blocks:
        if block.kind == "blank":
            continue
        if block.kind == "table":
            flush()
            for part in split_table(block.content, max_chars):
                chunks.append(make_chunk(doc_id, len(chunks), None, {}, part))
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

        text_detected, number = text_level(text, current)
        styled = class_level(block.classes)
        if styled:
            audit[(styled, text_detected or "không_rõ")] += 1
        detected = resolve_level(text_detected, styled)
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
        if len(str(chunk["content_text"])) > max_chars:
            raise RuntimeError(
                f"Chunk {chunk['chunk_id']} exceeds max_chars={max_chars}"
            )
    return chunks


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--content", type=Path, default=DEFAULT_CONTENT)
    parser.add_argument("--metadata", type=Path, default=DEFAULT_METADATA)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--limit", type=int)
    parser.add_argument(
        "--max-chars",
        type=int,
        default=DEFAULT_MAX_CHARS,
        help=(
            "Soft chunk limit in characters (default: 12000). Text is split at "
            "paragraph/sentence/word boundaries and tables between rows."
        ),
    )
    args = parser.parse_args()

    metadata = {
        str(row["id"]): row
        for row in pq.read_table(
            args.metadata, columns=["id", "title", "loai_van_ban"]
        ).to_pylist()
    }
    table = pq.read_table(args.content, columns=["id", "content_html"])
    rows = table.to_pylist()[:args.limit] if args.limit else table.to_pylist()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    type_counts: Counter[str] = Counter()
    audit: Counter[tuple[str, str]] = Counter()
    unchunked_documents: list[str] = []
    largest_chunk = 0
    total = 0
    with args.output.open("w", encoding="utf-8", newline="\n") as stream:
        stream.write("[\n")
        first = True
        for document in rows:
            doc_id = str(document["id"])
            chunks = chunk_document(
                doc_id,
                document["content_html"] or "",
                str(metadata.get(doc_id, {}).get("title") or ""),
                str(metadata.get(doc_id, {}).get("loai_van_ban") or ""),
                audit,
                args.max_chars,
            )
            if not chunks:
                unchunked_documents.append(doc_id)
            for chunk in chunks:
                if not first:
                    stream.write(",\n")
                json.dump(chunk, stream, ensure_ascii=False, separators=(",", ":"))
                first = False
                type_counts[str(chunk["chunk_type"] or "null")] += 1
                largest_chunk = max(largest_chunk, len(str(chunk["content_text"])))
                total += 1
        stream.write("\n]\n")
    print(f"documents={len(rows):,}")
    print(f"chunks={total:,}")
    print(f"largest_chunk_chars={largest_chunk:,}")
    print(f"unchunked_documents={len(unchunked_documents):,}")
    if unchunked_documents:
        print("unchunked_document_ids=" + json.dumps(unchunked_documents, ensure_ascii=False))
    print("chunk_types=" + json.dumps(type_counts, ensure_ascii=False, sort_keys=True))
    resolved_conflicts = sum(
        count
        for (styled, detected), count in audit.items()
        if detected != "không_rõ" and styled != detected
    )
    print(f"source_class_conflicts_resolved={resolved_conflicts:,}")
    print("source_class_conflict_rule=text_marker_wins")
    print(f"output={args.output.resolve()}")


if __name__ == "__main__":
    main()
