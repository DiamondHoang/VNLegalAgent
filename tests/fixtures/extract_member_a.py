#!/usr/bin/env python3
"""Extract member A's test fixtures from the real dataset.

Run from the repository root::

    python tests/fixtures/extract_member_a.py

Reads only files under ``data/`` and writes small JSON snapshots next to this
script. Nothing is invented: every document ID, metadata value, provision and
relationship comes from the dataset.

Two columns are *derived* rather than copied, exactly the way the database
derives them, so the fixtures match what PostgreSQL will produce:

``has_relationship``
    ``metadata.json`` has no such field. ``02-load-documents.sql`` sets it for
    every document appearing at either end of any relationship edge.

``qdrant_id``
    ``document_chunks.json`` has no such field. The loader computes
    ``uuid_generate_v5(NAMESPACE, chunk_id)``; this script computes the same
    value with :func:`uuid.uuid5`.

``document_chunks.json`` is 790 MB, so it is streamed line by line and never
loaded whole. Only stdlib is used, so the script runs under any Python 3.8+
without the project's dependencies installed.
"""

from __future__ import annotations

import argparse
import json
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_METADATA = ROOT / "data" / "export" / "metadata.json"
DEFAULT_RELATIONSHIPS = ROOT / "data" / "export" / "relationships.json"
DEFAULT_CHUNKS = ROOT / "data" / "processed" / "document_chunks.json"
OUT_DIR = Path(__file__).resolve().parent

#: Must match ``03-create-and-load-document-chunks.sql``.
CHUNK_NAMESPACE = uuid.UUID("5b46dbca-5694-51d5-a9bc-6400b9144c27")

#: The seven relationship types that change a document's legal effect.
LEGAL_EFFECT = {
    "Bãi bỏ",
    "Đình chỉ thi hành",
    "Đính chính",
    "Hợp nhất",
    "Sửa đổi, bổ sung",
    "Tạm ngưng hiệu lực",
    "Thay thế",
}

#: Never commit a multi-megabyte provision; keep a prefix and the true length.
LARGE_CHUNK_THRESHOLD = 200_000
LARGE_CHUNK_KEEP_CHARS = 500

METADATA_FIELDS = (
    "id",
    "title",
    "so_ky_hieu",
    "ngay_ban_hanh",
    "loai_van_ban",
    "ngay_co_hieu_luc",
    "ngay_het_hieu_luc",
    "nganh",
    "linh_vuc",
    "co_quan_ban_hanh",
    "chuc_danh",
    "nguoi_ky",
    "pham_vi",
    "tinh_trang_hieu_luc",
)


def iter_chunk_lines(path: Path):
    """Yield one parsed chunk object per line.

    The file is a JSON array printed one object per line, so trimming the
    trailing comma and the bracket lines is enough — no incremental parser
    needed, and memory stays flat.
    """
    with path.open(encoding="utf-8") as stream:
        for raw in stream:
            line = raw.strip().rstrip(",")
            if not line or line in "[]":
                continue
            yield json.loads(line)


def qdrant_id_for(chunk_id: str) -> str:
    return str(uuid.uuid5(CHUNK_NAMESPACE, chunk_id))


def root_key(hierarchy_path: dict) -> str | None:
    if not hierarchy_path:
        return None
    return next(iter(hierarchy_path), None)


def survey_chunks(path: Path) -> dict[str, dict]:
    """First pass: one compact signature per document.

    Records only what the selection rules need, so 672.614 chunks collapse to
    roughly 11.000 small dicts.
    """
    survey: dict[str, dict] = {}
    for index, chunk in enumerate(iter_chunk_lines(path), 1):
        doc_id = chunk["doc_id"]
        entry = survey.get(doc_id)
        if entry is None:
            entry = {
                "count": 0,
                "roots": set(),
                "has_empty_path": False,
                "has_chuong_dieu_khoan": False,
                "max_len": 0,
                "largest_chunk_id": None,
            }
            survey[doc_id] = entry
        entry["count"] += 1
        path_obj = chunk.get("hierarchy_path") or {}
        root = root_key(path_obj)
        if root is None:
            entry["has_empty_path"] = entry["has_empty_path"] or (
                chunk.get("chunk_type") is None
            )
        else:
            entry["roots"].add(root)
            if root == "chương":
                dieu = path_obj.get("chương", {}).get("điều")
                if isinstance(dieu, dict) and "khoản" in dieu:
                    entry["has_chuong_dieu_khoan"] = True
        length = len(chunk.get("content_text") or "")
        if length > entry["max_len"]:
            entry["max_len"] = length
            entry["largest_chunk_id"] = chunk["chunk_id"]
        if index % 100_000 == 0:
            print(f"  surveyed {index:,} chunks", file=sys.stderr, flush=True)
    return survey


def select_documents(metadata, relationships, survey) -> dict[str, str]:
    """Choose one document per fixture role. Returns ``{role: doc_id}``."""
    by_id = {row["id"]: row for row in metadata}

    related = set()
    for edge in relationships:
        related.add(edge["doc_id"])
        related.add(edge["other_doc_id"])

    duplicated_numbers: dict[str, list[str]] = {}
    for row in metadata:
        duplicated_numbers.setdefault(row["so_ky_hieu"], []).append(row["id"])
    duplicates = {
        number: ids for number, ids in duplicated_numbers.items() if len(ids) > 1
    }

    chosen: dict[str, str] = {}

    def pick(role: str, predicate, prefer_small: bool = True) -> None:
        if role in chosen:
            return
        candidates = [
            doc_id
            for doc_id in survey
            if doc_id in by_id and predicate(doc_id, by_id[doc_id], survey[doc_id])
        ]
        if not candidates:
            return
        if prefer_small:
            # A small document keeps the committed fixture small too.
            candidates.sort(key=lambda d: survey[d]["count"])
        chosen[role] = candidates[0]

    pick(
        "chuong_dieu_khoan",
        lambda d, m, s: s["has_chuong_dieu_khoan"] and 3 <= s["count"] <= 60,
    )
    pick(
        "dieu_root",
        lambda d, m, s: "điều" in s["roots"]
        and "chương" not in s["roots"]
        and 3 <= s["count"] <= 60,
    )
    pick(
        "empty_hierarchy",
        lambda d, m, s: s["has_empty_path"] and 3 <= s["count"] <= 60,
    )
    pick(
        "duplicated_so_ky_hieu",
        lambda d, m, s: m["so_ky_hieu"] in duplicates and s["count"] <= 60,
    )
    pick(
        "null_metadata",
        lambda d, m, s: (not m.get("ngay_co_hieu_luc") or not m.get("nganh"))
        and s["count"] <= 60,
    )
    pick("has_relationship_false", lambda d, m, s: d not in related and s["count"] <= 60)
    pick("has_relationship_true", lambda d, m, s: d in related and s["count"] <= 60)

    # A document present in metadata but absent from the chunk survey.
    missing_chunks = [row["id"] for row in metadata if row["id"] not in survey]
    if missing_chunks:
        chosen["no_chunks"] = missing_chunks[0]

    # The largest provision in the corpus, kept truncated.
    largest = max(survey.items(), key=lambda item: item[1]["max_len"])
    if largest[1]["max_len"] >= LARGE_CHUNK_THRESHOLD:
        chosen["large_chunk"] = largest[0]

    return chosen


def select_relationship_pairs(metadata, relationships, survey) -> list[dict]:
    """Find real (affected, affecting) pairs, including an A<-B<-C chain."""
    by_id = {row["id"]: row for row in metadata}
    in_corpus = set(by_id)

    legal_pairs = [
        edge
        for edge in relationships
        if edge["relationship"] in LEGAL_EFFECT
        and edge["doc_id"] in in_corpus
        and edge["other_doc_id"] in in_corpus
    ]

    incoming: dict[str, list[dict]] = {}
    for edge in legal_pairs:
        incoming.setdefault(edge["other_doc_id"], []).append(edge)

    pairs: list[dict] = []

    def describe(edge: dict, role: str) -> dict:
        affected = by_id[edge["other_doc_id"]]
        affecting = by_id[edge["doc_id"]]
        return {
            "role": role,
            "relationship": edge["relationship"],
            "affected_document_id": affected["id"],
            "affected_so_ky_hieu": affected["so_ky_hieu"],
            "affected_title": affected["title"],
            "affecting_document_id": affecting["id"],
            "affecting_so_ky_hieu": affecting["so_ky_hieu"],
            "affecting_chunk_count": survey.get(affecting["id"], {}).get("count", 0),
        }

    # A <- B and B <- C, with every document small enough to embed as a fixture.
    for a_id, edges_to_a in incoming.items():
        for edge_ba in edges_to_a:
            b_id = edge_ba["doc_id"]
            for edge_cb in incoming.get(b_id, []):
                c_id = edge_cb["doc_id"]
                if c_id == a_id:
                    continue
                counts = [survey.get(x, {}).get("count", 0) for x in (b_id, c_id)]
                if not all(1 <= c <= 80 for c in counts):
                    continue
                pairs.append(describe(edge_ba, "chain_a_from_b"))
                pairs.append(describe(edge_cb, "chain_b_from_c"))
                break
            if pairs:
                break
        if pairs:
            break

    # A pair whose affected document number carries the Excel apostrophe.
    for edge in legal_pairs:
        number = by_id[edge["other_doc_id"]]["so_ky_hieu"] or ""
        if number.startswith("'") and survey.get(edge["doc_id"], {}).get("count", 0) <= 80:
            pairs.append(describe(edge, "apostrophe_so_ky_hieu"))
            break

    return pairs


def extract_chunks(path: Path, wanted: dict[str, str], pairs: list[dict]) -> list[dict]:
    """Second pass: pull the chunks of every selected document."""
    targets = set(wanted.values())
    targets.update(pair["affecting_document_id"] for pair in pairs)
    large_doc = wanted.get("large_chunk")

    collected: list[dict] = []
    for index, chunk in enumerate(iter_chunk_lines(path), 1):
        doc_id = chunk["doc_id"]
        if doc_id not in targets:
            continue
        text = chunk.get("content_text") or ""
        truncated = False
        if len(text) > LARGE_CHUNK_THRESHOLD:
            text = text[:LARGE_CHUNK_KEEP_CHARS]
            truncated = True
        row = {
            "id": len(collected) + 1,
            "qdrant_id": qdrant_id_for(chunk["chunk_id"]),
            "chunk_id": chunk["chunk_id"],
            "doc_id": doc_id,
            "chunk_type": chunk.get("chunk_type"),
            "hierarchy_path": chunk.get("hierarchy_path") or {},
            "content_text": text,
        }
        if truncated:
            row["_truncated_from_chars"] = len(chunk.get("content_text") or "")
        collected.append(row)
        if index % 100_000 == 0:
            print(f"  scanned {index:,} chunks", file=sys.stderr, flush=True)

    if large_doc:
        # Keep only the oversized provision from that document, not all of it.
        collected = [
            row
            for row in collected
            if row["doc_id"] != large_doc or "_truncated_from_chars" in row
        ]
    return collected


def build_documents(metadata, relationships, chosen: dict[str, str]) -> list[dict]:
    by_id = {row["id"]: row for row in metadata}
    related = set()
    for edge in relationships:
        related.add(edge["doc_id"])
        related.add(edge["other_doc_id"])

    rows: list[dict] = []
    seen: set[str] = set()
    for doc_id in chosen.values():
        if doc_id in seen or doc_id not in by_id:
            continue
        seen.add(doc_id)
        source = by_id[doc_id]
        row = {field: source.get(field) for field in METADATA_FIELDS}
        row["has_relationship"] = doc_id in related
        rows.append(row)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, default=DEFAULT_METADATA)
    parser.add_argument("--relationships", type=Path, default=DEFAULT_RELATIONSHIPS)
    parser.add_argument("--chunks", type=Path, default=DEFAULT_CHUNKS)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args()

    for path in (args.metadata, args.relationships, args.chunks):
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing dataset file: {path}. See README.md for how to place data/."
            )

    print("reading metadata and relationships", file=sys.stderr, flush=True)
    metadata = json.loads(args.metadata.read_text(encoding="utf-8"))
    relationships = json.loads(args.relationships.read_text(encoding="utf-8"))

    print("pass 1/2: surveying chunk shapes", file=sys.stderr, flush=True)
    survey = survey_chunks(args.chunks)

    chosen = select_documents(metadata, relationships, survey)
    pairs = select_relationship_pairs(metadata, relationships, survey)
    for pair in pairs:
        chosen.setdefault(f"pair_{pair['role']}", pair["affecting_document_id"])

    print("pass 2/2: extracting chunks", file=sys.stderr, flush=True)
    chunks = extract_chunks(args.chunks, chosen, pairs)

    documents = build_documents(metadata, relationships, chosen)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    _write(args.out_dir / "member_a_documents.json", documents)
    _write(args.out_dir / "member_a_chunks.json", chunks)
    _write(args.out_dir / "member_a_relationship_pairs.json", pairs)

    related_count = len(
        {row["id"] for row in metadata}
        & ({e["doc_id"] for e in relationships} | {e["other_doc_id"] for e in relationships})
    )
    provenance = {
        "extracted_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sources": {
            "metadata": str(args.metadata.relative_to(ROOT)),
            "relationships": str(args.relationships.relative_to(ROOT)),
            "chunks": str(args.chunks.relative_to(ROOT)),
        },
        "dataset_counts": {
            "documents": len(metadata),
            "relationship_edges": len(relationships),
            "chunks": sum(entry["count"] for entry in survey.values()),
            "documents_with_relationship": related_count,
        },
        "roles": chosen,
        "fixture_counts": {
            "documents": len(documents),
            "chunks": len(chunks),
            "relationship_pairs": len(pairs),
        },
    }
    _write(args.out_dir / "member_a_provenance.json", provenance)

    print(json.dumps(provenance, ensure_ascii=False, indent=2))


def _write(path: Path, payload) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
