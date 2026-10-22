"""Draw a reproducible mini-corpus from the full chunk export.

The full file is 828 MB and holds 672.614 chunks, one JSON object per line
inside a top-level array. This reads it twice, keeping almost nothing in
memory: pass one tallies chunks per document with a cheap string scan, pass two
parses only the lines belonging to the documents that were selected.

Selection is deliberately **neutral**. Documents are drawn at random (fixed
seed) from those whose chunk count falls in a plausible middle band — the only
filter — so the mini-corpus looks like the corpus rather than like the
hypothesis. Enriching the sample with short orphan-meaning chunks would stack
the deck; that stratification belongs in the gold set, where it is labelled and
reported separately, not in the corpus the search runs against.

Whole documents are taken, never loose chunks, because the distractors have to
be realistic: the chunks a query must *not* match are mostly the siblings
sitting beside the right one under the same article.

Usage (from the repository root)::

    python experiments/hierarchy_prefix/sample_chunks.py \
        --source data/processed/document_chunks.json \
        --out experiments/hierarchy_prefix/out/sample_chunks.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from variants import has_heading_text, has_hierarchy, walk_levels  # noqa: E402

DOC_ID_MARKER = '"doc_id":"'

DEFAULT_SEED = 20260924  # the dataset version this experiment is pinned to
DEFAULT_TARGET_CHUNKS = 5000
DEFAULT_MIN_DOC_CHUNKS = 40
DEFAULT_MAX_DOC_CHUNKS = 150


def scan_doc_sizes(source: str) -> Counter:
    """Pass one: chunks per ``doc_id``, without parsing any JSON.

    Each line holds exactly one object and ``doc_id`` appears once in it, so a
    substring slice is enough and is roughly an order of magnitude faster than
    ``json.loads`` on every line.
    """
    sizes: Counter = Counter()
    malformed = 0
    with open(source, encoding="utf-8") as handle:
        for line in handle:
            start = line.find(DOC_ID_MARKER)
            if start == -1:
                malformed += 1
                continue
            start += len(DOC_ID_MARKER)
            end = line.find('"', start)
            if end == -1:
                malformed += 1
                continue
            sizes[line[start:end]] += 1
    if malformed > 2:
        # The opening "[" and closing "]" lines legitimately have no doc_id.
        print(f"  warning: {malformed} lines carried no doc_id", file=sys.stderr)
    return sizes


def choose_documents(
    sizes: Counter,
    *,
    seed: int,
    target_chunks: int,
    min_chunks: int,
    max_chunks: int,
) -> list[str]:
    """Pick documents at random until the chunk budget is met."""
    eligible = sorted(
        doc_id for doc_id, n in sizes.items() if min_chunks <= n <= max_chunks
    )
    if not eligible:
        raise SystemExit(
            f"No document has between {min_chunks} and {max_chunks} chunks; "
            "widen the band."
        )
    rng = random.Random(seed)
    rng.shuffle(eligible)

    chosen: list[str] = []
    total = 0
    for doc_id in eligible:
        if total >= target_chunks:
            break
        chosen.append(doc_id)
        total += sizes[doc_id]
    return chosen


def collect(source: str, doc_ids: set[str], out_path: str) -> list[dict]:
    """Pass two: parse and keep only the selected documents' chunks."""
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    kept: list[dict] = []
    with open(source, encoding="utf-8") as handle, open(
        out_path, "w", encoding="utf-8"
    ) as out:
        for line in handle:
            start = line.find(DOC_ID_MARKER)
            if start == -1:
                continue
            start += len(DOC_ID_MARKER)
            end = line.find('"', start)
            if end == -1 or line[start:end] not in doc_ids:
                continue
            row = json.loads(line.rstrip().rstrip(","))
            kept.append(row)
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
    return kept


def describe(rows: list[dict], doc_ids: list[str]) -> dict:
    """Report the shape of the sample so the write-up cannot overstate it."""
    lengths = sorted(len(r.get("content_text") or "") for r in rows)
    positioned = [r for r in rows if has_hierarchy(r.get("hierarchy_path"))]
    with_heading = [r for r in rows if has_heading_text(r.get("hierarchy_path"))]
    depths = Counter(len(walk_levels(r.get("hierarchy_path"))) for r in rows)

    def pct(n: int) -> float:
        return round(100.0 * n / len(rows), 2) if rows else 0.0

    return {
        "documents": len(doc_ids),
        "chunks": len(rows),
        "chunks_with_hierarchy": len(positioned),
        "chunks_with_hierarchy_pct": pct(len(positioned)),
        "chunks_with_heading_text": len(with_heading),
        "chunks_with_heading_text_pct": pct(len(with_heading)),
        "chunks_under_50_chars": sum(1 for n in lengths if n <= 50),
        "chunks_under_50_chars_pct": pct(sum(1 for n in lengths if n <= 50)),
        "content_length_median": lengths[len(lengths) // 2] if lengths else 0,
        "content_length_p90": lengths[int(len(lengths) * 0.9)] if lengths else 0,
        "content_length_max": lengths[-1] if lengths else 0,
        "depth_histogram": dict(sorted(depths.items())),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default="data/processed/document_chunks.json")
    parser.add_argument("--out", default="experiments/hierarchy_prefix/out/sample_chunks.jsonl")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--target-chunks", type=int, default=DEFAULT_TARGET_CHUNKS)
    parser.add_argument("--min-doc-chunks", type=int, default=DEFAULT_MIN_DOC_CHUNKS)
    parser.add_argument("--max-doc-chunks", type=int, default=DEFAULT_MAX_DOC_CHUNKS)
    args = parser.parse_args()

    if not os.path.exists(args.source):
        raise SystemExit(f"Not found: {args.source}")

    print(f"Pass 1/2  tallying documents in {args.source} …", flush=True)
    sizes = scan_doc_sizes(args.source)
    print(f"          {len(sizes):,} documents, {sum(sizes.values()):,} chunks", flush=True)

    doc_ids = choose_documents(
        sizes,
        seed=args.seed,
        target_chunks=args.target_chunks,
        min_chunks=args.min_doc_chunks,
        max_chunks=args.max_doc_chunks,
    )
    print(f"          selected {len(doc_ids)} documents (seed {args.seed})", flush=True)

    print("Pass 2/2  collecting their chunks …", flush=True)
    rows = collect(args.source, set(doc_ids), args.out)

    summary = describe(rows, doc_ids)
    summary["seed"] = args.seed
    summary["source"] = args.source
    summary["document_ids"] = doc_ids

    meta_path = os.path.splitext(args.out)[0] + "_summary.json"
    with open(meta_path, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)

    print(f"\nWrote {len(rows):,} chunks -> {args.out}")
    print(f"Wrote summary          -> {meta_path}\n")
    for key, value in summary.items():
        if key != "document_ids":
            print(f"  {key:32} {value}")


if __name__ == "__main__":
    main()
