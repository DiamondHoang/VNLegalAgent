"""Pick the chunks a human will write evaluation questions for.

The experiment needs two strata, and they must be chosen by a stated rule
rather than by eye, or the result is just the author's expectation written
down twice.

**Stratum A — hierarchy-dependent.** Short provisions whose own text does not
say what they are about, because the subject lives in the parent heading. The
canonical case is ``content_text = "Đối tượng áp dụng"`` under
``Điều 1. Phạm vi điều chỉnh, đối tượng áp dụng``. These are the chunks the
hypothesis predicts will improve.

**Stratum B — self-contained control.** Long provisions that stand on their own
under a heading. The prefix adds tokens these chunks did not need. If V2 drops
below V0 here, the prefix dilutes good chunks and a corpus-wide rollout would
trade one failure mode for another. Without this stratum the experiment can
only confirm what it set out to show.

Selection rule for A, all three required:

1. a labelled hierarchy carrying at least one ``tiêu_đề``;
2. content no longer than ``--a-max-chars``;
3. low lexical overlap between the content and the nearest heading — if the
   heading merely repeats the content, the prefix adds nothing and the chunk
   says nothing about the hypothesis either way.

Chunks whose content is duplicated elsewhere in the sample are dropped from
both strata: no question can have a single correct answer when the same
sentence appears under four different articles.

Usage::

    python experiments/hierarchy_prefix/build_gold_candidates.py
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import unicodedata
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from variants import has_heading_text, render, walk_levels  # noqa: E402

DEFAULT_SEED = 20260924
WORD_RE = re.compile(r"\w+", re.UNICODE)


def fold(text: str) -> str:
    """Lowercase and strip diacritics, for overlap comparison only."""
    decomposed = unicodedata.normalize("NFD", text.lower())
    return "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")


def words(text: str) -> set[str]:
    return set(WORD_RE.findall(fold(text)))


def heading_overlap(hierarchy_path, content: str) -> float:
    """Share of the nearest heading's words that already appear in the content.

    1.0 means the heading is redundant; 0.0 means it is entirely new
    information. Stratum A wants the low end.
    """
    levels = walk_levels(hierarchy_path)
    headings = [title for _, title in levels if title]
    if not headings:
        return 1.0
    heading_words = words(headings[-1])
    if not heading_words:
        return 1.0
    return len(heading_words & words(content)) / len(heading_words)


def load(path: str) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def drop_ambiguous(rows: list[dict]) -> tuple[list[dict], int]:
    """Remove chunks whose exact content appears more than once in the sample."""
    counts = Counter((r.get("content_text") or "").strip() for r in rows)
    kept = [r for r in rows if counts[(r.get("content_text") or "").strip()] == 1]
    return kept, len(rows) - len(kept)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", default="experiments/hierarchy_prefix/out/sample_chunks.jsonl")
    parser.add_argument("--out", default="experiments/hierarchy_prefix/out/gold_candidates.json")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--a-count", type=int, default=45)
    parser.add_argument("--b-count", type=int, default=30)
    parser.add_argument("--a-max-chars", type=int, default=120)
    parser.add_argument("--a-max-overlap", type=float, default=0.34)
    parser.add_argument("--a-per-doc", type=int, default=2)
    parser.add_argument("--b-per-doc", type=int, default=2)
    parser.add_argument("--b-min-chars", type=int, default=300)
    parser.add_argument("--b-max-chars", type=int, default=2500)
    args = parser.parse_args()

    rows = load(args.sample)
    unique, dropped = drop_ambiguous(rows)
    print(f"{len(rows):,} chunks, {dropped:,} dropped as duplicate content")

    positioned = [r for r in unique if has_heading_text(r.get("hierarchy_path"))]
    print(f"{len(positioned):,} positioned chunks carrying a heading")

    stratum_a = [
        r
        for r in positioned
        if len((r.get("content_text") or "").strip()) <= args.a_max_chars
        and heading_overlap(r.get("hierarchy_path"), r.get("content_text") or "")
        <= args.a_max_overlap
    ]
    stratum_b = [
        r
        for r in positioned
        if args.b_min_chars
        <= len((r.get("content_text") or "").strip())
        <= args.b_max_chars
    ]
    print(f"stratum A pool: {len(stratum_a):,}   stratum B pool: {len(stratum_b):,}")

    rng = random.Random(args.seed)

    def spread(pool: list[dict], count: int, per_doc: int) -> list[dict]:
        """Round-robin across documents, so no document dominates the set.

        ``per_doc`` caps how many chunks any one document may contribute. The
        passes are nested outermost-first (one per document, then a second,
        then a third...) so raising the cap only ever *appends* to what a
        lower cap produced. That keeps an enlarged candidate file a superset
        of the previous one, and questions already written against it stay
        valid.
        """
        by_doc: dict[str, list[dict]] = defaultdict(list)
        for row in pool:
            by_doc[row["doc_id"]].append(row)
        picks: list[dict] = []
        taken: set[str] = set()
        doc_ids = sorted(by_doc)
        rng.shuffle(doc_ids)
        for limit in range(1, per_doc + 1):
            for doc_id in doc_ids:
                if len(picks) >= count:
                    break
                rows_for_doc = sorted(by_doc[doc_id], key=lambda r: r["chunk_id"])
                if len(rows_for_doc) < limit:
                    continue
                candidate = rows_for_doc[limit - 1]
                if candidate["chunk_id"] not in taken:
                    picks.append(candidate)
                    taken.add(candidate["chunk_id"])
        return picks[:count]

    def present(row: dict, stratum: str) -> dict:
        content = (row.get("content_text") or "").strip()
        return {
            "stratum": stratum,
            "chunk_id": row["chunk_id"],
            "doc_id": row["doc_id"],
            "chunk_type": row.get("chunk_type"),
            "position": " › ".join(
                f"{label}. {title}" if title else label
                for label, title in walk_levels(row.get("hierarchy_path"))
            ),
            "content_chars": len(content),
            "heading_overlap": round(
                heading_overlap(row.get("hierarchy_path"), content), 3
            ),
            "content_text": content,
            "v2_preview": render("V2", row.get("hierarchy_path"), content)[:400],
            "question": "",  # filled in by a human; must not name Điều/Chương
            "note": "",
        }

    picked_a = [present(r, "A") for r in spread(stratum_a, args.a_count, args.a_per_doc)]
    picked_b = [present(r, "B") for r in spread(stratum_b, args.b_count, args.b_per_doc)]

    payload = {
        "_about": (
            "Candidate chunks for the hierarchy-prefix gold set. 'question' is a "
            "derived expected output per docs/TASKS.md: it is written by hand and "
            "must describe the provision's content WITHOUT naming its Điều/Chương "
            "label, otherwise variants V1/V2 win trivially."
        ),
        "seed": args.seed,
        "sample": args.sample,
        "selection": {
            "a_max_chars": args.a_max_chars,
            "a_max_overlap": args.a_max_overlap,
            "b_min_chars": args.b_min_chars,
            "b_max_chars": args.b_max_chars,
        },
        "pool_sizes": {"A": len(stratum_a), "B": len(stratum_b)},
        "candidates": picked_a + picked_b,
    }
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
    print(f"\nWrote {len(picked_a)} A + {len(picked_b)} B candidates -> {args.out}")


if __name__ == "__main__":
    main()
