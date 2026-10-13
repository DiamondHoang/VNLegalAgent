"""Join the hand-written questions to their chunks and refuse a leaky gold set.

The whole experiment turns on one rule: **a question must not name the
position of its answer.** Ask "mức phạt tại Điều 12 là bao nhiêu" and variants
V1 and V2 have the answer written into the indexed text, so they win without
retrieving anything. The measured gain would be an artefact of how the
questions were phrased, and the conclusion drawn from it would be wrong.

This script enforces that mechanically rather than trusting the author, and
fails loudly instead of quietly dropping offenders, because a silently smaller
gold set changes the result just as much.

It also refuses a gold answer whose ``content_text`` is not unique inside the
sample: if the same sentence sits under four articles, no ranking can be
scored against a single correct chunk_id.

Usage::

    python experiments/hierarchy_prefix/build_gold_set.py
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import unicodedata
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from variants import VARIANTS, render  # noqa: E402

#: A hierarchy label is a level word followed by a number, an uppercase Roman
#: numeral, or a single letter. The trailing token matters: "điều chỉnh",
#: "điều kiện" and "mục tiêu" are ordinary Vietnamese and must stay legal.
LABEL_LEAK = re.compile(
    r"\b(điều|chương|khoản|điểm|mục|tiểu\s+mục)\s+(\d+|[IVXLC]{1,6}\b|[a-zđăâêôơư]\b)",
    re.IGNORECASE,
)

WORD_RE = re.compile(r"\w+", re.UNICODE)

#: Above this share of the question's words already appearing in the chunk,
#: the question is answerable from the provision text alone and tells the
#: experiment nothing. Measured on round 1+2: of questions above 0.70, V0
#: already ranked the answer first 93% of the time and only 2 of 15 carried
#: any information; below 0.30, all 5 did. This is a *warning* threshold,
#: not a rejection — a legitimately short provision can be hard to ask about
#: any other way — but every offender is named so the count stays visible.
OVERLAP_WARN = 0.55


def fold(text: str) -> str:
    decomposed = unicodedata.normalize("NFD", text.lower())
    return "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")


def words(text: str) -> set[str]:
    return set(WORD_RE.findall(fold(text)))


def question_overlap(question: str, content: str) -> float:
    """Share of the question's words that already occur in the provision.

    This is the measurement that decides whether a question can discriminate
    between the variants at all. A question phrased in the statute's own
    words is found by V0 at rank 1, leaving nothing for the heading to add;
    the pair then contributes no information to the paired test, however many
    of them are written.
    """
    question_words = words(question)
    if not question_words:
        return 1.0
    return len(question_words & words(content)) / len(question_words)


def find_leaks(question: str) -> list[str]:
    return [match.group(0) for match in LABEL_LEAK.finditer(question)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", default="experiments/hierarchy_prefix/out/gold_candidates.json")
    parser.add_argument("--questions", default="experiments/hierarchy_prefix/gold_questions.json")
    parser.add_argument("--sample", default="experiments/hierarchy_prefix/out/sample_chunks.jsonl")
    parser.add_argument("--out", default="experiments/hierarchy_prefix/out/gold_set.json")
    args = parser.parse_args()

    with open(args.candidates, encoding="utf-8") as handle:
        candidates = json.load(handle)["candidates"]
    with open(args.questions, encoding="utf-8") as handle:
        questions = json.load(handle)["questions"]

    by_suffix = {c["chunk_id"][-18:]: c for c in candidates}

    unknown = sorted(set(questions) - set(by_suffix))
    if unknown:
        raise SystemExit(
            "Questions point at chunks that are not candidates:\n  "
            + "\n  ".join(unknown)
        )

    # Uniqueness of the answer text inside the searchable corpus.
    content_counts: Counter = Counter()
    with open(args.sample, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                content_counts[(json.loads(line).get("content_text") or "").strip()] += 1

    leaks: list[str] = []
    ambiguous: list[str] = []
    entries = []
    for suffix, question in sorted(questions.items()):
        candidate = by_suffix[suffix]
        found = find_leaks(question)
        if found:
            leaks.append(f"{suffix}: {question!r} leaks {found}")
            continue
        if content_counts[candidate["content_text"]] != 1:
            ambiguous.append(f"{suffix}: answer text occurs {content_counts[candidate['content_text']]}x")
            continue
        overlap = question_overlap(question, candidate["content_text"])
        entries.append(
            {
                "question": question,
                "question_content_overlap": round(overlap, 3),
                "gold_chunk_id": candidate["chunk_id"],
                "gold_doc_id": candidate["doc_id"],
                "stratum": candidate["stratum"],
                "content_chars": candidate["content_chars"],
                "heading_overlap": candidate["heading_overlap"],
                "position": candidate["position"],
                "gold_content_text": candidate["content_text"],
            }
        )

    if leaks:
        raise SystemExit(
            "Gold set rejected - questions name their answer's position:\n  "
            + "\n  ".join(leaks)
        )
    if ambiguous:
        raise SystemExit(
            "Gold set rejected - answer text is not unique in the sample:\n  "
            + "\n  ".join(ambiguous)
        )

    strata = Counter(e["stratum"] for e in entries)
    noisy = sorted(
        (e for e in entries if e["question_content_overlap"] > OVERLAP_WARN),
        key=lambda e: -e["question_content_overlap"],
    )
    payload = {
        "_about": (
            "Derived expected output per docs/TASKS.md. Questions are hand-written; "
            "every gold_chunk_id is a real chunk from the 2026-09-24 export. No "
            "question names a Điều/Chương/Khoản/Điểm label - checked by "
            "build_gold_set.py, which refuses to emit a file otherwise."
        ),
        "counts": dict(strata),
        "entries": entries,
    }
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)

    print(f"Gold set OK: {len(entries)} questions  {dict(strata)}")
    print(f"Wrote {args.out}")

    bands = Counter()
    for entry in entries:
        value = entry["question_content_overlap"]
        bands["0-30%" if value < 0.3 else "30-55%" if value < 0.55 else "55-70%" if value < 0.7 else "70%+"] += 1
    print("\nQuestion/content word overlap - low is where the test gets its power:")
    for band in ("0-30%", "30-55%", "55-70%", "70%+"):
        print(f"  {band:>7}: {bands[band]:>3}")
    if noisy:
        print(
            f"\n{len(noisy)} question(s) above {OVERLAP_WARN:.0%} overlap. These are "
            "largely answerable from the provision text alone, so they will mostly\n"
            "land as 'unchanged' and add no information to the paired test:"
        )
        for entry in noisy[:12]:
            print(f"  {entry['question_content_overlap']:.0%}  {entry['question'][:68]}")

    # A quick sanity print: the prefix must visibly change the indexed text for
    # stratum A, or the experiment has nothing to measure there.
    sample_entry = next((e for e in entries if e["stratum"] == "A"), None)
    if sample_entry:
        print("\nExample stratum-A item")
        print("  Q :", sample_entry["question"])
        print("  V0:", sample_entry["gold_content_text"][:90])
        print("  V2:", sample_entry["position"][:90], "| ...")


if __name__ == "__main__":
    main()


def _selftest() -> None:  # pragma: no cover - invoked via unittest below
    assert find_leaks("mức phạt tại Điều 12 là bao nhiêu")
    assert find_leaks("quy định ở Chương II nói gì")
    assert find_leaks("nội dung Khoản 3 là gì")
    assert find_leaks("điểm a quy định thế nào")
    assert not find_leaks("thẩm định điều chỉnh cục bộ quy hoạch mất bao nhiêu ngày")
    assert not find_leaks("điều kiện hưởng chế độ nghỉ thai sản là gì")
    assert not find_leaks("phân bổ ngân sách cho chương trình mục tiêu quốc gia nào")
    assert not find_leaks("nghị định này hướng dẫn chi tiết luật xây dựng số mấy")
    for v in VARIANTS:
        render(v, {}, "x")
