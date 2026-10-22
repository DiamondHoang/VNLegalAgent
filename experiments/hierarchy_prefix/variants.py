"""Render the three text variants compared in the hierarchy-prefix experiment.

The question this experiment answers: does embedding a chunk *together with its
position in the document* retrieve better than embedding the bare provision
text, which is what the 2026-09-24 index did?

The motivating case, taken verbatim from the real dataset::

    hierarchy_path = {"điều": {"nhãn": "Điều 1",
                               "tiêu_đề": "Phạm vi điều chỉnh, đối tượng áp dụng",
                               "khoản": {"nhãn": "Khoản 2"}}}
    content_text   = "Đối tượng áp dụng"

``"Đối tượng áp dụng"`` occurs 1.381 times across 1.375 documents. Embedded on
its own it cannot be told apart from any of them, and it answers no question.
What identifies it is the article it sits under.

Three variants are rendered rather than two, because "label" and "heading" are
different hypotheses and conflating them would leave the result unactionable:

``V0``  the provision text alone — reproduces the current index.
``V1``  labels only (``Điều 1 › Khoản 2``). Tests whether bare position helps.
``V2``  labels plus each level's ``tiêu_đề``. Tests whether the *heading text*
        is what carries the meaning.

If V1 ≈ V0 and V2 > V0, the gain comes from heading text and the fix is cheap:
only levels that actually carry a ``tiêu_đề`` need re-embedding. If V1 already
beats V0, position itself matters and the conclusion is different. Running only
one combined variant would hide which of the two is doing the work.

Stdlib only: this module runs both in the project venv and in a bare Python.
"""

from __future__ import annotations

from typing import Any, Iterable

#: Nesting order inside ``hierarchy_path``. Mirrors ``LEVEL_KEYS`` in
#: ``infrastructure/postgres/hierarchy.py``; kept as a local copy so the
#: experiment has no import dependency on the application package.
LEVEL_KEYS: tuple[str, ...] = ("chương", "mục", "tiểu_mục", "điều", "khoản", "điểm")

LABEL_KEY = "nhãn"
TITLE_KEY = "tiêu_đề"

#: Separates levels inside the prefix. A character that does not occur in the
#: corpus, so the prefix can be stripped back off unambiguously when checking.
LEVEL_SEPARATOR = " › "

#: Separates the whole prefix from the provision text.
PREFIX_SEPARATOR = "\n"

VARIANTS: tuple[str, ...] = ("V0", "V1", "V2")


def walk_levels(hierarchy_path: Any) -> list[tuple[str, str | None]]:
    """Return ``(label, title)`` from outermost level inward.

    The real data is rooted inconsistently — 369.588 chunks start at ``chương``
    and 239.265 start at ``điều`` with no chapter above them — so this follows
    whichever keys are present instead of assuming a fixed depth.
    """
    levels: list[tuple[str, str | None]] = []
    node = hierarchy_path
    while isinstance(node, dict):
        label = node.get(LABEL_KEY)
        title = node.get(TITLE_KEY)
        if isinstance(label, str) and label.strip():
            title_text = title.strip() if isinstance(title, str) and title.strip() else None
            levels.append((label.strip(), title_text))
        next_node = None
        for key in LEVEL_KEYS:
            candidate = node.get(key)
            if isinstance(candidate, dict):
                next_node = candidate
                break
        if next_node is None:
            break
        node = next_node
    return levels


def _join(parts: Iterable[str], content: str) -> str:
    prefix = LEVEL_SEPARATOR.join(p for p in parts if p)
    if not prefix:
        return content
    return f"{prefix}{PREFIX_SEPARATOR}{content}"


def render(variant: str, hierarchy_path: Any, content_text: str) -> str:
    """Render one chunk as the text that would be sent to the embedder.

    A chunk whose ``hierarchy_path`` is empty renders identically under all
    three variants. That is not a defect: 62.982 chunks (9,4%) genuinely have
    no position, and the evaluation reports them separately so they cannot
    silently dilute the measured difference.
    """
    # Validated first, before any early return. A mistyped variant name must
    # never fall through to "same as V0" — that failure would show up in the
    # results table as a perfectly plausible "no difference" row.
    if variant not in VARIANTS:
        raise ValueError(f"Unknown variant {variant!r}; expected one of {VARIANTS}")

    content = content_text or ""
    if variant == "V0":
        return content

    levels = walk_levels(hierarchy_path)
    if not levels:
        return content

    if variant == "V1":
        return _join((label for label, _ in levels), content)

    return _join(
        (f"{label}. {title}" if title else label for label, title in levels),
        content,
    )


def has_hierarchy(hierarchy_path: Any) -> bool:
    """True when the chunk carries at least one labelled level."""
    return bool(walk_levels(hierarchy_path))


def has_heading_text(hierarchy_path: Any) -> bool:
    """True when at least one level carries a ``tiêu_đề``.

    Only these chunks can possibly show a V2-over-V1 difference, so the
    evaluation uses this to carve out the subset where the hypothesis is even
    testable.
    """
    return any(title for _, title in walk_levels(hierarchy_path))


__all__ = [
    "LABEL_KEY",
    "LEVEL_KEYS",
    "LEVEL_SEPARATOR",
    "PREFIX_SEPARATOR",
    "TITLE_KEY",
    "VARIANTS",
    "has_heading_text",
    "has_hierarchy",
    "render",
    "walk_levels",
]
