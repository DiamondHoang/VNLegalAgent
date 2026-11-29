"""Title-search helpers: folding, thresholds, and the escalation ladder.

``find_documents`` currently matches titles with ``title ILIKE '%' || $2 || '%'``,
which demands a contiguous substring **with the right diacritics**. Typing
``thong tu 88 bo tai chinh`` returns nothing at all. That is the single most
common way the document lane disappoints someone who knows roughly what they
are looking for.

Three strategies, tried in order, each strictly wider than the last:

``EXACT``       ``title ILIKE '%q%'`` — today's behaviour, kept first so a
                precise query keeps its precise result and its ordering.
``FOLDED``      same substring test on ``vnlegal_fold(title)`` — survives
                missing diacritics and casing.
``SIMILARITY``  ``word_similarity(fold(q), fold(title))`` — survives typos,
                word order and partial words.

**Why ``word_similarity`` and not ``similarity``.** ``similarity()`` compares
whole strings. Legal titles run well past 100 characters and a search phrase
is maybe 20, so the trigram sets barely overlap and the score sits near zero
no matter how good the match is — the threshold would never fire.
``word_similarity(query, title)`` instead asks how well the query matches
*some stretch* of the title, which is the question actually being posed.

None of this is applied to ``so_ky_hieu``, ``id`` or ``chunk_id``. Those stay
exact, on purpose: a miss there is recoverable, a confident wrong match is
not, and 842 ``so_ky_hieu`` values are already shared by more than one
document — loosening an identifier that is ambiguous when matched exactly
makes it useless.
"""

from __future__ import annotations

import unicodedata
from enum import StrEnum

#: Below this, ``word_similarity`` starts returning documents that merely
#: share a common legal phrase ("quy định về", "ban hành kèm theo"). Tuned to
#: be deliberately conservative: the lane's job is to be trustworthy, and the
#: semantic lane already exists for loose matching.
DEFAULT_MIN_SIMILARITY = 0.55

#: Floor enforced by the adapter. A caller — including an LLM — must not be
#: able to widen this into "return everything, ranked".
MIN_ALLOWED_SIMILARITY = 0.3

#: Short fragments match far too much under a trigram comparison.
MIN_FUZZY_QUERY_CHARS = 6


class TitleSearchUnavailable(Exception):
    """Thiếu migration 001_title_search.sql (hàm vnlegal_fold / extension pg_trgm)."""


class TitleStrategy(StrEnum):
    """Which rung of the ladder produced a result. Reported to the caller."""

    EXACT = "EXACT"
    FOLDED = "FOLDED"
    SIMILARITY = "SIMILARITY"
    NONE = "NONE"


#: Characters PostgreSQL's ``unaccent`` dictionary rewrites but NFD does not
#: touch, because they carry no combining mark. Every entry was measured, not
#: guessed: ``experiments/title_fold/probe.py`` asks ``vnlegal_fold()`` about
#: each character occurring in a title that folded differently, across all
#: 11.337 titles. 131 titles (1,16%) disagreed before this table existed.
#:
#: Only measured characters belong here. Adding a mapping that ``unaccent``
#: does *not* perform would manufacture exactly the divergence this function
#: exists to prevent -- NO-BREAK SPACE is the cautionary case: it looks like
#: an obvious candidate and ``unaccent`` leaves it alone.
_UNACCENT_EXTRAS = {
    # đ Vietnamese d with stroke: no combining mark, so NFD leaves it.
    # Đ lowercases to this first, so one entry covers both cases.
    "đ": "d",
    # ð ETH: visually identical to đ and present in the corpus as a typo.
    "ð": "d",
    # ƣ LATIN SMALL LETTER OI: unaccent expands it to two letters.
    "ƣ": "oi",
    "–": "-",  # EN DASH, 51 titles
    "’": "'",  # RIGHT SINGLE QUOTATION MARK
    "“": '"',  # LEFT DOUBLE QUOTATION MARK, 122 titles
    "”": '"',  # RIGHT DOUBLE QUOTATION MARK, 122 titles
}

_FOLD_TABLE = str.maketrans(_UNACCENT_EXTRAS)


def fold(value: str | None) -> str:
    """Lowercase and strip diacritics.

    Mirrors ``vnlegal_fold()`` from
    ``infrastructure/postgres/migrations/001_title_search.sql``. Kept in
    Python as well so unit tests can exercise the ladder without a database,
    and so the two definitions can be compared directly in an integration
    test rather than assumed to agree.

    Note the order: SQL does ``lower(unaccent(x))`` while this does
    ``lower`` first. That matters for the cased entries in
    ``_UNACCENT_EXTRAS`` -- Đ and Ð both reach the table as their lowercase
    form, so one entry covers both cases exactly as SQL does.
    """
    if not value:
        return ""
    decomposed = unicodedata.normalize("NFD", value.lower())
    stripped = "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")
    return unicodedata.normalize("NFC", stripped).translate(_FOLD_TABLE)


def clamp_similarity(value: float | None) -> float:
    """Keep a caller-supplied threshold inside a defensible band."""
    if value is None:
        return DEFAULT_MIN_SIMILARITY
    return max(MIN_ALLOWED_SIMILARITY, min(float(value), 1.0))


def is_fuzzy_worthwhile(title: str | None) -> bool:
    """Whether a fragment is long enough for trigram matching to mean anything."""
    return title is not None and len(title.strip()) >= MIN_FUZZY_QUERY_CHARS


__all__ = [
    "DEFAULT_MIN_SIMILARITY",
    "MIN_ALLOWED_SIMILARITY",
    "MIN_FUZZY_QUERY_CHARS",
    "TitleSearchUnavailable",
    "TitleStrategy",
    "clamp_similarity",
    "fold",
    "is_fuzzy_worthwhile",
]
