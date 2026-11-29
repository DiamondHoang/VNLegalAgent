"""Normalise keywords before they reach an ``ILIKE`` predicate.

Two facts measured on the real dataset drive everything here.

**587 of 11.337 ``so_ky_hieu`` values begin with an apostrophe** — values such
as ``'112/2025/QĐ-UBND``. That leading quote is an Excel artifact carried
through the crawl into ``metadata.json`` and into the Neo4j node properties.
``content_text`` never contains it, so passing the raw value through as a
keyword silently matches nothing.

**Searching by full ``title`` never works.** On a sample of 60 real
legal-effect relationship pairs, the affected document's ``so_ky_hieu``
appeared in the affecting document's chunks for 52 pairs (87%); its full
``title`` appeared for 0. Titles in metadata read
``"Thông tư số 07/2025/TT-BKHCN Quy định về phân cấp…"`` and are never quoted
verbatim inside a provision. The title path is therefore a *noisy fallback*
that strips the leading document-type-and-number preamble, not a peer strategy.
"""

from __future__ import annotations

import re

#: Matches the "Thông tư số 07/2025/TT-BKHCN " preamble that metadata titles
#: carry but provision text never repeats.
_TITLE_PREAMBLE = re.compile(
    r"^\s*(?:nghị\s+quyết|nghị\s+định|quyết\s+định|thông\s+tư(?:\s+liên\s+tịch)?|"
    r"chỉ\s+thị|công\s+văn|pháp\s+lệnh|luật|lệnh|báo\s+cáo|kế\s+hoạch|"
    r"hướng\s+dẫn|thông\s+báo|công\s+điện|văn\s+bản\s+hợp\s+nhất)"
    r"(?:\s+số)?\s*[^\s]*\s*",
    re.IGNORECASE,
)

#: Below this length a fallback keyword matches too much to be useful.
MIN_KEYWORD_LENGTH = 8


def normalise_so_ky_hieu(value: str | None) -> str | None:
    """Strip the Excel apostrophe and surrounding whitespace.

    Returns ``None`` when nothing usable is left, so callers can skip the
    query entirely rather than running ``ILIKE '%%'`` against 672.614 rows.
    """
    if not value:
        return None
    cleaned = value.strip().lstrip("'").strip()
    return cleaned or None


def title_fallback(value: str | None) -> str | None:
    """Reduce a metadata title to the descriptive clause that may be quoted.

    This is best-effort and known to be noisy; it exists only so the caller
    has *something* to try when the document number is absent. Returns
    ``None`` when the remainder is too short to discriminate.
    """
    if not value:
        return None
    remainder = _TITLE_PREAMBLE.sub("", value.strip(), count=1).strip()
    if len(remainder) < MIN_KEYWORD_LENGTH:
        return None
    return remainder


def keyword_variants(
    keyword: str | None,
    *,
    title: str | None = None,
    include_title_fallback: bool = False,
) -> list[str]:
    """Build the ordered, de-duplicated list of strings to search for.

    ``keyword`` is what the caller (the orchestration layer) extracted from
    the relationship node — in practice the affected document's
    ``so_ky_hieu``. The title fallback stays off by default because it is
    measured at 0% hit rate and only adds noise.
    """
    variants: list[str] = []
    primary = normalise_so_ky_hieu(keyword)
    if primary:
        variants.append(primary)
    if include_title_fallback:
        fallback = title_fallback(title)
        if fallback and fallback not in variants:
            variants.append(fallback)
    return variants


def escape_like(value: str, escape_char: str = "\\") -> str:
    """Neutralise ``%``, ``_`` and the escape character itself.

    Without this a ``so_ky_hieu`` containing ``%`` or ``_`` turns into a
    wildcard and the ``doc_id``-scoped search quietly returns every chunk in
    the document.
    """
    if len(escape_char) != 1:
        raise ValueError("escape_char must be exactly one character")
    out = value.replace(escape_char, escape_char * 2)
    out = out.replace("%", f"{escape_char}%")
    out = out.replace("_", f"{escape_char}_")
    return out


def to_like_patterns(variants: list[str], escape_char: str = "\\") -> list[str]:
    """Wrap each escaped variant in ``%…%`` for a containment search."""
    return [f"%{escape_like(variant, escape_char)}%" for variant in variants]


def find_match_window(haystack: str, needles: list[str], radius: int = 160) -> str | None:
    """Return the text around the first matching needle, case-insensitively.

    The keyword tool shows this instead of the chunk's opening characters:
    what the model needs to read is the sentence that mentions the other
    document, which is rarely at the start of a provision.
    """
    if not haystack or not needles:
        return None
    folded = haystack.casefold()
    best: int | None = None
    matched_length = 0
    for needle in needles:
        if not needle:
            continue
        position = folded.find(needle.casefold())
        if position != -1 and (best is None or position < best):
            best = position
            matched_length = len(needle)
    if best is None:
        return None
    start = max(0, best - radius)
    end = min(len(haystack), best + matched_length + radius)
    window = haystack[start:end].strip()
    prefix = "…" if start > 0 else ""
    suffix = "…" if end < len(haystack) else ""
    return f"{prefix}{window}{suffix}"


__all__ = [
    "MIN_KEYWORD_LENGTH",
    "escape_like",
    "find_match_window",
    "keyword_variants",
    "normalise_so_ky_hieu",
    "title_fallback",
    "to_like_patterns",
]
