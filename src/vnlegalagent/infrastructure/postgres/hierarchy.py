"""Compile flat hierarchy arguments into PostgreSQL jsonpath predicates.

This module is the only place in the codebase that knows the Vietnamese keys
used inside ``document_chunks.hierarchy_path``. Everything above it speaks in
flat ASCII parameters (``chuong``, ``muc``, ``dieu`` …), because asking an LLM
to emit a 7-level nested object with diacritic keys produces silent misses.

Measured shape of the real data (672.614 chunks, dataset 2026-09-24):

* 369.588 chunks are rooted at ``chương``
* 239.265 chunks are rooted at ``điều`` — no ``chương`` above them
* 62.982 chunks have ``hierarchy_path = {}`` and ``chunk_type = NULL``

So a single containment expression such as
``hierarchy_path @> '{"chương":{"điều":{"nhãn":"Điều 1"}}}'`` silently drops
every document that has no chapter. Label lookup therefore uses a recursive
jsonpath (``$.** ? (@."nhãn" == ...)``) which matches at any depth, and the
empty-path case gets an explicit predicate of its own.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

# Flat ASCII parameter name -> key stored in the jsonb document.
LEVEL_KEYS: dict[str, str] = {
    "chuong": "chương",
    "muc": "mục",
    "tieu_muc": "tiểu_mục",
    "dieu": "điều",
    "khoan": "khoản",
    "diem": "điểm",
}

LABEL_KEY = "nhãn"
TITLE_KEY = "tiêu_đề"

#: Order matters for humans reading a compiled predicate, not for matching.
LEVEL_ORDER: tuple[str, ...] = ("chuong", "muc", "tieu_muc", "dieu", "khoan", "diem")


@dataclass(frozen=True, slots=True)
class HierarchyPredicate:
    """A SQL fragment plus the parameters it consumes.

    ``sql`` is rendered with ``{p}`` placeholders already substituted for real
    ``$n`` positions by :meth:`render`, so the caller never string-formats
    user input into the statement itself.
    """

    #: ``(template, consumes_placeholder)``. The flag is explicit rather than
    #: inferred from the template text, because the empty-path predicate
    #: legitimately contains a literal ``{}`` — ``hierarchy_path = '{}'::jsonb``
    #: — and sniffing for braces would mistake it for a placeholder slot and
    #: shift every later ``$n``, LIMIT and OFFSET included.
    fragments: tuple[tuple[str, bool], ...] = ()
    params: tuple[Any, ...] = ()
    #: True when the caller asked for chunks that carry no hierarchy at all.
    matches_empty_only: bool = False

    def is_empty(self) -> bool:
        return not self.fragments

    def render(self, next_index: int) -> tuple[str, list[Any], int]:
        """Return ``(sql, params, next_free_index)``.

        ``next_index`` is the first free ``$n`` position in the enclosing
        statement.
        """
        if not self.fragments:
            return "", [], next_index
        rendered: list[str] = []
        index = next_index
        for template, consumes_placeholder in self.fragments:
            if consumes_placeholder:
                rendered.append(template.format(f"${index}"))
                index += 1
            else:
                rendered.append(template)
        return " AND ".join(rendered), list(self.params), index


def _quote_jsonpath_string(value: str) -> str:
    """Escape a Python string for embedding in a jsonpath literal.

    Only used for the *key* side of a comparison, which comes from
    :data:`LEVEL_KEYS` and is therefore never attacker-controlled. Values
    always travel as bind parameters instead.
    """
    return value.replace("\\", "\\\\").replace('"', '\\"')


def compile_hierarchy(
    *,
    chuong: str | None = None,
    muc: str | None = None,
    tieu_muc: str | None = None,
    dieu: str | None = None,
    khoan: str | None = None,
    diem: str | None = None,
    no_hierarchy: bool = False,
) -> HierarchyPredicate:
    """Compile flat level labels into jsonpath predicates.

    Each supplied label becomes one ``hierarchy_path @? $n::jsonpath``
    predicate, ANDed with the others. A label matches at *any* depth, which is
    what makes the same call work for chapter-rooted and article-rooted
    documents alike.

    ``no_hierarchy=True`` selects the 62.982 preamble chunks whose path is
    ``{}``; it is mutually exclusive with any level label, because a chunk
    cannot both have and lack a hierarchy.
    """
    labels = {
        "chuong": chuong,
        "muc": muc,
        "tieu_muc": tieu_muc,
        "dieu": dieu,
        "khoan": khoan,
        "diem": diem,
    }
    supplied = {name: value for name, value in labels.items() if value}

    if no_hierarchy:
        if supplied:
            raise ValueError(
                "no_hierarchy cannot be combined with level labels "
                f"({', '.join(sorted(supplied))}); a chunk either has a "
                "hierarchy or it does not."
            )
        return HierarchyPredicate(
            fragments=(("hierarchy_path = '{}'::jsonb", False),),
            params=(),
            matches_empty_only=True,
        )

    if not supplied:
        return HierarchyPredicate()

    fragments: list[tuple[str, bool]] = []
    params: list[Any] = []
    for name in LEVEL_ORDER:
        value = supplied.get(name)
        if not value:
            continue
        fragments.append(("hierarchy_path @? {}::jsonpath", True))
        params.append(_label_jsonpath(value))
    return HierarchyPredicate(fragments=tuple(fragments), params=tuple(params))


def _label_jsonpath(label: str) -> str:
    """Build ``$.** ? (@."nhãn" == "<label>")`` with the label as a literal.

    The label is supplied by the caller, so it is escaped for the jsonpath
    string grammar. It still travels to PostgreSQL as a bind parameter — the
    escaping protects the jsonpath parser, not SQL.
    """
    return f'$.** ? (@."{LABEL_KEY}" == "{_quote_jsonpath_string(label)}")'


def label_jsonpath(label: str) -> str:
    """Bản công khai của :func:`_label_jsonpath`.

    Ngữ cảnh điều cha cần đúng vị từ này, và dựng lại nó ở chỗ khác là tạo
    một bản sao của quy tắc thoát ký tự — thứ sẽ trôi ra xa nhau lặng lẽ.
    """
    return _label_jsonpath(label)


def compile_from_contract(hierarchy_path: dict[str, Any] | None) -> HierarchyPredicate:
    """Compile ``DocumentRetrievalRequest.hierarchy_path`` (a nested dict).

    The contract keeps the nested shape, so this walks it and collects every
    ``nhãn`` it finds, at any depth, into the same flat predicates used by the
    tool surface. An empty dict is treated as "no filter", not as "match only
    empty", because ``None`` and ``{}`` both reach this function from callers
    that simply did not set the field.
    """
    if not hierarchy_path:
        return HierarchyPredicate()

    labels: list[str] = []
    _collect_labels(hierarchy_path, labels)
    if not labels:
        return HierarchyPredicate()

    fragments = tuple(("hierarchy_path @? {}::jsonpath", True) for _ in labels)
    params = tuple(_label_jsonpath(label) for label in labels)
    return HierarchyPredicate(fragments=fragments, params=params)


def _collect_labels(node: Any, out: list[str]) -> None:
    if not isinstance(node, dict):
        return
    label = node.get(LABEL_KEY)
    if isinstance(label, str) and label:
        out.append(label)
    for key, value in node.items():
        if key in (LABEL_KEY, TITLE_KEY):
            continue
        _collect_labels(value, out)


__all__ = [
    "HierarchyPredicate",
    "LABEL_KEY",
    "LEVEL_KEYS",
    "LEVEL_ORDER",
    "label_jsonpath",
    "TITLE_KEY",
    "compile_from_contract",
    "compile_hierarchy",
]
