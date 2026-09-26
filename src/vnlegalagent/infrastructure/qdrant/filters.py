"""Build Qdrant filters for the semantic lane (member A).

``doc_id`` carries a keyword payload index created by the import job, so a
filter here is an index lookup rather than a scan over all 672.614 points.
"""

from __future__ import annotations

from typing import Any

#: Semantics of ``doc_ids``, decided once and asserted by tests:
#:
#: * ``None``  -> no filter, search the whole collection
#: * ``[]``    -> match nothing, and skip the round trip entirely
#: * ``[...]`` -> restrict to those documents
#:
#: Treating ``[]`` as "no filter" would silently widen a deliberately narrowed
#: search, which is the opposite of what the caller asked for.
EMPTY_MEANS_NO_MATCH = True


def build_doc_id_filter(doc_ids: list[str] | None) -> Any | None:
    """Return a Qdrant ``Filter`` restricting results to ``doc_ids``.

    Returns ``None`` when no filtering is requested. Callers must handle the
    empty-list case before calling this — see :func:`should_short_circuit`.
    """
    if not doc_ids:
        return None
    from qdrant_client import models

    return models.Filter(
        must=[
            models.FieldCondition(
                key="doc_id",
                match=models.MatchAny(any=list(doc_ids)),
            )
        ]
    )


def should_short_circuit(doc_ids: list[str] | None) -> bool:
    """True when the request can only ever return nothing."""
    return doc_ids is not None and len(doc_ids) == 0


__all__ = ["EMPTY_MEANS_NO_MATCH", "build_doc_id_filter", "should_short_circuit"]
