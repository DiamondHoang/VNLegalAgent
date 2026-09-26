"""Errors raised by the PostgreSQL document adapter (member A).

These are deliberately free of connection strings, credentials and raw SQL:
their messages are surfaced to an LLM through tool results, so anything that
leaks infrastructure detail would leak it into the model's context.
"""


class DocumentStoreError(Exception):
    """Base error for every failure inside the PostgreSQL document adapter."""


class UnknownMetadataField(DocumentStoreError):
    """A metadata filter named a column outside the allow-list.

    The LLM chooses filter keys, so an unknown key is an ordinary (and
    expected) event rather than a bug. The message names the offending key and
    the permitted ones so the model can retry with a valid filter.
    """

    def __init__(self, field: str, allowed: frozenset[str]) -> None:
        self.field = field
        self.allowed = allowed
        super().__init__(
            f"Unknown metadata filter {field!r}. "
            f"Allowed fields: {', '.join(sorted(allowed))}."
        )


class TooManyIdentifiers(DocumentStoreError):
    """An identifier list exceeded the adapter's hard limit.

    Applies to every action that accepts an array of IDs. This is adapter
    discipline, not relationship-branch throttling: the graph-level fan-out
    decision belongs to the orchestration owner.
    """

    def __init__(self, parameter: str, count: int, limit: int) -> None:
        self.parameter = parameter
        self.count = count
        self.limit = limit
        super().__init__(
            f"{parameter} has {count} entries, exceeding the limit of {limit}. "
            "Split the request into smaller batches."
        )


class InvalidRetrievalRequest(DocumentStoreError):
    """The request cannot be served as written.

    Raised when a required argument for the selected action is missing at the
    service layer. The Pydantic contract catches most of these first; this
    covers the paths that reach the adapter directly.
    """
