"""PostgreSQL adapter for the DocumentStore port (member A)."""

from .connection import PostgresSettings, create_connection_pool
from .document_store import PostgresDocumentStore
from .errors import (
    DocumentStoreError,
    InvalidRetrievalRequest,
    TooManyIdentifiers,
    UnknownMetadataField,
)

__all__ = [
    "DocumentStoreError",
    "InvalidRetrievalRequest",
    "PostgresDocumentStore",
    "PostgresSettings",
    "TooManyIdentifiers",
    "UnknownMetadataField",
    "create_connection_pool",
]
