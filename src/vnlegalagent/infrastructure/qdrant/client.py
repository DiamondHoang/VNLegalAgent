"""Qdrant client construction and lifecycle configuration (member A)."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class QdrantSettings:
    url: str
    collection_name: str = "document_chunks"


def create_qdrant_client(settings: QdrantSettings) -> object:
    raise NotImplementedError("Member A: construct the Qdrant client")
