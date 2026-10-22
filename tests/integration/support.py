"""Shared gate for member A's integration tests.

These tests need the docker-compose stack up and loaded. They are skipped
unless ``VNLEGAL_INTEGRATION`` is set, so ``unittest discover`` stays offline
by default, as docs/TASKS.md requires.

Enable them with::

    # PowerShell
    $env:VNLEGAL_INTEGRATION = "1"
    python -m unittest discover -s tests -t .

    # bash
    VNLEGAL_INTEGRATION=1 python -m unittest discover -s tests -t .
"""

from __future__ import annotations

import os
import unittest

ENV_FLAG = "VNLEGAL_INTEGRATION"

#: Counts for the 2026-09-24 dataset. The chunk count changes if anyone reruns
#: processing/chunk_documents.py, which is exactly the signal these assertions
#: are meant to raise.
EXPECTED_DOCUMENTS = 11_337
EXPECTED_CHUNKS = 672_614
EXPECTED_DOCUMENTS_WITH_RELATIONSHIP = 11_143
EXPECTED_DOCUMENTS_WITHOUT_RELATIONSHIP = 194

integration = unittest.skipUnless(
    os.getenv(ENV_FLAG),
    f"set {ENV_FLAG}=1 to run integration tests against the local stack",
)


def postgres_settings():
    from vnlegalagent.infrastructure.postgres.connection import PostgresSettings

    return PostgresSettings.from_env()


def qdrant_settings():
    from vnlegalagent.infrastructure.qdrant.client import QdrantSettings

    return QdrantSettings.from_env()


__all__ = [
    "ENV_FLAG",
    "EXPECTED_CHUNKS",
    "EXPECTED_DOCUMENTS",
    "EXPECTED_DOCUMENTS_WITHOUT_RELATIONSHIP",
    "EXPECTED_DOCUMENTS_WITH_RELATIONSHIP",
    "integration",
    "postgres_settings",
    "qdrant_settings",
]
