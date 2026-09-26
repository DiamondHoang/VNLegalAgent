"""Row-to-contract mapping for all metadata and chunk fields."""

from __future__ import annotations

import json
import unittest
import uuid
from datetime import date

from pydantic import ValidationError

from vnlegalagent.contracts import DocumentChunk, DocumentMetadata
from vnlegalagent.infrastructure.postgres.mappers import (
    CHUNK_FIELDS,
    DOCUMENT_FIELDS,
    to_document_chunk,
    to_document_metadata,
)

from tests.unit.retrieval.fakes import load_fixture

#: Must match 03-create-and-load-document-chunks.sql.
CHUNK_NAMESPACE = uuid.UUID("5b46dbca-5694-51d5-a9bc-6400b9144c27")


class MetadataMappingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.document_rows = load_fixture("member_a_documents.json")
        self.chunk_rows = load_fixture("member_a_chunks.json")

    def test_every_metadata_field_is_mapped(self) -> None:
        self.assertEqual(len(DOCUMENT_FIELDS), 15)
        self.assertEqual(set(DOCUMENT_FIELDS), set(DocumentMetadata.model_fields))

    def test_every_chunk_field_is_mapped(self) -> None:
        self.assertEqual(len(CHUNK_FIELDS), 7)
        self.assertEqual(set(CHUNK_FIELDS), set(DocumentChunk.model_fields))

    def test_document_row_maps_field_by_field(self) -> None:
        for row in self.document_rows:
            with self.subTest(document=row["id"]):
                mapped = to_document_metadata(row)
                self.assertEqual(mapped.id, row["id"])
                self.assertEqual(mapped.title, row["title"])
                self.assertEqual(mapped.so_ky_hieu, row["so_ky_hieu"])
                self.assertEqual(mapped.loai_van_ban, row["loai_van_ban"])
                self.assertEqual(mapped.has_relationship, row["has_relationship"])
                for field in ("ngay_ban_hanh", "ngay_co_hieu_luc", "ngay_het_hieu_luc"):
                    value = getattr(mapped, field)
                    if row[field] is None:
                        self.assertIsNone(value)
                    else:
                        self.assertEqual(value, date.fromisoformat(row[field]))

    def test_null_metadata_is_ordinary(self) -> None:
        # 10.479 of 11.337 documents have no ngay_het_hieu_luc, so nulls must
        # map cleanly rather than being treated as an anomaly.
        nulls = [
            row
            for row in self.document_rows
            if row["ngay_het_hieu_luc"] is None or row["nganh"] is None
        ]
        self.assertTrue(nulls, "fixture must contain a document with null metadata")
        for row in nulls:
            self.assertIsInstance(to_document_metadata(row), DocumentMetadata)

    def test_chunk_row_maps_including_empty_hierarchy(self) -> None:
        empty = [row for row in self.chunk_rows if not row["hierarchy_path"]]
        self.assertTrue(empty, "fixture must contain a chunk with no hierarchy")
        for row in empty:
            mapped = to_document_chunk(row)
            self.assertEqual(mapped.hierarchy_path, {})
            self.assertIsNone(mapped.chunk_type)

    def test_hierarchy_accepts_json_string_from_driver(self) -> None:
        # asyncpg returns jsonb as text unless the codec is registered; the
        # mapper must tolerate a pool configured without it.
        row = dict(self.chunk_rows[0])
        row["hierarchy_path"] = json.dumps(row["hierarchy_path"], ensure_ascii=False)
        mapped = to_document_chunk(row)
        self.assertIsInstance(mapped.hierarchy_path, dict)

    def test_qdrant_id_matches_uuid5_of_chunk_id(self) -> None:
        # The loader derives it this way; if the two ever diverge, PostgreSQL
        # and Qdrant stop agreeing on what a chunk is.
        for row in self.chunk_rows[:20]:
            expected = str(uuid.uuid5(CHUNK_NAMESPACE, row["chunk_id"]))
            self.assertEqual(row["qdrant_id"], expected)

    def test_unexpected_column_is_rejected(self) -> None:
        row = dict(self.document_rows[0])
        row["surprise_column"] = "x"
        with self.assertRaises(ValidationError):
            DocumentMetadata.model_validate(row)


if __name__ == "__main__":
    unittest.main()
