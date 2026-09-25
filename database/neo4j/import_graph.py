"""Idempotently import exported JSON documents and relationships into Neo4j."""

from __future__ import annotations

import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Iterator

from neo4j import GraphDatabase


DATA_DIR = Path("/data/export")
BATCH_SIZE = int(os.getenv("IMPORT_BATCH_SIZE", "1000"))

# Store every known source relationship in Neo4j. ``changes_document`` lets the
# reasoning pipeline preserve informational edges without treating them as
# textual or temporal changes.
RELATIONSHIP_TYPES = {
    "Bãi bỏ": "BAI_BO",
    "Bản dịch": "BAN_DICH",
    "Căn cứ": "CAN_CU",
    "Dẫn chiếu": "DAN_CHIEU",
    "Đình chỉ thi hành": "DINH_CHI_THI_HANH",
    "Đính chính": "DINH_CHINH",
    "Hợp nhất": "HOP_NHAT",
    "Hướng dẫn áp dụng": "HUONG_DAN_AP_DUNG",
    "Quy định chi tiết, hướng dẫn thi hành": "QUY_DINH_CHI_TIET_HUONG_DAN_THI_HANH",
    "Sửa đổi, bổ sung": "SUA_DOI_BO_SUNG",
    "Tạm ngưng hiệu lực": "TAM_NGUNG_HIEU_LUC",
    "Thay thế": "THAY_THE",
    "Bổ sung": "BO_SUNG",
    "Giải thích": "GIAI_THICH",
    "Công bố": "CONG_BO",
}

LEGAL_EFFECT_TYPES = {
    "BAI_BO",
    "DINH_CHI_THI_HANH",
    "DINH_CHINH",
    "SUA_DOI_BO_SUNG",
    "TAM_NGUNG_HIEU_LUC",
    "THAY_THE",
    "BO_SUNG",
}


def batches(rows: list[dict], size: int) -> Iterator[list[dict]]:
    for start in range(0, len(rows), size):
        yield rows[start : start + size]


def clean_row(row: dict) -> dict:
    return {key: value for key, value in row.items() if value is not None}


def main() -> None:
    for required_name in ("metadata.json", "relationships.json"):
        required_path = DATA_DIR / required_name
        if not required_path.is_file():
            raise FileNotFoundError(
                f"Missing required Neo4j import file: {required_path}. "
                "Place the data directory before starting Docker Compose."
            )
    with (DATA_DIR / "metadata.json").open(encoding="utf-8") as stream:
        metadata = [clean_row(row) for row in json.load(stream)]
    with (DATA_DIR / "relationships.json").open(encoding="utf-8") as stream:
        relationships = json.load(stream)

    grouped: dict[str, list[dict]] = defaultdict(list)
    skipped_edges = 0
    for row in relationships:
        name = row["relationship"]
        rel_type = RELATIONSHIP_TYPES.get(name)
        if rel_type is None:
            skipped_edges += 1
            continue
        grouped[rel_type].append(
            {
                "source_id": str(row["doc_id"]),
                "target_id": str(row["other_doc_id"]),
                "name": name,
                "changes_document": rel_type in LEGAL_EFFECT_TYPES,
                "category": (
                    "LEGAL_EFFECT"
                    if rel_type in LEGAL_EFFECT_TYPES
                    else "INFORMATIONAL"
                ),
            }
        )
    driver = GraphDatabase.driver(
        os.environ["NEO4J_URI"], auth=(os.environ["NEO4J_USER"], os.environ["NEO4J_PASSWORD"])
    )
    driver.verify_connectivity()
    with driver.session() as session:
        session.run(
            "CREATE CONSTRAINT document_id_unique IF NOT EXISTS "
            "FOR (document:Document) REQUIRE document.id IS UNIQUE"
        ).consume()

        for batch in batches(metadata, BATCH_SIZE):
            session.run(
                "UNWIND $rows AS row "
                "MERGE (document:Document {id: row.id}) "
                "SET document += row",
                rows=batch,
            ).consume()

        imported_edges = 0
        for rel_type, rows in grouped.items():
            query = (
                "UNWIND $rows AS row "
                "MERGE (source:Document {id: row.source_id}) "
                "MERGE (target:Document {id: row.target_id}) "
                f"MERGE (source)-[relation:`{rel_type}`]->(target) "
                "SET relation.name = row.name, "
                "relation.changes_document = row.changes_document, "
                "relation.category = row.category"
            )
            for batch in batches(rows, BATCH_SIZE):
                session.run(query, rows=batch).consume()
                imported_edges += len(batch)

    driver.close()
    print(
        f"Imported {len(metadata)} metadata rows and {imported_edges} known "
        f"relationships; skipped {skipped_edges} unknown relationships."
    )


if __name__ == "__main__":
    main()
