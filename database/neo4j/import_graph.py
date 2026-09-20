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

# Only relationships that can change a document's legal text or effect belong in
# the legal-effect graph. Other references (for example, "Căn cứ" and
# "Dẫn chiếu") remain available in the source dataset but are not imported.
RELATIONSHIP_TYPES = {
    "Bãi bỏ": "BAI_BO",
    "Đình chỉ thi hành": "DINH_CHI_THI_HANH",
    "Đính chính": "DINH_CHINH",
    "Sửa đổi, bổ sung": "SUA_DOI_BO_SUNG",
    "Tạm ngưng hiệu lực": "TAM_NGUNG_HIEU_LUC",
    "Thay thế": "THAY_THE",
    "Bổ sung": "BO_SUNG",
}

# Relationship types created by older versions of this importer but excluded
# from the legal-effect graph now. Removing them makes reruns converge to the
# same result as a fresh import.
EXCLUDED_RELATIONSHIP_TYPES = {
    "BAN_DICH",
    "CAN_CU",
    "DAN_CHIEU",
    "HOP_NHAT",
    "HUONG_DAN_AP_DUNG",
    "QUY_DINH_CHI_TIET_HUONG_DAN_THI_HANH",
    "GIAI_THICH",
    "CONG_BO",
}


def batches(rows: list[dict], size: int) -> Iterator[list[dict]]:
    for start in range(0, len(rows), size):
        yield rows[start : start + size]


def clean_row(row: dict) -> dict:
    return {key: value for key, value in row.items() if value is not None}


def main() -> None:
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
            {"source_id": str(row["doc_id"]), "target_id": str(row["other_doc_id"]), "name": name}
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

        removed_edges = 0
        for rel_type in EXCLUDED_RELATIONSHIP_TYPES:
            result = session.run(
                f"MATCH ()-[relation:`{rel_type}`]->() "
                "DELETE relation RETURN count(*) AS removed"
            ).single()
            if result is not None:
                removed_edges += result["removed"]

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
                "SET relation.name = row.name"
            )
            for batch in batches(rows, BATCH_SIZE):
                session.run(query, rows=batch).consume()
                imported_edges += len(batch)

    driver.close()
    print(
        f"Imported {len(metadata)} metadata rows and {imported_edges} legal-effect "
        f"relationships; skipped {skipped_edges} other relationships and removed "
        f"{removed_edges} previously imported excluded relationships."
    )


if __name__ == "__main__":
    main()
