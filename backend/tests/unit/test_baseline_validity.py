import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "experiments"))
from _baseline_validity import evaluate_validity
from validity_accuracy import claimed_status, grade_run

from vnlegalagent.contracts.agents import DocumentMetadata, RelationshipTree


def test_date_and_retrieved_relationships(tmp_path):
    fields = dict.fromkeys(DocumentMetadata.model_fields)
    fields.update(
        id="root",
        has_relationship=True,
        ngay_co_hieu_luc="2020-01-01",
        tinh_trang_hieu_luc="H\u1ebft hi\u1ec7u l\u1ef1c m\u1ed9t ph\u1ea7n",
    )
    doc = DocumentMetadata.model_validate(fields)
    before = doc.model_dump()
    tree = RelationshipTree.model_validate(
        {
            "document_id": "root",
            "affected_by": [
                {
                    "document_id": "change",
                    "relationship": "SUA_DOI_BO_SUNG",
                    "name": "amendment",
                    "changes_document": True,
                    "category": "LEGAL_EFFECT",
                    "metadata": {"ngay_co_hieu_luc": "2024-01-01"},
                    "affected_by": [],
                }
            ],
        }
    )
    assert evaluate_validity(tmp_path, "2024-01-01", [], []) == {}
    assert evaluate_validity(tmp_path, "2019-01-01", [doc], []) == {"root": "CHUA_CO_HIEU_LUC"}
    assert evaluate_validity(tmp_path, "2024-01-01", [doc], []) == {"root": "CON_HIEU_LUC"}
    assert evaluate_validity(tmp_path, "2023-12-31", [doc], [tree]) == {"root": "CON_HIEU_LUC"}
    assert evaluate_validity(tmp_path, "2024-01-01", [doc], [tree]) == {
        "root": "HET_HIEU_LUC_MOT_PHAN"
    }
    assert doc.model_dump() == before


def test_rule_never_uses_llm_fallback(tmp_path):
    row = {"validity_claimed": [{"doc_id": "root", "status": "CON_HIEU_LUC"}]}
    case = tmp_path / "case"
    case.mkdir()
    (case / "final.json").write_text(json.dumps(row))
    with pytest.raises(SystemExit, match="missing validity_result"):
        grade_run(tmp_path, {})
    row["validity_result"] = {}
    assert claimed_status(row, "root") is None
    row["validity_result"]["root"] = "CHUA_CO_HIEU_LUC"
    assert claimed_status(row, "root") == "CHUA_CO_HIEU_LUC"
