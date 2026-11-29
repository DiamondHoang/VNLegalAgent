"""Load the canonical benchmark into the recording runner's input shape."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from vnlegalagent.contracts.dataset import DatasetSample


def load_e2e_cases(path: Path) -> list[dict[str, Any]]:
    cases = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        sample = DatasetSample.model_validate_json(line)
        if len(sample.context) != len(sample.reference_context_ids):
            raise ValueError(f"{sample.sample_id}: context/ID length mismatch")
        contexts = []
        for chunk_id, text in zip(sample.reference_context_ids, sample.context, strict=True):
            docs = [d for d in sample.reference_doc_ids if chunk_id.startswith(d + "_")]
            if len(docs) != 1:
                raise ValueError(f"{sample.sample_id}: ambiguous chunk document: {chunk_id}")
            contexts.append({"chunk_id": chunk_id, "doc_id": docs[0], "text": text})
        cases.append(
            {
                "case_id": sample.sample_id,
                "question": sample.question,
                "as_of_date": sample.as_of_date.isoformat(),
                "ground_truth": sample.groundtruth,
                "contexts": contexts,
                "domain": sample.domain,
                "difficulty": sample.difficulty,
                "category": sample.category,
                "expected_validity": sample.expected_validity,  # doc_id -> ValidityStatus tại as_of_date (có thể None)
                "required_evidence_groups": sample.required_evidence_groups,
                "root_doc_ids": sample.root_doc_ids,
            }
        )
    if len({c["case_id"] for c in cases}) != len(cases):
        raise ValueError("Duplicate E2E sample IDs")
    return cases
