"""Deterministic evidence merge rules from architecture.md."""

from __future__ import annotations

from copy import deepcopy

from src.contracts import JsonObject


def _merge_children(target: list[JsonObject], incoming: list[JsonObject]) -> None:
    for node in incoming:
        key = (node.get("document_id"), node.get("relationship"))
        existing = next(
            (item for item in target if (item.get("document_id"), item.get("relationship")) == key),
            None,
        )
        if existing is None:
            target.append(deepcopy(node))
        else:
            _merge_children(existing.setdefault("affected_by", []), node.get("affected_by", []))


def fuse(steps: list[JsonObject]) -> JsonObject:
    documents: dict[str, JsonObject] = {}
    chunks: dict[str, JsonObject] = {}
    scores: dict[str, float] = {}
    trees: dict[str, JsonObject] = {}

    for step in steps:
        output = step.get("output", {})
        for document in output.get("documents", []):
            document_id = document.get("id")
            if document_id is not None:
                documents.setdefault(str(document_id), deepcopy(document))
        for chunk in output.get("document_chunks", []):
            chunk_id = chunk.get("chunk_id")
            if chunk_id is not None:
                chunks.setdefault(str(chunk_id), deepcopy(chunk))
        for match in output.get("matches", []):
            chunk_id, score = match.get("chunk_id"), match.get("score")
            if chunk_id is not None and score is not None:
                scores[str(chunk_id)] = max(float(score), scores.get(str(chunk_id), float("-inf")))

        relationship_documents = (
            output.get("relationship_trees", [])
            if "relationship_trees" in output
            else output.get("documents", [])
        )
        for tree in relationship_documents:
            root_id = tree.get("document_id")
            if root_id is None:
                continue
            if str(root_id) not in trees:
                trees[str(root_id)] = deepcopy(tree)
            else:
                _merge_children(
                    trees[str(root_id)].setdefault("affected_by", []),
                    tree.get("affected_by", []),
                )

    for chunk_id, chunk in chunks.items():
        chunk["semantic_score"] = scores.get(chunk_id)
    return {
        "documents": list(documents.values()),
        "document_chunks": list(chunks.values()),
        "relationship_trees": list(trees.values()),
    }
