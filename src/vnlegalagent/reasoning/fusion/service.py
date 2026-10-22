"""Deterministic evidence merge and deduplication rules"""

from vnlegalagent.contracts import (
    EvidenceFusionRequest, 
    RetrievalContext,
    ScoredDocumentChunk,
    RelationshipNode,
    RelationshipDocumentMetadata,
) 

def merge_relationship_metadata(
    existing: RelationshipDocumentMetadata | None,
    incoming: RelationshipDocumentMetadata | None,
    document_id: str,
) -> RelationshipDocumentMetadata | None:
    if existing is None:
        return incoming.model_copy(deep=True) if incoming is not None else None

    merged = existing.model_copy(deep=True)
    if incoming is None:
        return merged

    for field in RelationshipDocumentMetadata.model_fields:
        current_value = getattr(existing, field)
        incoming_value = getattr(incoming, field)

        if(
            current_value is not None
            and incoming_value is not None
            and current_value != incoming_value
        ):
            raise ValueError(
                f"Conflicting relationship metadata for "
                f"{document_id}: field {field}"
            )

        if current_value is None and incoming_value is not None:
            setattr(merged, field, incoming_value)

    return merged

def merge_relationship_children(
    target: list[RelationshipNode],
    incoming: list[RelationshipNode],
) -> None:
    by_key = {
        (node.document_id, node.relationship): node 
        for node in target
    }

    for node in incoming:
        key = (node.document_id, node.relationship)

        if key not in by_key:
            copied = node.model_copy(deep=True)
            target.append(copied)
            by_key[key] = copied
        else:
            existing = by_key[key]

            for field in ("name", "category", "changes_document"):
                if getattr(existing, field) != getattr(node, field):
                    raise ValueError(
                        f"Conflicting relationship {key}: field {field}"
                    )

            existing.metadata = merge_relationship_metadata(
                existing.metadata,
                node.metadata,
                node.document_id,
            )
           
            merge_relationship_children(
                existing.affected_by,
                node.affected_by,
            )
        
def fuse_evidence(request: EvidenceFusionRequest) -> RetrievalContext:
    #These stages will be added after their tests

    documents_by_id = {}
    chunks_by_id = {}

    for evidence in request.document_evidence:
        for document in evidence.documents:
            existing = documents_by_id.get(document.id)

            if existing is None:
                documents_by_id[document.id] = document
            elif existing != document:
                raise ValueError(
                    f"Conflicting document: {document.id}"
                )

        for chunk in evidence.document_chunks:
            existing = chunks_by_id.get(chunk.chunk_id)

            if existing is None:
                chunks_by_id[chunk.chunk_id] = chunk
            elif existing != chunk:
                raise ValueError(
                    f"Conflicting chunk: {chunk.chunk_id}"
                )

    documents = [
        document.model_copy(deep=True)
        for document in documents_by_id.values()
    ]

    scores_by_chunk_id = {}

    for candidates in request.semantic_candidates:
        for match in candidates.matches:
            previous = scores_by_chunk_id.get(match.chunk_id)
            if previous is None or match.score > previous:
                scores_by_chunk_id[match.chunk_id] = match.score

    scored_chunks = [
        ScoredDocumentChunk.model_validate({
            **chunk.model_dump(),
            "semantic_score": scores_by_chunk_id.get(chunk.chunk_id),
        })
        for chunk in chunks_by_id.values()
    ]

    roots_by_id = {}

    for relationships in request.legal_relationships:
        for root in relationships.documents:
            if root.document_id not in roots_by_id:
                roots_by_id[root.document_id] = root.model_copy(deep=True)
            else:
                existing = roots_by_id[root.document_id]
                existing.metadata = merge_relationship_metadata(
                    existing.metadata,
                    root.metadata,
                    root.document_id,
                )
                merge_relationship_children(
                    existing.affected_by,
                    root.affected_by,
                )
            

    return RetrievalContext(
        documents=documents,
        document_chunks=scored_chunks,
        relationship_trees=list(roots_by_id.values()),
    )
