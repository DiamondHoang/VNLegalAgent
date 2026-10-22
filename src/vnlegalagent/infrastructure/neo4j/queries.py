"""Parameterized Cypher queries for incoming legal relationships (member B)."""

# Member B defines parameterized incoming-traversal Cypher queries here.
INCOMING_RELATIONSHIP_QUERY = """
MATCH (target:Document)
WHERE target.id IN $document_ids
OPTIONAL MATCH (source:Document)-[rel]->(target)
WHERE type(rel) IN $relationship_types
RETURN properties(target) AS target,
        properties(source) AS source,
        type(rel) AS relationship_type,
        rel.name AS name,
        rel.category AS category,
        rel.changes_document AS changes_document
"""