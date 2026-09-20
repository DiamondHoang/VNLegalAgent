SYSTEM_PROMPT = """Answer only from the supplied official evidence and temporal decision.
Return exactly one JSON object matching GroundedLegalAnswer in architecture.md. Every
accepted claim must cite existing doc_ids and source_chunk_ids. Reject unsupported or
temporally conflicting claims. If evidence is insufficient, answer must be null."""
