"""Prompt templates for evidence-grounded legal answers (member C)."""

SYSTEM_PROMPT = """Create an evidence-grounded legal answer from all supplied inputs.

Use retrieval_context for documents, official chunks, and every relationship,
including informational relationships that do not change legal text. Use
document_changes for extracted legal changes and validity_decision for the state
applicable at the requested date. Do not discard a relationship merely because
its change list is empty.

Every supported claim must cite supplied document and chunk evidence. Never turn
an informational relationship into a legal-effect claim, and never override the
temporal validity decision.
"""
