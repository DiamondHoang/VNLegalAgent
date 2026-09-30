"""Legal Document Retrieval Agent entry point (member A).

The agent's structured output is a *selection of IDs*, not the evidence
itself. The evidence is assembled from :class:`EvidenceCollector`, which holds
exactly what PostgreSQL returned. The model decides what is relevant; it never
transcribes a provision.
"""

from __future__ import annotations

import logging

from langchain_core.language_models import BaseChatModel
from pydantic import BaseModel, ConfigDict, Field

from vnlegalagent.contracts import DocumentEvidence, DocumentRetrievalRequest
from vnlegalagent.orchestration.tool_agent import ToolCallingAgent
from vnlegalagent.ports import DocumentStore

from .collector import EvidenceCollector
from .service import retrieve_documents
from .tools import document_retrieval_tools

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """\
You retrieve official Vietnamese legal documents and provisions using only the \
tools provided. You never invent document numbers, provisions or wording.

Rules you must follow:
- `so_ky_hieu` is not unique. When a lookup returns several documents, use \
issuing body, issue date and scope to choose, and say so in your reasoning.
- Never reproduce provision text in your answer. Tool results are deliberately \
truncated; the full wording is attached automatically from the database.
- Report only the IDs you actually saw in a tool result.
- A keyword match inside a document does not by itself prove a legal \
relationship; read the surrounding text before treating it as one.

Return the document IDs and chunk IDs that answer the request, most relevant \
first.\
"""


class SelectedEvidenceIds(BaseModel):
    """What the model is allowed to return.

    Deliberately narrow: IDs and a short rationale. There is no field here
    that could carry a fabricated provision.
    """

    model_config = ConfigDict(extra="forbid")

    document_ids: list[str] = Field(default_factory=list)
    chunk_ids: list[str] = Field(default_factory=list)
    reasoning: str | None = None


class LegalDocumentRetrievalAgent:
    """Turn a :class:`DocumentRetrievalRequest` into :class:`DocumentEvidence`."""

    def __init__(self, llm: BaseChatModel, store: DocumentStore) -> None:
        self._agent = ToolCallingAgent(llm, system_prompt=SYSTEM_PROMPT)
        self._store = store

    async def run(self, request: DocumentRetrievalRequest) -> DocumentEvidence:
        collector = EvidenceCollector()
        tools = document_retrieval_tools(self._store, collector)
        selection = await self._agent.run(
            request.model_dump_json(),
            tools=tools,
            output_model=SelectedEvidenceIds,
        )

        # The model never reached the store. The request already names an
        # action and its arguments, so run it without the model.
        if not collector.tool_calls:
            logger.warning(
                "Document agent finished without calling any tool; running "
                "%s deterministically.",
                request.action,
            )
            return await retrieve_documents(request, self._store)

        # `create_agent` forces the output tool with tool_choice="any", but
        # ChatOllama ignores tool_choice, so a model can end with plain text
        # and structured_response = None. The collected rows are authoritative
        # either way, so treat it like an empty selection.
        if selection is None:
            logger.warning(
                "Document agent returned no structured output; returning every "
                "row the tools collected."
            )
            return collector.build()

        unknown_documents = [
            identifier
            for identifier in selection.document_ids
            if identifier not in collector.documents
        ]
        unknown_chunks = [
            identifier
            for identifier in selection.chunk_ids
            if identifier not in collector.chunks
        ]
        if unknown_documents or unknown_chunks:
            logger.warning(
                "Model selected IDs that no tool returned; dropping them. "
                "documents=%s chunks=%s",
                unknown_documents,
                unknown_chunks,
            )
        if collector.oversized_chunk_ids:
            logger.info(
                "Evidence contains %d oversized chunk(s) that may overflow "
                "downstream context: %s",
                len(collector.oversized_chunk_ids),
                collector.oversized_chunk_ids,
            )

        # An empty selection means the model answered without naming IDs.
        # Falling back to everything collected is safer than returning nothing,
        # because the rows are authoritative either way.
        if not selection.document_ids and not selection.chunk_ids:
            return collector.build()
        return collector.build(
            document_ids=selection.document_ids,
            chunk_ids=selection.chunk_ids,
        )


__all__ = ["LegalDocumentRetrievalAgent", "SYSTEM_PROMPT", "SelectedEvidenceIds"]
