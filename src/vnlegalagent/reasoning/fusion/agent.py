"""Evidence Fusion Agent entry point (member B)."""

from vnlegalagent.contracts import EvidenceFusionRequest, RetrievalContext


class EvidenceFusionAgent:
    async def run(self, request: EvidenceFusionRequest) -> RetrievalContext:
        raise NotImplementedError("Member B: merge and deduplicate retrieval evidence")
