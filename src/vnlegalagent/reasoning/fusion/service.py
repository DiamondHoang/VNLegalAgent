"""Deterministic evidence merge and deduplication rules (member B)."""

from vnlegalagent.contracts import EvidenceFusionRequest, RetrievalContext


def fuse_evidence(request: EvidenceFusionRequest) -> RetrievalContext:
    raise NotImplementedError("Member B: implement deterministic evidence fusion")
