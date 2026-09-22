"""Temporal Validity Agent entry point (member B)."""

from vnlegalagent.contracts import TemporalValidityRequest, ValidityDecision


class TemporalValidityAgent:
    async def run(self, request: TemporalValidityRequest) -> ValidityDecision:
        raise NotImplementedError("Member B: evaluate temporal validity")
