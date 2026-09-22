"""End-to-end VNLegalAgent workflow composition (member C)."""

from vnlegalagent.contracts import GroundedLegalAnswer


class VNLegalAgentWorkflow:
    def __init__(self, **dependencies: object) -> None:
        self._dependencies = dependencies

    async def run(self, query: str, *, as_of_date=None) -> GroundedLegalAnswer:
        raise NotImplementedError("Member C: compose the end-to-end workflow")
