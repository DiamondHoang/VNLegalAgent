"""Timeline construction and temporal rule execution.

The rule engine receives the complete change tree, including informational
relationships. It evaluates every document's base validity from official
metadata, including documents connected by nodes whose ``changes`` list is
empty. Extracted changes are then applied as additional temporal events.
"""

from vnlegalagent.contracts import TemporalValidityRequest, ValidityDecision

from . import rules


def evaluate_temporal_validity(request: TemporalValidityRequest) -> ValidityDecision:
    return rules.evaluate_validity_rules(request)
